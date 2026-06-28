import sys
import os
import math
from torch import amp
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import time
import wandb
import swanlab
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.optim.lr_scheduler import LambdaLR
from Evo1 import EVO1
from accelerate import Accelerator 
import logging
from datetime import datetime
import argparse
from accelerate import Accelerator, DistributedType
import json
import shutil
from torch.optim import AdamW

import warnings

accelerator = Accelerator()

def get_with_warning(config: dict, key: str, default):
    if key in config:
        return config[key]
    else:
        warnings.warn(f"'{key}' not found in config, using default: {default!r}")
        return default

def inspect_named_submodules(module_dict: dict, verbose: bool = True):
    total_all, trainable_all = 0, 0
    logging.info("\n Parameter Inspection by Module:")
    logging.info("=" * 70)
    for module_name, module in module_dict.items():
        total, trainable = 0, 0
        logging.info(f"\n Module: {module_name}")
        logging.info("-" * 70)
        for name, param in module.named_parameters():
            num_params = param.numel()
            total += num_params
            if param.requires_grad:
                trainable += num_params
                if verbose:
                    logging.info(f"Trainable {name:55s} | shape: {str(tuple(param.shape)):20s} | {num_params/1e6:6.2f}M")
            elif verbose:
                logging.info(f"Frozen {name:55s} | shape: {str(tuple(param.shape)):20s} | {num_params/1e6:6.2f}M")
        logging.info("-" * 70)
        logging.info(f"Total     : {total / 1e6:.2f}M")
        logging.info(f"Trainable : {trainable / 1e6:.2f}M")
        logging.info(f"Frozen    : {(total - trainable) / 1e6:.2f}M")
        total_all += total
        trainable_all += trainable
    logging.info("=" * 70)
    logging.info(f"ALL TOTAL     : {total_all / 1e6:.2f}M")
    logging.info(f"ALL TRAINABLE : {trainable_all / 1e6:.2f}M")
    logging.info(f"ALL FROZEN    : {(total_all - trainable_all) / 1e6:.2f}M")
    logging.info("=" * 70)

def custom_collate_fn(batch):
    prompts = [item["prompt"] for item in batch]
    images = [item["images"] for item in batch]
    states = torch.stack([item["state"] for item in batch], dim=0)
    actions = torch.stack([item["action"] for item in batch], dim=0)
    action_mask = torch.stack([item["action_mask"] for item in batch], dim=0)
    image_masks = torch.stack([item["image_mask"] for item in batch], dim=0)
    state_mask = torch.stack([item["state_mask"] for item in batch], dim=0)
    embodiment_ids = torch.stack([item["embodiment_id"] for item in batch], dim=0)

    return {
        "prompts": prompts,
        "images": images,
        "states": states,
        "actions": actions,
        "action_mask": action_mask,
        "state_mask": state_mask,
        "image_masks": image_masks,
        "embodiment_ids": embodiment_ids
    }

def get_lr_lambda(warmup_steps, total_steps, resume_step=0):
    def lr_lambda(current_step):
        current_step += resume_step  
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return lr_lambda
    
def setup_logging(log_dir: str) -> str:
    from datetime import datetime
    import logging, os

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"train_log_{timestamp}.log")
    if accelerator is None or accelerator.is_main_process:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(log_path),
                logging.StreamHandler()
            ]
        )
        logging.info(f"Logging to: {log_path}")
    return log_path

def init_wandb(config: dict, accelerator: Accelerator):
    if accelerator.is_main_process:
        if get_with_warning(config, "disable_wandb", False):
            os.environ["WANDB_MODE"] = "disabled"

        wandb.init(
            project=get_with_warning(config, "wandb_project", "default_run"),
            name=get_with_warning(config, "run_name", "default_run"),
            config=config,
            dir=get_with_warning(config, "save_dir", "checkpoints"),
            mode="offline",
        )

        wandb.define_metric("step")
        wandb.define_metric("*", step_metric="step")

def init_swanlab(config: dict, accelerator: Accelerator):
    if accelerator is None or accelerator.is_main_process:
        swanlab.init(
            project=config["wandb_project"] if "wandb_project" in config else "default_run",
            experiment_name=config["run_name"],
        )


def train(config):
    accelerator.print("Configuration:")
    for key, value in config.items():
        accelerator.print(f"  {key}: {value}")

    setup_logging(config["save_dir"])
    model = EVO1(config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    logging.info(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")

    if accelerator.is_main_process:
        inspect_named_submodules({
            "VLM Embedder": model.embedder,
            "Action Head": model.action_head,
        })

    model.set_finetune_flags()

    config["batch_size"] = get_with_warning(config, "batch_size", 16)
    logging.info(f"Batch size per device: {config['batch_size']}")
    logging.info(f"Effective batch size: {config['batch_size'] * accelerator.num_processes}")

    if config.get("finetune_vlm", False):
        model.embedder.train()
    else:
        model.embedder.eval()

    if config.get("finetune_action_head", True):
        model.action_head.train()
    else:
        model.action_head.eval()

    optimizer = AdamW(
        [
            {"params": model.embedder.parameters(), "lr": config.get("vision_lr", config["lr"])},
            {"params": model.action_head.parameters(), "lr": config.get("action_lr", config["lr"])},
        ],
        lr=config["lr"],
        weight_decay=config.get("weight_decay", 1e-5),
        betas=(0.9, 0.999),
    )

    total_steps = config.get("max_steps", 600)
    warmup_steps = config.get("warmup_steps", 300)
    resume_step = config.get("resume_step", 0)

    scheduler = LambdaLR(optimizer, lr_lambda=get_lr_lambda(warmup_steps, total_steps, resume_step))

    from dataset.lerobot_dataset_pretrain_mp import LeRobotDataset
    dataset = LeRobotDataset(
        dataset_config_path=config["dataset_config_path"],
        data_paths=config.get("data_paths", None),
        use_augmentation=config.get("use_augmentation", False),
        binarize_gripper=config.get("binarize_gripper", False),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config.get("num_workers", 4),
        collate_fn=custom_collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )

    if config.get("resume", False):
        if config.get("resume_path"):
            accelerator.load_state(config["resume_path"])
            logging.info(f"Resumed from checkpoint: {config['resume_path']}")
            resume_step = config.get("resume_step", 0)
        else:
            logging.warning("Resume flag set but no resume_path provided. Starting from scratch.")

    if accelerator.is_main_process:
        if config.get("resume_pretrain", False) and config.get("resume_path"):
            raw_weights = torch.load(config["resume_path"], map_location="cpu")
            if "model_state_dict" in raw_weights:
                raw_weights = raw_weights["model_state_dict"]
            try:
                model.module.load_state_dict(raw_weights, strict=False)
            except AttributeError:
                model.load_state_dict(raw_weights, strict=False)
            logging.info(f"Loaded pretrain weights from: {config['resume_path']}")

    init_swanlab(config, accelerator)
    init_wandb(config, accelerator)

    global_step = resume_step
    progress_bar = tqdm(
        range(global_step, total_steps),
        desc="Training",
        disable=not accelerator.is_local_main_process,
    )

    best_loss = float("inf")
    while global_step < total_steps:
        for batch in dataloader:
            if global_step >= total_steps:
                break

            with accelerator.accumulate(model):
                with amp.autocast("cuda", dtype=torch.bfloat16):
                    fused_tokens_list = []
                    for prompt, images, image_mask in zip(
                        batch["prompts"], batch["images"], batch["image_masks"]
                    ):
                        if isinstance(images, torch.Tensor) and images.ndim == 4:
                            img_list = [images[v] for v in range(images.shape[0])]
                        else:
                            img_list = [images]
                        fused = model.embedder.get_fused_image_text_embedding_from_tensor_images(
                            image_tensors=img_list,
                            image_mask=image_mask.unsqueeze(0) if image_mask.ndim == 1 else image_mask,
                            text_prompt=prompt,
                            return_cls_only=True,
                        )
                        if fused is not None:
                            fused_tokens_list.append(fused)
                    if len(fused_tokens_list) == 0:
                        continue
                    fused_tokens = torch.cat(fused_tokens_list, dim=0)

                    if fused_tokens is None:
                        continue

                    loss = model(
                        fused_tokens=fused_tokens,
                        state=batch["states"],
                        actions_gt=batch["actions"],
                        action_mask=batch["action_mask"],
                        embodiment_ids=batch["embodiment_ids"],
                    )

                    if isinstance(loss, tuple):
                        loss = loss[0]
                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), config.get("grad_clip_norm", 1.0))

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)

            if accelerator.is_main_process:
                if global_step % config.get("log_interval", 10) == 0:
                    lr = optimizer.param_groups[0]["lr"]
                    logging.info(f"Step {global_step}/{total_steps} | Loss: {loss.item():.6f} | LR: {lr:.2e}")
                    wandb.log(
                        {"loss": loss.item(), "lr": lr, "step": global_step},
                        step=global_step,
                    )

                    if loss.item() < best_loss:
                        best_loss = loss.item()
                        best_ckpt_dir = os.path.join(config["save_dir"], "checkpoint_best")
                        if accelerator.is_main_process:
                            os.makedirs(best_ckpt_dir, exist_ok=True)
                        accelerator.wait_for_everyone()
                        accelerator.save_state(best_ckpt_dir)
                        logging.info("Best checkpoint saved to " + best_ckpt_dir + " with loss " + str(best_loss))

                if global_step % config.get("ckpt_interval", 10) == 0:
                    ckpt_dir = os.path.join(config["save_dir"], f"checkpoint_step_{global_step}")
                    if accelerator.is_main_process:
                        os.makedirs(ckpt_dir, exist_ok=True)
                    accelerator.wait_for_everyone()
                    accelerator.save_state(ckpt_dir)
                    logging.info(f"Checkpoint saved at step {global_step} to {ckpt_dir}")

    if accelerator.is_main_process:
        final_ckpt_dir = os.path.join(config["save_dir"], "checkpoint_final")
        os.makedirs(final_ckpt_dir, exist_ok=True)
        accelerator.save_state(final_ckpt_dir)
        logging.info(f"Final checkpoint saved to {final_ckpt_dir}")
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EVO-1 with CogVLA modules")

    # === 基础配置 ===
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--run_name", type=str, default="default_run")
    parser.add_argument("--vlm_name", type=str, default="OpenGVLab/InternVL3-1B")
    parser.add_argument("--action_head", type=str, default="flowmatching", choices=["flowmatching"])
    parser.add_argument("--return_cls_only", action="store_true")
    parser.add_argument("--disable_wandb", action="store_true", help="Disable wandb logging.")

    # === 数据集 ===
    parser.add_argument("--dataset_type", type=str, default="lerobot")
    parser.add_argument("--data_paths", type=str, required=False)
    parser.add_argument("--dataset_config_path", type=str, required=True)
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--binarize_gripper", action="store_true", default=False)
    parser.add_argument("--use_augmentation", action="store_true")

    # === 训练 ===
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_steps", type=int, default=600)
    parser.add_argument("--warmup_steps", type=int, default=300)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=1e-5)

    # === 日志与检查点 ===
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--ckpt_interval", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")

    # === 恢复 ===
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume_path", type=str, default=None)
    parser.add_argument("--resume_pretrain", action="store_true")

    # === 微调控制 ===
    parser.add_argument("--finetune_vlm", action="store_true")
    parser.add_argument("--finetune_action_head", action="store_true")

    # === CogVLA 模块控制（默认全部启用，使用 --no_xxx 关闭） ===
    parser.add_argument("--use_film_vision", action="store_true", default=True,
                        help="视觉编码器逐层 FiLM 调制 (default: True)")
    parser.add_argument("--no_film_vision", dest="use_film_vision", action="store_false",
                        help="关闭视觉 FiLM")

    parser.add_argument("--use_agg_tokens", action="store_true", default=True,
                        help="可学习聚合 token (default: True)")
    parser.add_argument("--no_agg_tokens", dest="use_agg_tokens", action="store_false",
                        help="关闭聚合 token")

    parser.add_argument("--use_layer_fusion", action="store_true", default=True,
                        help="中间层+最后层指令驱动加权融合 (default: True)")
    parser.add_argument("--no_layer_fusion", dest="use_layer_fusion", action="store_false",
                        help="关闭层融合")

    parser.add_argument("--use_lfp", action="store_true", default=True,
                        help="LLM 内 FiLM + 令牌剪枝 (LFPWrapper) (default: True)")
    parser.add_argument("--no_lfp", dest="use_lfp", action="store_false",
                        help="关闭 LFP (FiLM + 剪枝)")

    # === CogVLA 模块超参数 ===
    parser.add_argument("--vision_dim", type=int, default=1024,
                        help="视觉编码器隐藏维度 (default: 1024)")
    parser.add_argument("--num_agg_tokens", type=int, default=256,
                        help="聚合 token 数量 (default: 32)")
    parser.add_argument("--lfp_keep_ratio", type=float, default=0.5,
                        help="LFP 保留 token 比例 (default: 0.5)")
    parser.add_argument("--lfp_enable_film", action="store_true", default=True,
                        help="LFP 内启用 FiLM (FiLMedTokenRouter)")
    parser.add_argument("--no_lfp_film", dest="lfp_enable_film", action="store_false")
    parser.add_argument("--lfp_type", type=str, default="shiftedcos_decay_0.85_0.15",
                        help="LFP layer selection strategy (default: shiftedcos_decay_0.85_0.15)")
    parser.add_argument("--lfp_average_factor", type=float, default=0.5,
                        help="Average ratio for LFP cosine decay (default: 0.5)")

    # === 其他 ===
    parser.add_argument("--per_action_dim", type=int, default=7)
    parser.add_argument("--state_dim", type=int, default=7)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)

    args = parser.parse_args()
    config = vars(args)

    try:
        train(config)
    except KeyboardInterrupt:
        if accelerator.is_main_process:
            logging.info("KeyboardInterrupt received. Cleaning up...")
        sys.exit(0)

