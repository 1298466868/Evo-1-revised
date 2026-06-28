# ============================================================
# internvl3_embedder.py 鈥?CogVLA 鈫?Evo-1 杩佺Щ闆嗘垚锛堥挬瀛愭柟妗堬級
# ============================================================

import torch
from PIL import Image
import torch.nn as nn
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode, to_pil_image
from transformers import AutoModel, AutoTokenizer
from typing import Callable, List, Optional, Tuple, Union
import logging

from .cogvla_modules import (
    FiLMModulation,
    AggregationTokens,
    MoEAggregator,  # CogVLA original
    FiLMedTokenRouter,
    LFPWrapper,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_ar = ratio[0] / ratio[1]
        diff = abs(aspect_ratio - target_ar)
        if diff < best_ratio_diff:
            best_ratio_diff = diff
            best_ratio = ratio
        elif diff == best_ratio_diff and area > 0.5 * image_size**2 * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=1, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1) for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


class InternVL3Embedder(nn.Module):
    def __init__(
        self,
        model_name: str = "OpenGVLab/InternVL3-1B",
        image_size: int = 448,
        device: str = "cuda",
        # === CogVLA 妯″潡鎺у埗 ===
        use_film_vision: bool = True,
        use_agg_tokens: bool = True,
        use_layer_fusion: bool = True,
        use_lfp: bool = True,
        llm_dim: int = 896,
        vision_dim: int = 1024,
        num_agg_tokens: int = 256,           # CogVLA paper: 1/4 of 1024 patches
        lfp_keep_ratio: float = 0.5,
        lfp_enable_film: bool = True,
        lfp_type: str = "shiftedcos_decay_0.85_0.15",
        lfp_average_factor: float = 0.5,
        lfp_target_layers: Optional[List[int]] = None,
    ):
        super().__init__()
        self._device = device
        self.image_size = image_size
        self.max_text_length = 1024
        self.transform = build_transform(image_size)

        # === 妯″潡鎺у埗鏍囧織 ===
        self.use_film_vision = use_film_vision
        self.use_agg_tokens = use_agg_tokens
        self.use_layer_fusion = use_layer_fusion
        self.use_lfp = use_lfp
        self.lfp_keep_ratio = lfp_keep_ratio
        self.lfp_enable_film = lfp_enable_film
        self.lfp_type = lfp_type
        self.lfp_average_factor = lfp_average_factor

        # === 瓒呭弬鏁?===
        self.vision_dim = vision_dim
        self.llm_dim = llm_dim
        self.num_agg_tokens = num_agg_tokens

        # === 鍔犺浇妯″瀷 ===
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, use_fast=False
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            use_flash_attn=True,
            low_cpu_mem_usage=True,
            _fast_init=False,
        ).to(self._device)

        # === 鑾峰彇 encoder 淇℃伅 ===
        encoder = self.model.vision_model.encoder
        self.num_vision_layers = len(encoder.layers)
        self.mid_layer_idx = self.num_vision_layers // 2
        self.final_layer_idx = self.num_vision_layers - 1

        # === 鎴柇 LM 灞傚埌 14 灞傦紙涓庡師濮?Evo-1 涓€鑷达級 ===
        if hasattr(self.model.language_model, 'model'):
            lm_layers = self.model.language_model.model.layers
        else:
            lm_layers = self.model.language_model.layers
        original_layers = list(lm_layers[:14])
        self.num_lm_layers = len(original_layers)

        # === LFP: 鏇挎崲閮ㄥ垎 LM layer 涓?LFPWrapper ===
        # CogVLA shiftedcos_decay: 浣欏鸡琛板噺閫夋嫨 LFP 灞?
        if self.use_lfp:
            if lfp_target_layers is None:
                # CogVLA shiftedcos_decay_0.85_0.15: per-layer cosine decay
                DECAY_PATTERN = r'(\w+)_decay_(\d+\.\d+)_(\d+\.\d+)'
                match_obj = re.match(DECAY_PATTERN, lfp_type)
                if match_obj:
                    decay_type = match.group(1)
                    max_ratio = float(match.group(2))
                    min_ratio = float(match.group(3))

                    def shifted_cos_with_ratio(avg_ratio, idx, total):
                        return math.cos(idx * math.pi / (total - 1)) / 2 + avg_ratio

                    ratios = [
                        shifted_cos_with_ratio(lfp_average_factor, i, self.num_lm_layers)
                        for i in range(self.num_lm_layers)
                    ]
                    ratios = [max(r, min_ratio) for r in ratios]
                    lfp_target_layers = [
                        i for i in range(self.num_lm_layers)
                        if ratios[i] <= max_ratio
                    ]
                elif lfp_type == 'deep_all':
                    lfp_target_layers = list(range(2, self.num_lm_layers))
                elif lfp_type == 'interleave':
                    lfp_target_layers = list(range(1, self.num_lm_layers, 2))
                else:
                    raise NotImplementedError(f'Unsupported lfp_type: {lfp_type}')
            self.lfp_target_layers = lfp_target_layers
            for idx in lfp_target_layers:
                original_layers[idx] = LFPWrapper(
                    original_layers[idx],
                    hidden_size=llm_dim,
                    router_factor=lfp_keep_ratio,
                    use_film=lfp_enable_film,
                )

        if hasattr(self.model.language_model, 'model'):
            self.model.language_model.model.layers = nn.ModuleList(original_layers)
        else:
            self.model.language_model.layers = nn.ModuleList(original_layers)
        self.model.language_model.lm_head = nn.Identity()

        if hasattr(self.model, "vision_model") and hasattr(self.model.vision_model, "encoder"):
            self.model.vision_model.encoder.gradient_checkpointing = False

        # === 妯″潡1: 瑙嗚 FiLM锛堟瘡灞備竴涓?FiLMModulation锛?===
        if self.use_film_vision:
            self.film_modules = nn.ModuleList([
                FiLMModulation(vision_dim, llm_dim)
                for _ in range(self.num_vision_layers)
            ])

        # === 妯″潡1鎵╁睍: 鑱氬悎 token ===
        if self.use_agg_tokens:
            self.agg_tokens = AggregationTokens(vision_dim, num_agg_tokens)

        # === 妯″潡2: 灞傚姞鏉冭瀺鍚?+ 鎶曞奖鍒?LLM dim ===
        if self.use_layer_fusion:
            self.layer_fusion = MoEAggregator(num_experts=2, seq_dim=llm_dim, router_method="mlp")
            self.vision_to_llm = nn.Linear(vision_dim, llm_dim)

        # === 杩愯鏃剁姸鎬?===
        self._cached_lang_emb: Optional[torch.Tensor] = None

    def _get_lm_layers(self) -> nn.ModuleList:
        if hasattr(self.model.language_model, 'model'):
            return self.model.language_model.model.layers
        return self.model.language_model.layers

    def _get_language_embedding(self, text_prompt: str) -> torch.Tensor:
        tokens = self.tokenizer(text_prompt, return_tensors="pt").to(self._device)
        with torch.no_grad():
            emb = self.model.language_model.get_input_embeddings()(tokens.input_ids)
            lang_emb = emb.mean(dim=1).to(torch.bfloat16)
        return lang_emb

    def _preprocess_images(self, image_tensors):
        if not isinstance(image_tensors, list):
            image_tensors = [image_tensors]

        pixel_values_list = []
        num_tiles_list = []
        for img in image_tensors:
            if isinstance(img, torch.Tensor):
                img = to_pil_image(img)
            tiles = dynamic_preprocess(img, image_size=self.image_size)
            num_tiles_list.append(len(tiles))
            tile_tensors = torch.stack([self.transform(t) for t in tiles])
            pixel_values_list.append(tile_tensors)

        pixel_values = torch.cat(pixel_values_list, dim=0).to(
            dtype=torch.bfloat16, device=self._device
        )
        return pixel_values, num_tiles_list

    def _build_multimodal_prompt(self, num_tiles_list, text_prompt):
        prompt = ""
        for i in range(len(num_tiles_list)):
            prompt += f"Image-{i+1}: <image>\n"
        prompt += text_prompt.strip()

        IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
        IMG_START_TOKEN = "<img>"
        IMG_END_TOKEN = "</img>"

        if self.use_agg_tokens:
            tokens_per_tile = self.num_agg_tokens
        else:
            tokens_per_tile = self.model.num_image_token

        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self._tokens_per_tile = tokens_per_tile

        for tile_count in num_tiles_list:
            token_count = tokens_per_tile * tile_count
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * token_count + IMG_END_TOKEN
            prompt = prompt.replace("<image>", image_tokens, 1)

        return prompt

    def _encode_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        encoder = self.model.vision_model.encoder
        lang_emb = self._cached_lang_emb
        captured = {'mid': None, 'final': None, 'num_patches': None}
        hooks = []

        # 閽╁瓙A: 鍦?layer[0] 涔嬪墠娉ㄥ叆 agg tokens
        if self.use_agg_tokens:
            def make_agg_pre_hook(agg_module):
                def pre_hook(module, input_args):
                    x = input_args[0]
                    B = x.shape[0]
                    agg = agg_module.agg_tokens.to(dtype=x.dtype, device=x.device)
                    agg = agg.expand(B, -1, -1)
                    captured['num_patches'] = x.shape[1]
                    return (torch.cat([x, agg], dim=1),)
                return pre_hook
            h = encoder.layers[0].register_forward_pre_hook(make_agg_pre_hook(self.agg_tokens))
            hooks.append(h)

        # 钩子B1: norm2 pre_hook -> FiLM 放在 attention 和 MLP 之间（CogVLA风格）
        # CogVLA: attn(x) -> x += residual -> FiLM(x*(1+γ)+β) -> norm2(x) -> mlp(x)
        for i in range(self.num_vision_layers):
            if self.use_film_vision:
                film_mod = self.film_modules[i]
                def make_film_pre_hook(fmod):
                    def pre_hook(module, input_args):
                        x = input_args[0]
                        return (fmod(x, lang_emb),)
                    return pre_hook
                h = encoder.layers[i].norm2.register_forward_pre_hook(
                    make_film_pre_hook(film_mod)
                )
                hooks.append(h)

        # 钩子B2: 每层输出捕获 mid/final（不修改输出）
        for i in range(self.num_vision_layers):
            def make_capture_hook(idx):
                def hook_fn(module, input, output):
                    hs = output[0] if isinstance(output, tuple) else output
                    if idx == self.mid_layer_idx:
                        captured['mid'] = hs.detach()
                    if idx == self.final_layer_idx:
                        captured['final'] = hs.detach()
                return hook_fn
            h = encoder.layers[i].register_forward_hook(make_capture_hook(i))
            hooks.append(h)

        try:
            vit_embeds = self.model.extract_feature(pixel_values)

            if self.use_agg_tokens:
                num_patches = captured['num_patches']
                agg_out = vit_embeds[:, num_patches:]
            else:
                agg_out = vit_embeds

            if self.use_layer_fusion and captured['mid'] is not None and captured['final'] is not None:
                if self.use_agg_tokens:
                    num_patches = captured['num_patches']
                    mid_agg = captured['mid'][:, num_patches:]
                    final_agg = captured['final'][:, num_patches:]
                else:
                    mid_agg = captured['mid']
                    final_agg = captured['final']
                    min_t = min(mid_agg.shape[1], final_agg.shape[1])
                    mid_agg = mid_agg[:, :min_t]
                    final_agg = final_agg[:, :min_t]

                fused = self.layer_fusion([mid_agg, final_agg], lang_emb)
                vit_embeds = self.vision_to_llm(fused)
            elif self.use_agg_tokens:
                vit_embeds = self.vision_to_llm(agg_out)

        finally:
            for h in hooks:
                h.remove()

        return vit_embeds

    def _prepare_and_fuse_embeddings(self, prompt, vit_embeds, image_mask, num_tiles_list):
        untruncated_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        true_sequence_length = untruncated_ids.shape[1]

        if true_sequence_length > self.max_text_length:
            logging.warning(
                f"Input prompt truncated: {true_sequence_length} > {self.max_text_length}"
            )

        model_inputs = self.tokenizer(
            prompt, return_tensors="pt", padding="max_length",
            truncation=True, max_length=self.max_text_length,
        ).to(self._device)
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]

        img_token_mask = input_ids == self.img_context_token_id
        img_token_locations = torch.where(img_token_mask)[1]

        input_embeds = self.model.language_model.get_input_embeddings()(input_ids).clone()
        B, N, C = input_embeds.shape

        input_embeds = input_embeds.reshape(B * N, C)
        input_ids_flat = input_ids.reshape(B * N)
        selected = input_ids_flat == self.img_context_token_id

        try:
            input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.dtype)
        except Exception as e:
            vit_flat = vit_embeds.reshape(-1, C)
            n_token = selected.sum()
            logging.warning(f"{e}, using first {n_token} tokens")
            input_embeds[selected] = vit_flat[:n_token]

        input_embeds = input_embeds.reshape(B, N, C)

        tokens_per_tile = self._tokens_per_tile
        current_token_idx = 0
        for i, n_tiles in enumerate(num_tiles_list):
            if not image_mask[i]:
                num_tokens = tokens_per_tile * n_tiles
                start = img_token_locations[current_token_idx]
                end = start + num_tokens
                attention_mask[0, start:end] = 0
            current_token_idx += tokens_per_tile

        return input_embeds, attention_mask

    def get_fused_image_text_embedding_from_tensor_images(
        self,
        image_tensors: List[Union[Image.Image, torch.Tensor]],
        image_mask: torch.Tensor,
        text_prompt: str,
        return_cls_only: bool = True,
    ) -> Optional[torch.Tensor]:
        """
        涓绘祦姘寸嚎锛堜笌鍘熷 Evo-1 杈撳嚭缁撴瀯淇濇寔涓€鑷达級:
          CogVLA: LLM 閫氳繃 CATTEN 鑷洖褰掕緭鍑哄姩浣?token
          Evo-1:  LLM 浠呬綔鐗瑰緛鎻愬彇锛屽彇 CLS token 鈫?鐙珛 Action Head
          鏈慨鏀逛笉鏀瑰彉 Evo-1 鐨?LLM 杈撳嚭缁撴瀯銆?
        """
        # Step 0: 璇█宓屽叆
        lang_emb = self._get_language_embedding(text_prompt)
        self._cached_lang_emb = lang_emb

        # Step 1: 鍥惧儚棰勫鐞?
        pixel_values, num_tiles_list = self._preprocess_images(image_tensors)
        if pixel_values.shape[0] == 0:
            return None

        # Step 2: 瑙嗚缂栫爜锛堥挬瀛? FiLM + agg tokens + 灞傝瀺鍚堬級
        vit_embeds = self._encode_vision(pixel_values)

        # Step 3: 构建 multimodal prompt（用于 LFP visual_token_mask）
        prompt = self._build_multimodal_prompt(num_tiles_list, text_prompt)

        # Step 3b: 从 input_ids 中定位 <IMG_CONTEXT> 位置，设置 LFP visual_token_mask
        if self.use_lfp:
            model_inputs = self.tokenizer(
                prompt, return_tensors="pt", padding="max_length",
                truncation=True, max_length=self.max_text_length,
            ).to(self._device)
            input_ids_check = model_inputs["input_ids"]
            visual_token_mask = (input_ids_check == self.img_context_token_id)
            for idx in self.lfp_target_layers:
                lfp_layer = self._get_lm_layers()[idx]
                if isinstance(lfp_layer, LFPWrapper):
                    lfp_layer.visual_token_mask = visual_token_mask

        # Step 4: 鏋勫缓 prompt + 铻嶅悎宓屽叆
        prompt = self._build_multimodal_prompt(num_tiles_list, text_prompt)
        inputs_embeds, attention_mask = self._prepare_and_fuse_embeddings(
            prompt, vit_embeds, image_mask, num_tiles_list
        )

        # Step 5: LM 鍓嶅悜锛堝師濮?Evo-1 椋庢牸锛氳緭鍑?hidden_states锛?
        outputs = self.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        fused_hidden = outputs.hidden_states[-1].to(torch.float32)

        # 重置 LFP visual_token_mask
        if self.use_lfp:
            for idx in self.lfp_target_layers:
                lfp_layer = self._get_lm_layers()[idx]
                if isinstance(lfp_layer, LFPWrapper):
                    lfp_layer.visual_token_mask = None

        return fused_hidden[:, 0, :] if return_cls_only else fused_hidden

    def get_routing_info(self, text_prompt: str) -> dict:
        lang_emb = self._get_language_embedding(text_prompt)
        info = {}
        if self.use_layer_fusion and hasattr(self, "layer_fusion"):
            info["fusion_weights"] = self.layer_fusion.get_routing_weights(seq_embeds=lang_emb)
        return info


    def freeze_vlm_backbone(self):
        """Freeze VLM backbone but keep CogVLA modules trainable."""
        import torch.nn as nn
        for p in self.model.vision_model.parameters():
            p.requires_grad = False
        for p in self.model.language_model.parameters():
            p.requires_grad = False
        cogvla_module_names = []
        if self.use_film_vision and hasattr(self, "film_modules"):
            cogvla_module_names.append("film_modules")
        if self.use_agg_tokens and hasattr(self, "agg_tokens"):
            cogvla_module_names.append("agg_tokens")
        if self.use_layer_fusion and hasattr(self, "layer_fusion"):
            cogvla_module_names.append("layer_fusion")
        if hasattr(self, "vision_to_llm"):
            cogvla_module_names.append("vision_to_llm")
        if self.use_lfp:
            lfp_layers = self._get_lm_layers()
            for layer in lfp_layers:
                if hasattr(layer, "router"):
                    for p in layer.router.parameters():
                        p.requires_grad = True
        for name in cogvla_module_names:
            module = getattr(self, name)
            if isinstance(module, nn.Module):
                for p in module.parameters():
                    p.requires_grad = True
        print(f"Frozen VLM backbone. Trainable CogVLA modules: {cogvla_module_names} + LFP routers")

