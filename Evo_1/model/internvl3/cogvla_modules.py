# ============================================================
# cogvla_modules.py — CogVLA → Evo-1 迁移模块
# ============================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, List, Optional, Tuple


# ============================================================
# 模块1: FiLM 调制 — 视觉编码器逐层调制
# 来源: film_vit_wrapper.py:FiLMedVisionTransformerBlock
# ============================================================

class FiLMModulation(nn.Module):
    """
    FiLM 调制：x = (1 + gamma) * x + beta
    CogVLA: scale=Linear(llm_dim, vision_dim), shift=Linear(llm_dim, vision_dim)
    """
    def __init__(self, vision_dim: int, llm_dim: int):
        super().__init__()
        self.scale = nn.Linear(llm_dim, vision_dim)
        self.shift = nn.Linear(llm_dim, vision_dim)

    def forward(self, x: torch.Tensor, lang_emb: torch.Tensor) -> torch.Tensor:
        gamma = self.scale(lang_emb).unsqueeze(1)
        beta = self.shift(lang_emb).unsqueeze(1)
        return x * (1 + gamma) + beta


# ============================================================
# 模块1扩展: 聚合 token
# 来源: vit_wrapper_reg.py:FiLMedVisionTransformerAggregator
# ============================================================

class AggregationTokens(nn.Module):
    def __init__(self, vision_dim: int, num_agg_tokens: int = 256):
        super().__init__()
        self.num_agg_tokens = num_agg_tokens
        self.agg_tokens = nn.Parameter(torch.randn(1, num_agg_tokens, vision_dim) * 0.02)

    def extract(self, hidden_states: torch.Tensor, num_patches: int) -> torch.Tensor:
        return hidden_states[:, num_patches:num_patches + self.num_agg_tokens]


# ============================================================
# 模块2: 层加权融合 — 单编码器中间层+最后层 指令驱动加权融合
# 来源: router.py:MoEAggregator（跨编码器 → 单编码器 mid+final）
# ============================================================

class MoEAggregator(nn.Module):
    def __init__(self, num_experts=2, seq_dim=896, router_method='mlp'):
        super().__init__()
        self.num_experts = num_experts
        self.router_method = router_method
        self.routing_outcome = None
        if router_method == 'mlp':
            self.router = nn.Sequential(
                nn.Linear(seq_dim, seq_dim),
                nn.GELU(),
                nn.Linear(seq_dim, num_experts),
            )
        else:
            assert router_method == 'add', f'router_method({router_method}) not supported'

    def forward(self, inputs_embeds, seq_embeds):
        hidden_states = torch.zeros_like(inputs_embeds[0])
        bs = inputs_embeds[0].shape[0]
        self.routing_outcome = []

        if self.router_method == 'add':
            ratios = torch.ones(bs, len(inputs_embeds), device=inputs_embeds[0].device)
        else:
            ratios = self.router(seq_embeds)
            ratios = torch.softmax(ratios, dim=-1)

        for i in range(self.num_experts):
            _weighted_embeds = ratios[:, i].view(-1, 1, 1) * inputs_embeds[i]
            hidden_states += _weighted_embeds
            self.routing_outcome.append(_weighted_embeds.abs().mean(dim=-1).mean(dim=-1))

        self.routing_outcome = torch.stack(self.routing_outcome, dim=1)
        return hidden_states

    def get_routing_weights(self, seq_embeds):
        if self.router_method == 'add':
            return None
        ratios = self.router(seq_embeds)
        return torch.softmax(ratios, dim=-1)


# ============================================================
# 模块3: LLM 内 FiLM + 令牌剪枝
# 来源: modeling_llama.py L148-199 (FiLMedTokenRouter), L216-376 (LlamaDecoderLFPLayer)
# ============================================================

def get_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


class TokenRouter(nn.Module):
    """CogVLA: 简单线性路由器"""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.router = nn.Linear(hidden_size, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.router(x)


class FiLMedTokenRouter(nn.Module):
    """
    修正版 FiLMedTokenRouter — 使用 visual_token_mask 替代固定的 1..1+N 位置。
    
    CogVLA 假设序列为 [CLS(1)] [VISUAL(num_vision)] [TEXT] [ACTION] [PAD]。
    Evo-1 序列为 [CLS] [TEXT_PREFIX] [VISUAL] [TEXT_SUFFIX] [INSTRUCTION] [PAD]，
    因此不能硬编码视觉 token 位置，必须通过 mask 指定。
    """
    def __init__(self, hidden_size: int):
        super().__init__()
        self.router = nn.Linear(hidden_size, 2)
        self.scale = get_mlp(hidden_size, hidden_size // 2, hidden_size)
        self.shift = get_mlp(hidden_size, hidden_size // 2, hidden_size)

    def forward(self, x: torch.Tensor, visual_token_mask: torch.Tensor,
                num_pad: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, seq, D) LLM hidden_states
            visual_token_mask: (B, seq) bool — True=visual token position
            num_pad: (B,) padding token count per sample
        Returns:
            router_logits: (B, seq, 2)
        """
        B, S, D = x.shape
        if num_pad is None:
            num_pad = torch.zeros(B, dtype=torch.long, device=x.device)

        # CogVLA: mean-pool 非视觉、非 padding 的 text tokens 作为 FiLM 条件
        text_hidden = []
        for i in range(B):
            n_pad = int(num_pad[i])
            # 文本 = 不是 visual 也不是 padding 的位置
            text_mask = (~visual_token_mask[i]) & (torch.arange(S, device=x.device) < S - n_pad)
            cur_text_hidden = x[i, text_mask, :]
            if cur_text_hidden.shape[0] == 0:
                cur_text_hidden = x[i, :1, :]
            text_hidden.append(cur_text_hidden.mean(dim=0))
        text_hidden = torch.stack(text_hidden)  # (B, D)

        gamma = self.scale(text_hidden).unsqueeze(1)   # (B, 1, D)
        beta = self.shift(text_hidden).unsqueeze(1)     # (B, 1, D)

        # CogVLA: 仅对视觉 token 施加 FiLM
        film_mask = visual_token_mask.unsqueeze(-1).float()  # (B, seq, 1)
        x_filmed = x * (1 + gamma * film_mask) + beta * film_mask

        return self.router(x_filmed)


class LFPWrapper(nn.Module):
    """
    修正版 LFPWrapper — 使用 visual_token_mask 替代 num_vision_tokens 标量。
    
    CogVLA LlamaDecoderLFPLayer 假设序列为 [CLS(1)] [VISUAL(N)] [TEXT] [ACTION] [PAD]。
    Evo-1 的视觉 token 位置不固定（前有 TEXT_PREFIX），必须用 mask 定位。
    """
    def __init__(self, layer: nn.Module, hidden_size: int,
                 router_factor: float = 0.5, use_film: bool = True):
        super().__init__()
        self.layer = layer
        self.router_factor = router_factor

        if use_film:
            self.router = FiLMedTokenRouter(hidden_size)
        else:
            self.router = TokenRouter(hidden_size)

        # 运行时由 embedder 设置
        self.visual_token_mask: Optional[torch.Tensor] = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, ...]:
        B, S, D = hidden_states.shape

        # CogVLA: decode (seq_len==1) → 直接转发
        if S == 1 or self.visual_token_mask is None:
            return self.layer(
                hidden_states, attention_mask=attention_mask,
                position_ids=position_ids, past_key_value=past_key_value,
                output_attentions=output_attentions, use_cache=use_cache, **kwargs
            )

        # === LFP 前向 ===
        # kept_length 在力选逻辑中计算

        # 计算 router logits
        if isinstance(self.router, FiLMedTokenRouter):
            # CogVLA: router receives layernorm'd input
            normed = self.layer.input_layernorm(hidden_states)
            # Compute num_pad from attention_mask
            if attention_mask is not None and attention_mask.dim() >= 2:
                if attention_mask.dim() >= 3:
                    num_pad = (attention_mask[:, 0, -1, :] == torch.finfo(attention_mask.dtype).min).sum(dim=1)
                else:
                    num_pad = (attention_mask == 0).sum(dim=1)
            else:
                num_pad = torch.zeros(B, dtype=torch.long, device=hidden_states.device)
            router_logits = self.router(
                normed,
                visual_token_mask=self.visual_token_mask,
                num_pad=num_pad,
            )
        else:
            router_logits = self.router(hidden_states)

        # CogVLA: force-select — 保留全部非视觉 token，视觉 token 正常竞争
        # CogVLA (modeling_llama.py L331-332):
        #   force_select_mask[:, 0] = force_select_mask[:, 1+num_visual_tokens:] = torch.inf
        num_visual = self.visual_token_mask.sum(dim=1, keepdim=True)  # (B, 1)
        max_visual = int(num_visual.max().item())
        visual_kept = max(int(max_visual * self.router_factor), 1)
        kept_length = S - (max_visual - visual_kept)  # total - pruned_visual

        keep_scores = router_logits[:, :, 1]  # (B, S)
        force_mask = torch.zeros_like(keep_scores)
        force_mask[:, 0] = torch.inf                     # CLS 保送
        force_mask = force_mask.masked_fill(~self.visual_token_mask, torch.inf)  # 非视觉保送
        # 视觉 token: force_mask = 0, 正常评分
        keep_scores = keep_scores + force_mask

        # Topk
        _, router_indices = torch.topk(keep_scores, kept_length, dim=1, sorted=True)
        router_indices, _ = torch.sort(router_indices, dim=1)

        # Gather kept tokens
        kept_tokens = torch.gather(
            hidden_states, dim=1,
            index=router_indices.unsqueeze(-1).expand(-1, -1, D)
        )

        # Adjust mask
        if attention_mask is not None and attention_mask.dim() >= 2:
            kept_attention_mask = torch.gather(attention_mask, dim=1, index=router_indices)
            kept_attention_mask = kept_attention_mask.unsqueeze(1).unsqueeze(2)
            kept_attention_mask = kept_attention_mask.expand(-1, -1, kept_length, -1)
        else:
            kept_attention_mask = None

        if position_ids is not None:
            kept_position_ids = torch.gather(position_ids, dim=1, index=router_indices)
        else:
            kept_position_ids = torch.arange(0, kept_length, device=hidden_states.device).unsqueeze(0).expand(B, -1)

        # Router weights
        kept_scores = torch.gather(keep_scores, dim=1, index=router_indices)
        kept_router_weights = torch.softmax(kept_scores, dim=-1)

        # Forward through wrapped layer
        outputs = self.layer(
            kept_tokens,
            attention_mask=kept_attention_mask,
            position_ids=kept_position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs
        )

        # CogVLA: MLP output *= router_weights
        hs = outputs[0] * kept_router_weights.unsqueeze(-1).to(outputs[0].dtype)

        # Scatter back
        full_hs = hidden_states.scatter(
            dim=1,
            index=router_indices.unsqueeze(-1).expand(-1, -1, D),
            src=hs
        )

        result = (full_hs,) + outputs[1:]
        return result
