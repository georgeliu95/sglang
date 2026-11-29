# SPDX-License-Identifier: Apache-2.0
import os
from dataclasses import dataclass, field
from enum import Enum

from sglang.multimodal_gen.configs.models.dits.base import DiTArchConfig, DiTConfig
from sglang.multimodal_gen.configs.models.dits.minimax_h3_vdn import (
    VDNHybridAttentionArchConfig,
)

MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT = 64
MINIMAX_H3_ADALN_MODALITY_NUM = 3
_SPARK_RDMA_ULYSSES_SIZES = (2, 4, 8)


def minimax_h3_packed_sequence_alignment(ulysses_size: int | None = None) -> int:
    """Rows the packed sequence is padded to a multiple of (trailing padding; the used length is kept).

    MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT (one Sage K group), except on the GB10 delivery's Spark RDMA head-group path
    (SGLANG_H3_GB10_DELIVERY=1 with 2, 4 or 8 Ulysses ranks): that times the Ulysses size, so every rank's shard holds
    whole 64-row groups. No Sage Q (32-row) or K (64-row) scale group then spans two ranks, and the QKV epilogue's
    per-shard Q / K statistics replace FlashInfer's grouped abs-max passes. ulysses_size defaults to the server's
    Ulysses degree.
    """
    if os.getenv("SGLANG_H3_GB10_DELIVERY") != "1":
        return MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
    if ulysses_size is None:
        from sglang.multimodal_gen.runtime.server_args import get_global_server_args

        ulysses_size = get_global_server_args().ulysses_degree or 1
    if ulysses_size not in _SPARK_RDMA_ULYSSES_SIZES:
        return MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
    return MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT * ulysses_size


class MiniMaxH3AdalnOnline(str, Enum):
    """How the online AdaLN table is built.

    checkpoint: the original build, adaln_proj read through the page cache, one GEMM per plan, the table per plan.
    direct: adaln_proj read with O_DIRECT into two pinned staging buffers and copied H2D on a copy stream, layers
      double-buffered so the next read overlaps the current projections; same-width plans projected in one GEMM where
      cuBLAS gives the per-plan bits (checked on every build); plain text-to-video-audio requests start the build when
      they arrive. No page cache is left behind. The table per plan.
    direct-entry: direct, with the table per (plan, timestep, token type) entry: only the pairs a request's tokens use
      stay on the device (t2va: 3 of 6 per plan). An export run writes a format-3 sidecar.
    """

    CHECKPOINT = "checkpoint"
    DIRECT = "direct"
    DIRECT_ENTRY = "direct-entry"


class MiniMaxH3AdalnShare(str, Enum):
    """Whether and how ranks share the direct build: ranks 1..N-1 read and project the layers round-robin, rank 0 reads
    nothing (with single-copy text encoding it is the rank reading the text encoder from its drive), and every layer is
    broadcast from the rank that built it.

    off: every rank builds alone. rdma: ulysses_head_pipeline's spark_rdma SparkCommunicator (RoCE, binomial tree; 2, 4
    or 8 ranks), connected at load and closed after each build's exchange. gloo: the build's own Gloo group. auto: rdma
    when every rank can use it, else gloo; a build whose exchange is below the RDMA threshold goes over Gloo.
    """

    OFF = "off"
    AUTO = "auto"
    RDMA = "rdma"
    GLOO = "gloo"


@dataclass(frozen=True)
class MiniMaxH3AdalnOptions:
    online: MiniMaxH3AdalnOnline
    share: MiniMaxH3AdalnShare

    @property
    def direct(self) -> bool:
        """O_DIRECT reads, layer pipeline, batched GEMM and request-start prefetch."""
        return self.online is not MiniMaxH3AdalnOnline.CHECKPOINT

    @property
    def entry(self) -> bool:
        return self.online is MiniMaxH3AdalnOnline.DIRECT_ENTRY


# Tests select another build here (the per-plan direct layout, a forced share transport); serving never sets them.
_ADALN_ONLINE_FOR_TESTS: MiniMaxH3AdalnOnline | None = None
_ADALN_SHARE_FOR_TESTS: MiniMaxH3AdalnShare | None = None


def minimax_h3_adaln_options() -> MiniMaxH3AdalnOptions:
    """The online AdaLN build: direct-entry with the automatic shared build under the GB10 delivery
    (SGLANG_H3_GB10_DELIVERY=1), where the online build is the fallback behind a prebuilt sidecar; the original
    checkpoint build, every rank alone, otherwise."""
    delivery = os.getenv("SGLANG_H3_GB10_DELIVERY") == "1"
    online = _ADALN_ONLINE_FOR_TESTS or (
        MiniMaxH3AdalnOnline.DIRECT_ENTRY if delivery else MiniMaxH3AdalnOnline.CHECKPOINT
    )
    share = _ADALN_SHARE_FOR_TESTS or (
        MiniMaxH3AdalnShare.AUTO
        if delivery and online is not MiniMaxH3AdalnOnline.CHECKPOINT
        else MiniMaxH3AdalnShare.OFF
    )
    if online is MiniMaxH3AdalnOnline.CHECKPOINT and share is not MiniMaxH3AdalnShare.OFF:
        raise ValueError(f"the checkpoint AdaLN build cannot be shared (share={share.value})")
    return MiniMaxH3AdalnOptions(online, share)


def minimax_h3_adaln_schedule_steps(spec: str | None) -> list[int]:
    """Step counts from SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SCHEDULE_STEPS ("50" or "50,30")."""
    if not spec:
        return []
    try:
        steps = [
            int(part) for part in spec.replace(";", ",").split(",") if part.strip()
        ]
    except ValueError:
        steps = [0]
    if any(step <= 0 for step in steps):
        raise ValueError(
            f"SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SCHEDULE_STEPS={spec!r}: expected "
            'positive step counts separated by commas, such as "50" or "50,30"'
        )
    return steps


def minimax_h3_adaln_gpu_plans() -> int:
    """Plans the online AdaLN GPU table holds: what request admission and the loader both use.

    SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS when set; else one plan per
    step of the longest SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SCHEDULE_STEPS
    schedule; else the GPU_PLANS default.
    """
    from sglang.multimodal_gen import envs

    if "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS" not in os.environ:
        steps = minimax_h3_adaln_schedule_steps(
            envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SCHEDULE_STEPS
        )
        if steps:
            return max(steps)
    try:
        return envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS
    except ValueError as exc:
        raise ValueError(
            f"SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS: {exc}"
        ) from None


def minimax_h3_adaln_page_bytes(num_layers: int, hidden_size: int) -> int:
    """Bytes of one (plan, timestep) AdaLN entry: every block's params plus the final layer's, bf16."""
    return (
        num_layers * 6 * MINIMAX_H3_ADALN_MODALITY_NUM * hidden_size + 2 * hidden_size
    ) * 2


@dataclass
class MiniMaxH3DiTArchConfig(DiTArchConfig):
    # accept Diffusers/PEFT aliases in the source-to-native model mapping
    # H3 fuses Q/K/V, so split projections are stacked for the fused LoRA layer
    param_names_mapping: dict = field(
        default_factory=lambda: {
            r"^model\.diffusion_model\.(.*)$": r"\1",
            r"^(.*)\.weight_scale$": r"\1.weight_scale_inv",
            r"^(.*\.lora_[AB])\.[^.]+$": r"\1",
            r"^base_model\.model\.(.*\.lora_[AB])$": r"\1",
            r"^transformer\.(.*\.lora_[AB])$": r"\1",
            r"^proj_in\.(.*)$": r"video_patch_proj.\1",
            r"^audio_proj_in\.(.*)$": r"audio_patch_proj.\1",
            r"^context_embedder\.(.*)$": r"condition_proj.\1",
            r"^time_embedder\.linear_1\.(.*)$": r"time_embedder.proj_in.\1",
            r"^time_embedder\.linear_2\.(.*)$": r"time_embedder.proj_out.\1",
            r"^time_embedder\.table$": r"adaln_t_table",
            r"^norm_out\.norm\.(.*)$": r"final_layer.norm.\1",
            r"^norm_out\.folded_bias$": r"final_layer.adaln_proj.linear.bias",
            r"^norm_out\.linear\.(.*)$": r"final_layer.adaln_proj.linear.\1",
            r"^proj_out\.(.*)$": r"final_layer.video_out.\1",
            r"^audio_proj_out\.(.*)$": r"final_layer.audio_out.\1",
            r"^transformer_blocks\.(\d+)\.adaln_proj\.linear\.(.*)$": r"blocks.\1.adaln_proj.linear.\2",
            r"^transformer_blocks\.(\d+)\.adaln_proj\.folded_bias$": r"blocks.\1.adaln_proj.linear.bias",
            r"^transformer_blocks\.(\d+)\.attn\.to_q\.(.*)$": (
                r"blocks.\1.attn.qkv_proj.\2",
                0,
                3,
            ),
            r"^transformer_blocks\.(\d+)\.attn\.to_k\.(.*)$": (
                r"blocks.\1.attn.qkv_proj.\2",
                1,
                3,
            ),
            r"^transformer_blocks\.(\d+)\.attn\.to_v\.(.*)$": (
                r"blocks.\1.attn.qkv_proj.\2",
                2,
                3,
            ),
            r"^transformer_blocks\.(\d+)\.attn\.to_out\.0\.(.*)$": r"blocks.\1.attn.out_proj.\2",
            r"^transformer_blocks\.(\d+)\.attn\.to_gate_compress\.(.*)$": r"blocks.\1.attn.to_gate_compress.\2",
            # VDN-H3 hybrid attention module (see minimax_h3_vdn_attention)
            r"^transformer_blocks\.(\d+)\.attn\.(linear_attention|softmax_gate|to_out_linear)\.(.*)$": r"blocks.\1.attn.hybrid.\2.\3",
            r"^transformer_blocks\.(\d+)\.attn\.norm_q\.(.*)$": r"blocks.\1.attn.q_norm.\2",
            r"^transformer_blocks\.(\d+)\.attn\.norm_k\.(.*)$": r"blocks.\1.attn.k_norm.\2",
            r"^transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.*)$": r"blocks.\1.mlp.fc1.\2",
            r"^transformer_blocks\.(\d+)\.ff\.net\.2\.(.*)$": r"blocks.\1.mlp.fc2.\2",
            r"^transformer_blocks\.(\d+)\.norm([12])\.(.*)$": r"blocks.\1.norm\2.\3",
            r"^token_refiner\.final_norm\.(.*)$": r"token_refiner.final_norm.\1",
            r"^token_refiner\.refiner_blocks\.(\d+)\.attn\.to_q\.(.*)$": (
                r"token_refiner.blocks.\1.attn.qkv_proj.\2",
                0,
                3,
            ),
            r"^token_refiner\.refiner_blocks\.(\d+)\.attn\.to_k\.(.*)$": (
                r"token_refiner.blocks.\1.attn.qkv_proj.\2",
                1,
                3,
            ),
            r"^token_refiner\.refiner_blocks\.(\d+)\.attn\.to_v\.(.*)$": (
                r"token_refiner.blocks.\1.attn.qkv_proj.\2",
                2,
                3,
            ),
            r"^token_refiner\.refiner_blocks\.(\d+)\.attn\.to_out\.0\.(.*)$": r"token_refiner.blocks.\1.attn.out_proj.\2",
            r"^token_refiner\.refiner_blocks\.(\d+)\.attn\.norm_q\.(.*)$": r"token_refiner.blocks.\1.attn.q_norm.\2",
            r"^token_refiner\.refiner_blocks\.(\d+)\.attn\.norm_k\.(.*)$": r"token_refiner.blocks.\1.attn.k_norm.\2",
            r"^token_refiner\.refiner_blocks\.(\d+)\.ff\.net\.0\.proj\.(.*)$": r"token_refiner.blocks.\1.mlp.fc1.\2",
            r"^token_refiner\.refiner_blocks\.(\d+)\.ff\.net\.2\.(.*)$": r"token_refiner.blocks.\1.mlp.fc2.\2",
            r"^token_refiner\.refiner_blocks\.(\d+)\.norm([12])\.(.*)$": r"token_refiner.blocks.\1.norm\2.\3",
        }
    )

    # Kohya `networks.lora_minimax_h3` uses lora_unet_blocks_* + lora_down/up.
    # The format adapter rewrites these first; keep the aliases here in case a
    # raw key still reaches the loader.
    lora_param_names_mapping: dict = field(
        default_factory=lambda: {
            r"^lora_unet_blocks_(\d+)_attn_qkv_proj\.lora_down$": r"blocks.\1.attn.qkv_proj.lora_A",
            r"^lora_unet_blocks_(\d+)_attn_qkv_proj\.lora_up$": r"blocks.\1.attn.qkv_proj.lora_B",
            r"^lora_unet_blocks_(\d+)_attn_qkv_proj\.(lora_[AB]|alpha)$": r"blocks.\1.attn.qkv_proj.\2",
            r"^lora_unet_blocks_(\d+)_attn_out_proj\.lora_down$": r"blocks.\1.attn.out_proj.lora_A",
            r"^lora_unet_blocks_(\d+)_attn_out_proj\.lora_up$": r"blocks.\1.attn.out_proj.lora_B",
            r"^lora_unet_blocks_(\d+)_attn_out_proj\.(lora_[AB]|alpha)$": r"blocks.\1.attn.out_proj.\2",
            r"^lora_unet_blocks_(\d+)_mlp_fc1\.lora_down$": r"blocks.\1.mlp.fc1.lora_A",
            r"^lora_unet_blocks_(\d+)_mlp_fc1\.lora_up$": r"blocks.\1.mlp.fc1.lora_B",
            r"^lora_unet_blocks_(\d+)_mlp_fc1\.(lora_[AB]|alpha)$": r"blocks.\1.mlp.fc1.\2",
            r"^lora_unet_blocks_(\d+)_mlp_fc2\.lora_down$": r"blocks.\1.mlp.fc2.lora_A",
            r"^lora_unet_blocks_(\d+)_mlp_fc2\.lora_up$": r"blocks.\1.mlp.fc2.lora_B",
            r"^lora_unet_blocks_(\d+)_mlp_fc2\.(lora_[AB]|alpha)$": r"blocks.\1.mlp.fc2.\2",
        }
    )

    num_layers: int = 50
    token_refiner_num_layers: int = 2
    hidden_size: int = 5376
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    ffn_hidden_size: int = 14336
    latents_dim: int = 24
    audio_latents_dim: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    timestep_input_dim: int = 256
    time_embed_hidden_size: int = 5376
    time_embed_dim: int = 2688
    # Pruned checkpoints replace the timestep MLP with a sampled AdaLN curve.
    adaln_curve_grid: int | None = None
    adaln_out_features: int = 18 * 5376
    final_adaln_out_features: int = 2 * 5376
    rope_inv_freq_len: int = 16
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    qkv_checkpoint_grouped: bool = True
    checkpoint_uses_diffusers_layout: bool = False
    checkpoint_qkv_layout: str | None = None
    adaln_affine_input_dim: int | None = None
    has_gate_compress: bool = False
    # VDN-H3: None for the dense model; set from transformer/config.json
    hybrid_attention: VDNHybridAttentionArchConfig | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.patch_size, list):
            self.patch_size = tuple(self.patch_size)
        if len(self.patch_size) != 3:
            raise ValueError(f"patch_size must have 3 values, got {self.patch_size}.")
        self.num_channels_latents = self.latents_dim
        if isinstance(self.hybrid_attention, dict):
            self.hybrid_attention = VDNHybridAttentionArchConfig.from_transform_config(
                self.hybrid_attention
            )


@dataclass
class MiniMaxH3DiTConfig(DiTConfig):
    arch_config: MiniMaxH3DiTArchConfig = field(default_factory=MiniMaxH3DiTArchConfig)

    def update_model_arch(self, source_model_dict: dict) -> None:
        aliases = {
            "num_refiner_layers": "token_refiner_num_layers",
            "ffn_dim": "ffn_hidden_size",
            "in_channels": "latents_dim",
            "audio_in_channels": "audio_latents_dim",
            "freq_dim": "timestep_input_dim",
            "time_embed_hidden_dim": "time_embed_hidden_size",
            "rope_freq_dim": "rope_inv_freq_len",
        }
        model_dict = {
            aliases.get(key, key): value for key, value in source_model_dict.items()
        }
        if source_model_dict.get("_class_name") == "MiniMaxH3PrunedTransformer3DModel":
            model_dict["adaln_affine_input_dim"] = source_model_dict["time_embed_dim"]
            model_dict["time_embed_dim"] = source_model_dict["adaln_rank"]
            model_dict["adaln_curve_grid"] = source_model_dict["time_table_size"]
        hybrid = model_dict.get("hybrid_attention")
        if isinstance(hybrid, dict):
            model_dict["hybrid_attention"] = (
                VDNHybridAttentionArchConfig.from_transform_config(hybrid)
            )
        super().update_model_arch(model_dict)


__all__ = [
    "MINIMAX_H3_ADALN_MODALITY_NUM",
    "MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT",
    "MiniMaxH3DiTArchConfig",
    "minimax_h3_packed_sequence_alignment",
    "MiniMaxH3DiTConfig",
]
