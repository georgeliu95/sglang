# SPDX-License-Identifier: Apache-2.0
"""Public MiniMax H3 model-index admission contract."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Mapping

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    minimax_h3_adaln_gpu_plans,
)
from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import QUALITY_LEVELS
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    minimax_h3_plan_from_batch,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.task_profiles import (
    canonical_minimax_h3_task,
    partition_for_task,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs

_MINIMAX_H3_QUALITY_WORKLOAD = {
    "task": "t2va",
    "width": 1344,
    "height": 768,
    "fps": 24,
    "frame_count": 124,
    "num_inference_steps": 50,
    "flow_shift": 12.0,
    "audio_flow_shift": 3.0,
}


def _string_list(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{path} must be a non-empty list")
    values = tuple(value)
    if any(not isinstance(item, str) or not item for item in values):
        raise ValueError(f"{path} must contain non-empty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{path} must not contain duplicates")
    return values


@dataclass(frozen=True)
class MiniMaxH3ReleaseMetadata:
    schema_version: int
    partition: str
    tasks: tuple[str, ...]
    task_aliases: Mapping[str, str]
    video_sigma_shift: float
    audio_sigma_shift: float
    # trained DMD rungs of a distilled release, unshifted; None keeps the uniform grid
    dmd_denoising_steps: tuple[int, ...] | None = None
    # PDD release: fused per-step output heads, relative to the model dir,
    # with pdd_config.json beside them
    pdd_fused_heads: str | None = None

    @classmethod
    def from_model_index(
        cls, model_index: Mapping[str, Any]
    ) -> MiniMaxH3ReleaseMetadata:
        raw = model_index.get("_minimax_h3")
        if not isinstance(raw, Mapping):
            raise ValueError("model_index.json._minimax_h3 must be an object")
        if raw.get("schema_version") != 1:
            raise ValueError("model_index.json._minimax_h3.schema_version must be 1")
        partition = raw.get("partition")
        if partition not in {"fl2va", "ref2va"}:
            raise ValueError(
                "model_index.json._minimax_h3.partition must be one of fl2va, ref2va"
            )
        tasks = _string_list(raw.get("tasks"), "model_index.json._minimax_h3.tasks")
        aliases = raw.get("task_aliases", {})
        if not isinstance(aliases, Mapping) or any(
            not isinstance(key, str)
            or not key
            or not isinstance(value, str)
            or not value
            for key, value in aliases.items()
        ):
            raise ValueError(
                "model_index.json._minimax_h3.task_aliases must map strings to strings"
            )
        scales = raw.get("sigma_shift_scales")
        if not isinstance(scales, Mapping):
            raise ValueError(
                "model_index.json._minimax_h3.sigma_shift_scales must be an object"
            )
        try:
            video_sigma = float(scales["video"])
            audio_sigma = float(scales["audio"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "model_index.json._minimax_h3.sigma_shift_scales requires numeric "
                "video and audio values"
            ) from exc
        dmd_steps = raw.get("dmd_denoising_steps")
        if dmd_steps is not None:
            if (
                not isinstance(dmd_steps, list)
                or not dmd_steps
                or any(
                    type(step) is not int or not 0 < step <= 1000 for step in dmd_steps
                )
                or any(left <= right for left, right in zip(dmd_steps, dmd_steps[1:]))
            ):
                raise ValueError(
                    "model_index.json._minimax_h3.dmd_denoising_steps must be "
                    "strictly decreasing integers in (0, 1000]"
                )
            dmd_steps = tuple(dmd_steps)
        pdd_fused_heads = raw.get("pdd_fused_heads")
        if pdd_fused_heads is not None and (
            not isinstance(pdd_fused_heads, str)
            or not pdd_fused_heads.endswith(".safetensors")
            or os.path.isabs(pdd_fused_heads)
            or ".." in pdd_fused_heads.split("/")
        ):
            raise ValueError(
                "model_index.json._minimax_h3.pdd_fused_heads must be a relative "
                ".safetensors path inside the model directory"
            )
        metadata = cls(
            schema_version=1,
            partition=partition,
            tasks=tasks,
            task_aliases=dict(aliases),
            video_sigma_shift=video_sigma,
            audio_sigma_shift=audio_sigma,
            dmd_denoising_steps=dmd_steps,
            pdd_fused_heads=pdd_fused_heads,
        )
        for task in metadata.tasks:
            if canonical_minimax_h3_task(task) != task:
                raise ValueError(
                    f"tasks must contain canonical task names, got {task!r}"
                )
            if partition_for_task(task) != partition:
                raise ValueError(
                    f"task {task!r} does not belong to partition {partition!r}"
                )
        for alias, target in metadata.task_aliases.items():
            if target not in metadata.tasks:
                raise ValueError(
                    f"task alias {alias!r} targets undeclared task {target!r}"
                )
            if canonical_minimax_h3_task(alias) != target:
                raise ValueError(
                    f"unsupported task alias mapping {alias!r} -> {target!r}"
                )
        return metadata

    @property
    def sigma_shift_scales(self) -> dict[str, float]:
        return {"video": self.video_sigma_shift, "audio": self.audio_sigma_shift}

    def canonical_task(self, task: str) -> str:
        normalized = task.strip().lower()
        canonical = self.task_aliases.get(normalized, normalized)
        if canonical not in self.tasks:
            raise ValueError(
                f"task {task!r} is not served by MiniMax H3 partition {self.partition!r}; "
                f"supported tasks: {list(self.tasks)!r}"
            )
        if (
            self.partition != "hybrid"
            and partition_for_task(canonical) != self.partition
        ):
            raise ValueError(
                f"task {task!r} resolves outside partition {self.partition!r}"
            )
        return canonical


class MiniMaxH3PartitionAdmissionStage(PipelineStage):
    def __init__(self, metadata: MiniMaxH3ReleaseMetadata, transformer=None) -> None:
        super().__init__()
        self.metadata = metadata
        # The loaded DiT, whose AdaLN cache says whether an online table (and
        # its plan limit) is in use; None checks the server arguments instead.
        self.transformer = transformer

    def _online_adaln_plans(self, server_args: ServerArgs) -> int | None:
        """Plans the online AdaLN table holds, or None when no online build can run."""
        cache = getattr(self.transformer, "adaln_cache", None)
        if cache is not None:
            # After load: a sidecar that loaded drops the online build.
            return cache.max_plans if cache.weight_files is not None else None
        if self.transformer is not None:
            return None  # no AdaLN table at all
        online_possible = (
            server_args.minimax_h3_adaln_online
            # its fallback
            or getattr(server_args, "minimax_h3_adaln_cache_path", None) is not None
        )
        return minimax_h3_adaln_gpu_plans() if online_possible else None

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        task = None if batch.sampling_params is None else batch.sampling_params.task
        if not isinstance(task, str) or not task.strip():
            raise ValueError("MiniMax H3 request task must be a non-empty string")
        self.metadata.canonical_task(task)
        min_steps = MiniMaxH3SamplingParams.min_num_inference_steps
        if batch.num_inference_steps < min_steps:
            raise ValueError(f"MiniMax H3 requires num_inference_steps >= {min_steps}")
        gpu_plans = self._online_adaln_plans(server_args)
        if gpu_plans is not None and batch.num_inference_steps > gpu_plans:
            # Fail here, before the encode stages spend GPU time on a request
            # whose AdaLN rebuild is guaranteed to overflow the slab.
            raise ValueError(
                f"num_inference_steps={batch.num_inference_steps} needs up to "
                f"{batch.num_inference_steps} AdaLN plans but the online "
                f"slab holds {gpu_plans}; raise "
                "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS (or the longest step "
                "count in SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SCHEDULE_STEPS)"
            )
        quality = getattr(batch.sampling_params, "quality", "lossless")
        if quality not in QUALITY_LEVELS:
            raise ValueError(
                f"quality must be one of {list(QUALITY_LEVELS)}, got {quality!r}"
            )
        high_quality = quality == "high"
        if high_quality and not batch.is_warmup:
            server_args.pipeline_config.validate_quality_deployment(server_args)
            plan = minimax_h3_plan_from_batch(batch)
            if plan is None:
                raise ValueError(
                    'MiniMax-H3 quality="high" requires a resolved request plan'
                )
            shape = plan.shape
            actual = {
                "task": plan.task,
                "width": int(shape["width"]),
                "height": int(shape["height"]),
                "fps": int(shape["fps"]),
                "frame_count": int(shape["frame_count"]),
                "num_inference_steps": int(batch.num_inference_steps),
                "flow_shift": float(
                    plan.flow_shift
                    if plan.flow_shift is not None
                    else plan.default_flow_shift
                ),
                "audio_flow_shift": float(
                    plan.audio_flow_shift
                    if plan.audio_flow_shift is not None
                    else plan.default_audio_flow_shift
                ),
            }
            workload = _MINIMAX_H3_QUALITY_WORKLOAD
            capability = current_platform.get_device_capability()
            if (
                os.environ.get("SGLANG_H3_GB10_DELIVERY") == "1"
                and current_platform.is_cuda()
                and capability is not None
                and capability.to_int() == 121
                and "GB10" in current_platform.get_device_name().upper()
                and (actual["width"], actual["height"], actual["frame_count"])
                == (896, 512, 209)
            ):
                workload = {**workload, "width": 896, "height": 512, "frame_count": 209}
            exact_fields = (
                "task",
                "width",
                "height",
                "fps",
                "frame_count",
                "num_inference_steps",
            )
            exact = all(
                actual[name] == workload[name]
                for name in exact_fields
            )
            shifts = math.isclose(
                actual["flow_shift"],
                workload["flow_shift"],
                abs_tol=1e-9,
            ) and math.isclose(
                actual["audio_flow_shift"],
                workload["audio_flow_shift"],
                abs_tol=1e-9,
            )
            if not exact or not shifts:
                raise ValueError(
                    'MiniMax-H3 quality="high" is validated only for '
                    f"{workload}; got {actual}"
                )
        return batch


__all__ = ["MiniMaxH3PartitionAdmissionStage", "MiniMaxH3ReleaseMetadata"]
