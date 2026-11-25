# SPDX-License-Identifier: Apache-2.0
"""Start the online AdaLN build when a MiniMax H3 request arrives.

The AdaLN table depends only on the request's timestep schedule, which is
known before text encoding. This stage computes the schedule with the
timestep stage's own code, stores it in ``batch.extra`` (so the timestep stage
reuses it rather than recomputing it), and hands each step's unique timesteps
to the transformer. The transformer builds the table in the background, and
denoising joins that build.

Only plain text-to-video-audio requests are prefetched. For those, every step
uses exactly the video and the audio timestep (see
``_expand_step_timesteps``). A prediction that does not match costs nothing
but the overlap: denoising builds whatever plan is missing, as before.
"""

from __future__ import annotations

import torch

from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _unwrap_prefetch_target(module):
    """The DiT under compile/parallel wrappers, if it can prefetch."""
    for _ in range(4):
        if hasattr(module, "prefetch_adaln_plans"):
            return module
        inner = getattr(module, "_orig_mod", None) or getattr(module, "module", None)
        if inner is None:
            return None
        module = inner
    return None


class MiniMaxH3AdalnPrefetchStage(PipelineStage):
    def __init__(self, *, transformer, timestep_stage) -> None:
        super().__init__()
        self.transformer = transformer
        self.timestep_stage = timestep_stage

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        try:
            self._prefetch(batch)
        except Exception as exc:  # a prefetch must never fail the request
            logger.warning("MiniMax H3 AdaLN prefetch skipped: %s", exc)
        return batch

    def run_grouped_requests(
        self, batches: list[Req], server_args: ServerArgs
    ) -> list[Req]:
        return [self(batch, server_args) for batch in batches]

    def _prefetch(self, batch: Req) -> None:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
            MINIMAX_H3_SIGMAS_EXTRA_KEY,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
            minimax_h3_plan_from_batch,
        )

        model = _unwrap_prefetch_target(self.transformer)
        if model is None:
            return
        plan = minimax_h3_plan_from_batch(batch)
        if plan is None or plan.materials:
            return  # conditioned requests add condition timesteps; build at denoise start
        if getattr(self.timestep_stage, "_pdd_config", None) is not None:
            return  # PDD rewrites the schedule after generating it
        self.timestep_stage._generate_sigmas_from_plan(batch, plan)
        sigmas = batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY]
        # The denoise loop's own arithmetic: Python-float 1 - sigma, then fp32.
        video = [float(v) for v in sigmas["video"]]
        audio = [float(v) for v in sigmas["audio"]]
        step_timesteps = []
        # Only the entry layout keeps a subset of (timestep, token type) pairs.
        entries = bool(getattr(model, "uses_adaln_step_combos", False))
        step_combos = [] if entries else None
        for v, a in zip(video[:-1], audio[:-1]):
            pair = torch.tensor([1.0 - v, 1.0 - a], dtype=torch.float32)
            unique = torch.unique(pair, sorted=True)
            values = unique.tolist()
            video_slot = values.index(pair[0].item())
            audio_slot = values.index(pair[1].item())
            step_timesteps.append(unique)
            if not entries:
                continue
            # Visual and text rows (and padding) carry the video timestep,
            # audio rows the audio timestep: slot x 3 + type (0 visual,
            # 1 text, 2 audio). Denoising checks this against the real layout.
            step_combos.append(
                frozenset({video_slot * 3, video_slot * 3 + 1, audio_slot * 3 + 2})
            )
        model.prefetch_adaln_plans(step_timesteps, step_combos)
