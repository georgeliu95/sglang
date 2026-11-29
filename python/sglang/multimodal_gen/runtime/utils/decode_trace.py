# SPDX-License-Identifier: Apache-2.0
"""SGLANG_H3_DECODE_TRACE=1 (diagnostic, off by default): a timeline of the decode stage without changing it.

mark() records a host timestamp and (gpu=True) a CUDA event on the current stream, never synchronized there. dump()
runs once after the decode, synchronizes, and prints every mark as
"[decode-trace] TAG rankR host H ms gpu G ms THREAD LABEL" relative to the first mark, so the host/GPU overlap of
the decode itself is the same as without the trace. Off: every call returns at once.
"""

import os
import sys
import threading
import time

import torch

_ON = os.environ.get("SGLANG_H3_DECODE_TRACE") == "1"
_lock = threading.Lock()
_marks: list = []


def enabled() -> bool:
    return _ON


def mark(label: str, gpu: bool = True) -> None:
    """gpu=False from threads that must not record on the caller's stream (the video encoder's writer)."""
    if not _ON:
        return
    event = None
    if gpu and torch.cuda.is_available():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
    with _lock:
        _marks.append((label, time.perf_counter(), event, threading.current_thread().name))


def dump(tag: str) -> None:
    if not _ON:
        return
    with _lock:
        marks = list(_marks)
        _marks.clear()
    if not marks:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    rank = "?"
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = str(torch.distributed.get_rank())
    print(f"[decode-trace] {tag} rank{rank} CUDA_DEVICE_MAX_CONNECTIONS={os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS', 'unset')}",
          file=sys.stderr, flush=True)
    host0 = marks[0][1]
    first_event = next((m[2] for m in marks if m[2] is not None), None)
    for label, host, event, thread in marks:
        gpu = (f"{first_event.elapsed_time(event):9.1f}" if event is not None and first_event is not None
               else "        -")
        print(f"[decode-trace] {tag} rank{rank} host {1000 * (host - host0):9.1f} ms gpu {gpu} ms "
              f"{thread[:12]:12s} {label}", file=sys.stderr, flush=True)
