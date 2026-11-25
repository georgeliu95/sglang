# SPDX-License-Identifier: Apache-2.0
"""Direct I/O for the MiniMax H3 AdaLN cache: checkpoint and sidecar tensors to device memory.

DGX Spark (GB10) has no native GPUDirect Storage, so file bytes reach device
memory through host memory either way. This module reads them with O_DIRECT,
so no page-cache copy is left behind on the shared host/device pool. The bytes
land in two small pinned staging buffers, and each filled buffer goes to the
copy engine as an async H2D copy. The drive read of one chunk then overlaps
the copy of the previous one.

The pinned staging stays a fixed, small size (2 x chunk) instead of growing
with the tensor.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import struct
import time
from dataclasses import dataclass, field

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

DIRECT_ALIGN = 4096

_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
_DTYPE_NAMES = {dtype: name for name, dtype in _DTYPES.items()}


@dataclass(frozen=True)
class TensorExtent:
    """Where one safetensors tensor's bytes sit in its file."""

    path: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    offset: int  # absolute byte offset in the file
    nbytes: int

    def rows(self, start: int, count: int) -> TensorExtent:
        """The extent of rows [start, start + count) of a row-major tensor."""
        if not self.shape or start < 0 or start + count > self.shape[0]:
            raise ValueError(
                f"{self.path}: row slice [{start}, {start + count}) out of range"
            )
        row_bytes = self.nbytes // self.shape[0]
        return TensorExtent(
            self.path,
            self.dtype,
            (count,) + self.shape[1:],
            self.offset + start * row_bytes,
            count * row_bytes,
        )


def read_safetensors_header(
    path: str,
) -> tuple[dict[str, TensorExtent], dict[str, str]]:
    """Tensor extents and string metadata of a safetensors file, without mapping it."""
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: not a safetensors file")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len > os.fstat(handle.fileno()).st_size - 8:
            raise ValueError(
                f"{path}: safetensors header length {header_len} exceeds the file"
            )
        header = json.loads(handle.read(header_len))
    base = 8 + header_len
    extents: dict[str, TensorExtent] = {}
    try:
        metadata = header.pop("__metadata__", None) or {}
        if not isinstance(metadata, dict):
            raise TypeError("__metadata__ is not an object")
        for name, info in header.items():
            dtype = _DTYPES.get(info["dtype"])
            if dtype is None:
                raise ValueError(
                    f"{path}: unsupported dtype {info['dtype']!r} for {name}"
                )
            start, end = (int(v) for v in info["data_offsets"])
            extents[name] = TensorExtent(
                path,
                dtype,
                tuple(int(d) for d in info["shape"]),
                base + start,
                end - start,
            )
    except (AttributeError, KeyError, OverflowError, TypeError) as exc:
        # A malformed header (not an object, a descriptor without a field)
        # is a bad file like any other, not a crash of the caller.
        raise ValueError(
            f"{path}: malformed safetensors header ({type(exc).__name__}: {exc})"
        ) from exc
    return extents, metadata


def index_safetensors(paths: list[str]) -> dict[str, TensorExtent]:
    """Tensor name -> extent across a checkpoint's shards."""
    index: dict[str, TensorExtent] = {}
    for path in paths:
        extents, _ = read_safetensors_header(path)
        index.update(extents)
    return index


def read_small_tensor(extent: TensorExtent) -> torch.Tensor:
    """A small tensor read with ordinary buffered I/O into a CPU tensor."""
    with open(extent.path, "rb") as handle:
        handle.seek(extent.offset)
        raw = handle.read(extent.nbytes)
    if len(raw) != extent.nbytes:
        raise ValueError(f"{extent.path}: short read at offset {extent.offset}")
    return (
        torch.frombuffer(bytearray(raw), dtype=extent.dtype)
        .reshape(extent.shape)
        .clone()
    )


def _flat_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).view(torch.uint8)


def write_aligned_safetensors(
    path: str,
    tensors: list[tuple[str, torch.Tensor]],
    metadata: dict[str, str],
) -> dict[str, str]:
    """Write a safetensors file whose data section starts 4 KiB aligned.

    Tensors are laid out back to back in the given order (safetensors allows
    no gaps between them), so the first, largest one can be read with O_DIRECT
    straight from its offset. The metadata gains ``sha256.<name>`` for every
    tensor so a reader can check the bytes it streamed. The file must not
    exist yet: it is written next to the target and hard-linked into place.
    Returns the digests.
    """
    if os.path.exists(path):
        raise FileExistsError(f"refusing to overwrite {path}")
    cpu = [(name, tensor.detach().contiguous().cpu()) for name, tensor in tensors]
    digests: dict[str, str] = {}
    header: dict[str, dict] = {}
    offset = 0
    for name, tensor in cpu:
        raw = _flat_bytes(tensor).numpy()
        digests[name] = hashlib.sha256(memoryview(raw)).hexdigest()
        header[name] = {
            "dtype": _DTYPE_NAMES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + raw.nbytes],
        }
        offset += raw.nbytes
    meta = dict(metadata)
    meta.update({f"sha256.{name}": digest for name, digest in digests.items()})
    header = {"__metadata__": meta, **header}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    # Pad with spaces (valid trailing JSON whitespace) so the data starts aligned.
    pad = (-(8 + len(encoded))) % DIRECT_ALIGN
    encoded += b" " * pad
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.partial.{os.getpid()}"
    with open(tmp, "xb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for _, tensor in cpu:
            handle.write(memoryview(_flat_bytes(tensor).numpy()))
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(tmp, path)  # fails instead of replacing an existing file
    finally:
        os.unlink(tmp)
    return digests


@dataclass
class ReadStats:
    bytes: int = 0
    seconds: float = 0.0
    direct_files: set[str] = field(default_factory=set)
    buffered_files: set[str] = field(default_factory=set)

    def describe(self) -> str:
        gib = self.bytes / 2**30
        rate = gib / self.seconds if self.seconds > 0 else float("nan")
        paths = []
        if self.direct_files:
            paths.append(f"O_DIRECT x{len(self.direct_files)} file(s)")
        if self.buffered_files:
            paths.append(
                f"buffered x{len(self.buffered_files)} file(s), O_DIRECT refused"
            )
        return f"{gib:.2f} GiB in {self.seconds:.2f} s ({rate:.1f} GiB/s, {', '.join(paths) or 'no reads'})"


class StagedDirectReader:
    """File bytes -> device memory via O_DIRECT reads into pinned staging buffers.

    Each staging buffer is reused only after the copy engine has finished the
    previous H2D copy out of it, so ``buffers`` chunks are in flight at most.
    All copies run on ``self.stream``; callers order their own stream after
    ``record()``.
    """

    def __init__(
        self, *, chunk_bytes: int, device: torch.device, buffers: int = 2
    ) -> None:
        chunk = max(DIRECT_ALIGN, chunk_bytes // DIRECT_ALIGN * DIRECT_ALIGN)
        self.chunk_bytes = chunk
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self._buffers: list[torch.Tensor] = []
        self._views: list[memoryview] = []
        for _ in range(buffers):
            buffer = torch.empty(chunk, dtype=torch.uint8, pin_memory=True)
            if buffer.data_ptr() % DIRECT_ALIGN:
                # Pinned blocks start page-aligned; over-allocate if one ever does not.
                raw = torch.empty(
                    chunk + DIRECT_ALIGN, dtype=torch.uint8, pin_memory=True
                )
                shift = (-raw.data_ptr()) % DIRECT_ALIGN
                buffer = raw[shift : shift + chunk]
            self._buffers.append(buffer)
            self._views.append(memoryview(buffer.numpy()))
        self._events: list[torch.cuda.Event | None] = [None] * buffers
        self._next = 0
        self._fds: dict[str, tuple[int, bool]] = {}
        self.stats = ReadStats()

    @property
    def pinned_bytes(self) -> int:
        return sum(buffer.numel() for buffer in self._buffers)

    def _fd(self, path: str) -> tuple[int, bool]:
        entry = self._fds.get(path)
        if entry is None:
            direct = hasattr(os, "O_DIRECT")
            try:
                fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
            except OSError as exc:
                if not direct or exc.errno != errno.EINVAL:
                    raise
                fd, direct = os.open(path, os.O_RDONLY), False
            entry = (fd, direct)
            self._fds[path] = entry
        return entry

    def _reopen_buffered(self, path: str) -> tuple[int, bool]:
        fd, _ = self._fds.pop(path)
        os.close(fd)
        entry = (os.open(path, os.O_RDONLY), False)
        self._fds[path] = entry
        return entry

    def _fill(self, path: str, index: int, position: int, span: int) -> int:
        fd, direct = self._fd(path)
        view = self._views[index]
        done = 0
        while done < span:
            want = span - done
            try:
                got = os.preadv(fd, [view[done:span]], position + done)
            except OSError as exc:
                if direct and exc.errno == errno.EINVAL:
                    fd, direct = self._reopen_buffered(path)
                    continue
                raise
            if got <= 0:
                break
            done += got
            if direct and got < want:
                break  # an O_DIRECT short read only happens at end of file
        (self.stats.direct_files if direct else self.stats.buffered_files).add(path)
        return done

    def read_into(
        self,
        extent: TensorExtent,
        destination: torch.Tensor,
        *,
        digest: hashlib._Hash | None = None,
    ) -> None:
        """Copy ``extent``'s bytes into ``destination`` (a flat uint8 device tensor)."""
        if destination.dtype != torch.uint8 or destination.numel() != extent.nbytes:
            raise ValueError(
                "destination must be a flat uint8 tensor of the extent's size"
            )
        start = extent.offset & ~(DIRECT_ALIGN - 1)
        end = (extent.offset + extent.nbytes + DIRECT_ALIGN - 1) & ~(DIRECT_ALIGN - 1)
        began = time.perf_counter()
        position = start
        while position < end:
            span = min(self.chunk_bytes, end - position)
            index = self._next
            self._next = (index + 1) % len(self._buffers)
            pending = self._events[index]
            if pending is not None:
                pending.synchronize()  # the copy engine is done with this buffer
            got = self._fill(extent.path, index, position, span)
            lo = max(position, extent.offset)
            hi = min(position + got, extent.offset + extent.nbytes)
            if hi > lo:
                if digest is not None:
                    digest.update(self._views[index][lo - position : hi - position])
                source = self._buffers[index][lo - position : hi - position]
                with torch.cuda.stream(self.stream):
                    destination[lo - extent.offset : hi - extent.offset].copy_(
                        source, non_blocking=True
                    )
                event = torch.cuda.Event()
                event.record(self.stream)
                self._events[index] = event
            if position + got < min(position + span, extent.offset + extent.nbytes):
                raise OSError(
                    f"{extent.path}: short read at {position + got} "
                    f"(needed up to {extent.offset + extent.nbytes})"
                )
            position += span
        self.stats.bytes += extent.nbytes
        self.stats.seconds += time.perf_counter() - began

    def staging_buffers(self) -> list[torch.Tensor]:
        """The pinned staging, idle (every copy out of it finished), for other host transfers."""
        self.stream.synchronize()
        self._events = [None] * len(self._events)
        return list(self._buffers)

    def record(self) -> torch.cuda.Event:
        """An event on the copy stream after every copy issued so far."""
        event = torch.cuda.Event()
        event.record(self.stream)
        return event

    def close(self) -> None:
        for fd, _ in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def release(self) -> None:
        """Close files and give the pinned staging back to the OS."""
        self.close()
        self.stream.synchronize()
        self._events = [None] * len(self._events)
        self._views.clear()
        self._buffers.clear()
        empty = getattr(torch._C, "_host_emptyCache", None)
        if empty is not None:
            empty()
