# SPDX-License-Identifier: Apache-2.0
"""L2 prefetch of static weights, issued on a side stream during latency-bound phases.

At batch 1 the decode step alternates bandwidth-bound GEMV/MoE phases with latency-bound
phases (fused AR+mHC boundaries, KDA cluster core, routing, sparse MLA, indexer top-k) during
which HBM is almost idle. ``prefetch`` warms L2 with (part of) the *next* bandwidth-bound op's
weights during such a phase, so the next op streams fewer bytes from HBM.

* Kernel: ``cp.async.bulk.prefetch.L2.global`` (TMA bulk prefetch, sm_90+), or per-128-byte
  ``prefetch.global.L2::evict_last`` (``use_bulk=False``). It issues the prefetches and exits; the
  data moves into L2 asynchronously. Nothing is read into registers or written anywhere, so
  enabling it cannot change any result (bit-exact by construction): it only changes where the
  consumer's loads are served from.
* "head" ranges prefetch the first bytes of each tensor. "strided" ranges prefetch the first
  ``seg`` bytes of every ``period`` bytes, i.e. a uniform fraction of every row block, so every CTA
  of a statically-partitioned GEMV gets the same share of L2 hits (a GEMV's time is its slowest
  CTA, so a head prefetch that speeds up only the CTAs owning the first rows buys little).
* Launched WITHOUT programmatic dependent launch: on the side stream it must start only after
  the op that precedes the latency phase has finished (else it would compete with that op's
  stream and be evicted by it), and it never delays the main stream.

Self-contained: needs only torch and cuda-python (NVRTC + driver), both in the image.
"""

from __future__ import annotations

import ctypes
import functools
import os
from typing import Iterable, List, NamedTuple, Optional, Sequence

import torch

THREADS = 128
MAX_RANGES_PER_LAUNCH = 4
MAX_BULK_BYTES = 64 * 1024  # bytes per bulk prefetch instruction (conservative)
LINE = 128

SOURCE = r"""
typedef unsigned long long u64;
extern "C" __global__ void __launch_bounds__(128) l2_prefetch_ranges(
    u64 b0, u64 n0, u64 p0, u64 s0,
    u64 b1, u64 n1, u64 p1, u64 s1,
    u64 b2, u64 n2, u64 p2, u64 s2,
    u64 b3, u64 n3, u64 p3, u64 s3,
    int use_bulk)
{
    const u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 nthr = (u64)gridDim.x * blockDim.x;
    const u64 bs[4] = {b0, b1, b2, b3};
    const u64 ns[4] = {n0, n1, n2, n3};
    const u64 ps[4] = {p0, p1, p2, p3};
    const u64 ss[4] = {s0, s1, s2, s3};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const u64 n = ns[r], period = ps[r], seg = ss[r];
        if (n == 0 || period == 0 || seg == 0) continue;
        const u64 nseg = (n + period - 1) / period;
        for (u64 i = tid; i < nseg; i += nthr) {
            const u64 off = i * period;
            u64 len = n - off;
            if (len > seg) len = seg;
            const u64 addr = bs[r] + off;
            if (use_bulk) {
                const unsigned int sz = (unsigned int)(len & ~15ull);
                if (sz) {
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                                 :: "l"(addr), "r"(sz) : "memory");
                }
            } else {
                for (u64 o = 0; o < len; o += 128) {
                    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(addr + o));
                }
            }
        }
    }
}
"""


class Range(NamedTuple):
    """Prefetch [base + i*period, base + i*period + seg) for every i with i*period < nbytes."""

    base: int
    nbytes: int
    period: int
    seg: int


def _round_down(x: int, a: int) -> int:
    return (x // a) * a


def _span(t: torch.Tensor) -> tuple[int, int]:
    """(ptr, nbytes) of the memory a tensor's elements live in (contiguous or not)."""
    if t.is_contiguous():
        return t.data_ptr(), t.numel() * t.element_size()
    st = t.untyped_storage()
    return st.data_ptr(), st.nbytes()


def unique_spans(tensors: Iterable[Optional[torch.Tensor]]) -> List[tuple[int, int]]:
    out, seen = [], set()
    for t in tensors:
        if t is None or not isinstance(t, torch.Tensor) or not t.is_cuda or t.numel() == 0:
            continue
        ptr, nb = _span(t)
        if ptr in seen:
            continue
        seen.add(ptr)
        out.append((ptr, nb))
    return out


def head_ranges(spans: Sequence[tuple[int, int]], budget: int) -> List[Range]:
    """The first ``budget`` bytes of the spans, in order."""
    out = []
    left = budget
    for ptr, nb in spans:
        if left < LINE:
            break
        base = _round_down(ptr, 16)
        take = _round_down(min(nb + (ptr - base), left), LINE)
        if take <= 0:
            continue
        out.append(Range(base, take, MAX_BULK_BYTES, MAX_BULK_BYTES))
        left -= take
    return out


def strided_ranges(spans: Sequence[tuple[int, int]], budget: int, period: int = 4096) -> List[Range]:
    """A uniform fraction min(1, budget/total) of every ``period`` bytes of every span."""
    total = sum(nb for _, nb in spans)
    if total <= 0 or budget < LINE:
        return []
    if budget >= total:
        return head_ranges(spans, total + LINE * len(spans))
    seg = _round_down(int(period * budget / total), LINE)
    if seg <= 0:
        return []
    out = []
    for ptr, nb in spans:
        base = _round_down(ptr, 16)
        out.append(Range(base, nb + (ptr - base), period, seg))
    return out


def ranges_bytes(ranges: Sequence[Range]) -> int:
    tot = 0
    for r in ranges:
        full, rem = divmod(r.nbytes, r.period)
        tot += full * min(r.seg, r.period) + min(rem, r.seg)
    return tot


@functools.lru_cache(maxsize=None)
def _kernel(device_index: int):
    from sgl_nvidia_mega.common import jit

    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)  # make the primary context current
        major, minor = torch.cuda.get_device_capability(device)
        cubin = jit.compile_source(SOURCE, "l2_prefetch_ranges", f"sm_{major}{minor}a", ("-std=c++17",))
        return jit.load(cubin, "l2_prefetch_ranges", (THREADS, 1, 1), 0)


def precompile(device_index: Optional[int] = None) -> None:
    _kernel(torch.cuda.current_device() if device_index is None else device_index)


def _launch_group(kernel, group: Sequence[Range], stream: int, use_bulk: bool, max_ctas: int) -> None:
    from sgl_nvidia_mega.common import jit

    cu = jit.driver()
    nseg = 0
    flat = []
    for r in list(group) + [Range(0, 0, 0, 0)] * (MAX_RANGES_PER_LAUNCH - len(group)):
        if r.nbytes:
            nseg += -(-r.nbytes // r.period) * (1 if use_bulk else max(1, r.seg // LINE))
        flat += [ctypes.c_uint64(r.base), ctypes.c_uint64(r.nbytes), ctypes.c_uint64(r.period),
                 ctypes.c_uint64(r.seg)]
    flat.append(ctypes.c_int(1 if use_bulk else 0))
    grid = max(1, min(max_ctas, -(-nseg // (THREADS * 4))))
    addresses = [ctypes.addressof(a) for a in flat]
    params = (ctypes.c_void_p * len(addresses))(*addresses)
    jit.check(
        cu.cuLaunchKernel(kernel.function, grid, 1, 1, THREADS, 1, 1, 0, cu.CUstream(stream),
                          ctypes.addressof(params), 0),
        "cuLaunchKernel(l2_prefetch_ranges)",
    )


def prefetch(ranges: Sequence[Range], stream: Optional[torch.cuda.Stream] = None,
             use_bulk: bool = True, max_ctas: int = 16) -> None:
    """Launch the prefetch of ``ranges`` on ``stream`` (default: current). Graph-capturable."""
    ranges = [r for r in ranges if r.nbytes > 0 and r.seg > 0]
    if not ranges:
        return
    stream = stream if stream is not None else torch.cuda.current_stream()
    kernel = _kernel(stream.device.index if stream.device.index is not None else torch.cuda.current_device())
    for i in range(0, len(ranges), MAX_RANGES_PER_LAUNCH):
        _launch_group(kernel, ranges[i:i + MAX_RANGES_PER_LAUNCH], stream.cuda_stream, use_bulk, max_ctas)


class SideStreamPrefetcher:
    """Forks a side stream off the current stream, prefetches there, joins lazily.

    ``issue`` makes the side stream wait for everything already queued on the current stream
    (so the prefetch starts when the preceding op is done) and launches the prefetch there; the
    current stream does NOT wait for it. ``join`` makes the current stream wait for the side
    stream (call it before a CUDA-graph capture ends, e.g. at the end of every decoder layer;
    by then the prefetch kernels have long retired, so the join costs no time)."""

    def __init__(self, device: torch.device, use_bulk: bool = True, max_ctas: int = 16):
        self.stream = torch.cuda.Stream(device=device)
        self.use_bulk = use_bulk
        self.max_ctas = max_ctas
        self.pending = False
        self.issued = 0

    def issue(self, ranges: Sequence[Range]) -> None:
        if not ranges:
            return
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        prefetch(ranges, self.stream, self.use_bulk, self.max_ctas)
        self.pending = True
        self.issued += 1

    def join(self) -> None:
        if self.pending:
            torch.cuda.current_stream().wait_stream(self.stream)
            self.pending = False


def env_mb(name: str, default: float) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(float(raw) * (1 << 20)) if raw else int(default * (1 << 20))
    except ValueError:
        return int(default * (1 << 20))
