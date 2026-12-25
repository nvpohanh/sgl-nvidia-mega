# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SGLang Runtime Integration for `Nvfp4MoeSmallM_Flash` (GLM-5.3-Flash SM103 NVFP4 MoE)."""

from __future__ import annotations

import dataclasses
import logging
import os
import types
from typing import Callable, Dict, Optional, Tuple

import torch
from sglang.srt.layers.layer_boundary.output import DeferredFinalize

from . import weights as W
from .constants import (
    HIDDEN,
    MAX_ROWS,
    MOE_FLASH_FUSED_ROUTE_MAX_M,
    MOE_FLASH_FUSED_ROUTE_MAX_M_ENV,
    MOE_FLASH_MAX_M,
    NUM_EXPERTS,
    SWIGLU_LIMIT,
    TOP_K,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "srt/layers/layer_boundary/output.py": ("DeferredFinalize",),
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": (
        "align_fp4_moe_weights_for_flashinfer_trtllm",
        "quantize_hidden_states_fp4",
    ),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/layers/moe/topk.py": (
        "TopKOutputFormat",
        "BYPASSED",
        "STANDARD",
        "PACKED",
        "output_format",
        "topk_config",
        "num_expert_group",
        "correction_bias",
    ),
}

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class PreparedMoeLayer:
    """Packed SM103 MoE metadata stored outside SGLang layer modules."""

    fc2_records: torch.Tensor
    w2_input_scale_quant: torch.Tensor
    inter: int
    swiglu_limit: float


_RUNTIME: Optional[MegaMoeFlashRuntime] = None
_LAYOUT_VERIFIED: set[int] = set()
_PREPARED_EXPERTS: dict[int, PreparedMoeLayer] = {}


MOE_FLASH_MAX_M_ENV = "SGLANG_NVIDIA_MEGA_MOE_FLASH_MAX_M"


def mega_nvfp4_moe_max_m() -> int:
    """moe_flash dispatch ceiling: MOE_FLASH_MAX_M (16) unless SGLANG_NVIDIA_MEGA_MOE_FLASH_MAX_M
    raises it (clamped to [1, MAX_ROWS = 32]: the engine's pack, tile tables, ids/weights and
    out_fp32 buffers all hold 32 rows; oneshot_ar_mhc serves M <= 32). H17: TP4 MTP-5 B=3 verify
    is 18 rows, which otherwise hands back to SGLang's MoE."""
    raw = os.environ.get(MOE_FLASH_MAX_M_ENV, "").strip()
    if not raw:
        return MOE_FLASH_MAX_M
    return max(1, min(int(raw), MAX_ROWS))


def fused_route_max_m() -> int:
    """Largest M routed in-kernel (``route_in_smem``) instead of by ``MoeRouteTop8_Flash``.

    Read once per runtime (at construction) so CUDA-graph capture and replay agree. Both paths run
    the same ``top8_rows_288`` and the same routing PTX on the same FP32/BF16 inputs, so they
    select the same experts with bit-identical weights (see ``launch_moe_to_fp32``)."""
    raw = os.environ.get(MOE_FLASH_FUSED_ROUTE_MAX_M_ENV, "")
    if not raw.strip():
        return MOE_FLASH_FUSED_ROUTE_MAX_M
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{MOE_FLASH_FUSED_ROUTE_MAX_M_ENV} must be an integer, got {raw!r}"
        ) from exc
    return max(0, min(val, MAX_ROWS))


MOE_FQ_ENV = "SGLANG_NVIDIA_MEGA_MOE_FQ"
MOE_EARLY_ENV = "SGLANG_NVIDIA_MEGA_MOE_EARLY"
MOE_FQ_MAX_M = 8  # engine staging rows (engine_flash.XST_ROWS)
# opt/moe-pack (default off): warp-0 fast pack + early producer for pre-routed engines at M <= 8
# (MOE_FP=1), and light-cluster ring depth for last-round balance (MOE_BAL = 1 auto | 2 | 3).
MOE_FP_ENV = "SGLANG_NVIDIA_MEGA_MOE_FP"
MOE_BAL_ENV = "SGLANG_NVIDIA_MEGA_MOE_BAL"
MOE_DEPTH_ENV = "SGLANG_NVIDIA_MEGA_MOE_DEPTH"  # ring depth of every cluster: 0 (4) | 2 | 3
MOE_FP_MAX_M = 8  # engine_flash.FP_MAX_ROWS
# H43 (default off): FQ x loads + NVFP4 staging before griddepcontrol.wait on the pre-routed FQ+FP engine;
# the standalone route kernel then triggers its dependents only after its own wait (x complete).
MOE_XPRE_ENV = "SGLANG_NVIDIA_MEGA_MOE_XPRE"


def _env_choice(name: str, allowed: Tuple[int, ...]) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return 0
    val = int(raw)
    if val not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {raw!r}")
    return val


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


# H17 measurement only (default off; it adds ~5 small kernels per MoE layer, so never in a timed arm):
# SGLANG_NVIDIA_MEGA_MOE_UNION_STATS=1 accumulates, per verify/decode row count m, the routed-expert union
# (distinct experts), the engine tile count (sum over experts of ceil(rows/8)) and the number of experts with
# > 8 rows, on the device (CUDA-graph safe: static shapes), and a daemon thread on TP rank 0 logs them every
# SGLANG_NVIDIA_MEGA_MOE_UNION_STATS_S seconds ("MOE_UNION m=.. calls=.. union=.. tiles=.. over8=..").
MOE_UNION_STATS_ENV = "SGLANG_NVIDIA_MEGA_MOE_UNION_STATS"


class _UnionStats:
    def __init__(self, device: torch.device) -> None:
        import threading

        self.device = device
        # [m, (calls, union, tiles, over8, union^2)] for m = 0..32
        self.acc = torch.zeros((MAX_ROWS + 1, 5), dtype=torch.float64, device=device)
        self.ones = torch.ones((MAX_ROWS * TOP_K,), dtype=torch.int32, device=device)
        self.cnt = torch.zeros((NUM_EXPERTS,), dtype=torch.int32, device=device)
        self.period = float(os.environ.get(MOE_UNION_STATS_ENV + "_S", "15") or 15)
        self.rank0 = True
        try:
            import torch.distributed as dist

            self.rank0 = (not dist.is_initialized()) or dist.get_rank() == 0
        except Exception:  # noqa: BLE001
            pass
        if self.rank0:
            threading.Thread(target=self._loop, daemon=True, name="moe-union-stats").start()

    def record(self, ids: torch.Tensor, m: int) -> None:
        flat = ids[:m].reshape(-1).to(torch.int64)
        self.cnt.zero_()
        self.cnt.index_add_(0, flat, self.ones[: flat.numel()])
        c = self.cnt
        u = (c > 0).sum().to(torch.float64)
        t = ((c + 7) // 8).sum().to(torch.float64)
        o = (c > 8).sum().to(torch.float64)
        row = torch.stack([torch.ones_like(u), u, t, o, u * u])
        self.acc[m].add_(row)

    def _loop(self) -> None:
        import time

        torch.cuda.set_device(self.device)
        last = None
        while True:
            time.sleep(self.period)
            try:
                a = self.acc.cpu()
            except Exception as exc:  # noqa: BLE001
                logger.info("MOE_UNION read failed: %r", exc)
                continue
            if last is not None and torch.equal(a, last):
                continue
            last = a
            for m in range(1, MAX_ROWS + 1):
                n = float(a[m, 0])
                if n > 0:
                    mu = float(a[m, 1]) / n
                    sd = max(0.0, float(a[m, 4]) / n - mu * mu) ** 0.5
                    logger.info(
                        "MOE_UNION m=%d calls=%d union=%.2f sd=%.2f tiles=%.2f over8=%.3f",
                        m, int(n), mu, sd, float(a[m, 2]) / n, float(a[m, 3]) / n,
                    )


def get_prepared_moe_layer(experts: object) -> Optional[PreparedMoeLayer]:
    return _PREPARED_EXPERTS.get(id(experts))


def register_prepared_moe_layer(experts: object, prepared: PreparedMoeLayer) -> None:
    _PREPARED_EXPERTS[id(experts)] = prepared


def clear_prepared_moe_layers() -> None:
    _PREPARED_EXPERTS.clear()


class MegaFp32DeferredFinalize(DeferredFinalize, frozen=True):
    """Zero-copy FP32 atomic buffer handoff from ``Nvfp4MoeSmallM_Flash`` to ``oneshot_ar_mhc``.

    The fused AR + mHC kernel reads ``out_fp32[:m]``, zeroes it in-place (avoiding
    ``cudaMemset``), adds ``gated_shared_output``, converts to BF16 in registers, and
    issues the 1-shot sentinel / ``MCAST_1SHOT`` AllReduce + mHC boundary. Any other
    reader falls back to ``finish()``, which runs ``Fp32ZeroToBf16`` (also zeroing
    ``out_fp32[:m]`` in-place) followed by the TP reduction.
    """

    out_fp32: torch.Tensor
    gated_shared_output: Optional[torch.Tensor]
    m: int
    finish: Callable[[], torch.Tensor]

    def complete(self) -> torch.Tensor:
        return self.finish()


def _pick_q_acc(inter: int, m: int) -> int:
    # SM103 q_acc split across intermediate_size_per_partition and token count M:
    #   TP8 (inter=256):  q_acc=1 for M<=8, q_acc=2 for M>=9
    #   TP4 (inter=512):  q_acc=1 for M<=6, q_acc=2 for M>=7
    #   TP2 (inter=1024): q_acc=2 for all M<=16
    if inter == 256:
        return 1 if m <= 8 else 2
    if inter == 512:
        return 1 if m <= 6 else 2
    return 2


def _verify_trtllm_layout_once(device: torch.device, inter: int) -> None:
    if inter in _LAYOUT_VERIFIED:
        return
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        align_fp4_moe_weights_for_flashinfer_trtllm,
    )

    def _process_like_server(gate, up, gate_sf, up_sf, w2, w2_sf):
        e = gate.shape[0]
        f8 = torch.float8_e4m3fn

        def _param(t):
            return torch.nn.Parameter(t, requires_grad=False)

        dummy = torch.nn.Module()
        dummy.w13_weight = _param(torch.cat([up, gate], dim=1).contiguous())
        dummy.w2_weight = _param(w2.contiguous())
        dummy.w13_weight_scale = _param(
            torch.cat([up_sf, gate_sf], dim=1).view(f8).contiguous()
        )
        dummy.w2_weight_scale = _param(w2_sf.view(f8).contiguous())
        ones = torch.ones(e, dtype=torch.float32, device=gate.device)
        dummy.w2_input_scale_quant = _param(ones.clone())
        dummy.g1_alphas = _param(ones.clone())
        dummy.g1_alphas_up = _param(ones.clone())
        dummy.moe_runner_config = types.SimpleNamespace(
            is_gated=True, activation="silu"
        )
        align_fp4_moe_weights_for_flashinfer_trtllm(dummy)
        return (
            dummy.w13_weight.data,
            dummy.w13_weight_scale.data,
            dummy.w2_weight.data,
            dummy.w2_weight_scale.data,
        )

    nbytes = W.layout_self_test(_process_like_server, device, inter=inter, experts=3)
    _LAYOUT_VERIFIED.add(inter)
    logger.info(
        "Nvfp4MoeSmallM_Flash: layout_self_test PASS for inter=%d (%d bytes verified)",
        inter,
        nbytes,
    )


class MegaMoeFlashRuntime:
    """Singleton per-rank CuTe DSL kernel cache & static workspace for Nvfp4MoeSmallM_Flash."""

    def __init__(self, device: torch.device) -> None:
        import cutlass.utils

        self.device = device
        self.max_m = mega_nvfp4_moe_max_m()
        self.fused_route_max_m = min(fused_route_max_m(), self.max_m)
        # opt/moe-engine (default off; read once so capture and replay agree):
        #   MOE_FQ: NVFP4 input quantization fused into the engine for M <= 8 (FlashInfer-exact)
        #   MOE_EARLY: early cluster arrive + tensormap prefetch before griddepcontrol.wait
        self.fuse_quant = _env_flag(MOE_FQ_ENV)
        self.early = _env_flag(MOE_EARLY_ENV)
        self.fast_pack = _env_flag(MOE_FP_ENV)
        self.bal = _env_choice(MOE_BAL_ENV, (0, 1, 2, 3))
        self.depth = _env_choice(MOE_DEPTH_ENV, (0, 2, 3))
        self.xpre = _env_flag(MOE_XPRE_ENV) and self.fuse_quant and self.fast_pack
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.nclusters = int(
            cutlass.utils.HardwareInfo(dev_idx).get_max_active_clusters(4)
        )
        # Static FP32 atomic accumulation buffer (ALWAYS zeroed in-place by consumer!)
        self.out_fp32 = torch.zeros((32, HIDDEN), dtype=torch.float32, device=device)
        self.ids_buf = torch.empty((32, TOP_K), dtype=torch.int32, device=device)
        self.wts_buf = torch.empty((32, TOP_K), dtype=torch.float32, device=device)

        self.union_stats = _UnionStats(device) if _env_flag(MOE_UNION_STATS_ENV) else None
        self._engine_cache: Dict[Tuple, object] = {}
        self._route_cache: Dict[Tuple[bool, bool], object] = {}
        self._fin_cache: Dict[bool, object] = {}

    def _get_route(self, logits_bf16: bool, bias_bf16: bool, trigger_after_wait: bool = False):
        key = (bool(logits_bf16), bool(bias_bf16), bool(trigger_after_wait))
        fn = self._route_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Nvfp4MoeSmallM_Flash: route kernel {key} not precompiled before capture"
                )
            import cutlass.cute as cute
            from cutlass import Float32, Int32, Int64
            from cutlass.cute.runtime import make_fake_stream

            from .routing import MoeRouteTop8_Flash

            z = Int64(0)
            fn = cute.compile(
                MoeRouteTop8_Flash(
                    max_rows=32,
                    multi_cta=True,
                    logits_bf16=key[0],
                    bias_bf16=key[1],
                    trigger_after_wait=key[2],
                ),
                z,
                z,
                Float32(1.0),
                z,
                z,
                Int32(8),
                make_fake_stream(),
            )
            self._route_cache[key] = fn
        return fn

    def _get_fin(self, add_shared: bool):
        key = bool(add_shared)
        fn = self._fin_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Nvfp4MoeSmallM_Flash: finalizer add_shared={key} not precompiled before capture"
                )
            import cutlass.cute as cute
            from cutlass import Int32, Int64
            from cutlass.cute.runtime import make_fake_stream

            from .engine_flash import Fp32ZeroToBf16

            z = Int64(0)
            fn = cute.compile(
                Fp32ZeroToBf16(add_shared=key),
                z,
                z,
                z,
                Int32(8),
                make_fake_stream(),
            )
            self._fin_cache[key] = fn
        return fn

    def _get_engine(
        self,
        inter: int,
        q_acc: int,
        swiglu_limit: float,
        fused_route: bool,
        logits_bf16: bool,
        bias_bf16: bool,
        fuse_quant: bool = False,
        early: Optional[bool] = None,
        fast_pack: bool = False,
        xpre: bool = False,
    ):
        if early is None:
            early = self.early
        if fused_route:
            fast_pack = False
        xpre = bool(xpre) and bool(fuse_quant) and bool(fast_pack) and not fused_route
        key = (
            int(inter),
            int(q_acc),
            float(swiglu_limit),
            bool(fused_route),
            bool(logits_bf16) if fused_route else False,
            bool(bias_bf16) if fused_route else False,
            bool(fuse_quant),
            bool(early),
            bool(fast_pack),
            int(self.bal),
            int(self.depth),
            bool(xpre),
        )
        fn = self._engine_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Nvfp4MoeSmallM_Flash: engine {key} not precompiled before capture"
                )
            import cutlass.cute as cute
            from cutlass import Float32, Int32, Int64
            from cutlass.cute.runtime import make_fake_stream

            from .engine_flash import Nvfp4MoeSmallM_Flash

            z = Int64(0)
            fn = cute.compile(
                Nvfp4MoeSmallM_Flash(
                    inter=key[0],
                    q_acc=key[1],
                    swiglu_limit=key[2],
                    pre=2,
                    fused_route=key[3],
                    logits_bf16=key[4],
                    bias_bf16=key[5],
                    fuse_quant=key[6],
                    early=key[7],
                    fast_pack=key[8],
                    bal=key[9],
                    depth=key[10],
                    xpre=key[11],
                ),
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                Float32(1.0),
                Int32(8),
                z,
                z,
                z,
                Int32(self.nclusters),
                make_fake_stream(),
            )
            self._engine_cache[key] = fn
        return fn

    def precompile_for_inter(
        self,
        inter: int,
        swiglu_limit: float = SWIGLU_LIMIT,
        logits_bf16_modes: Tuple[bool, ...] = (False, True),
        bias_bf16_modes: Tuple[bool, ...] = (False, True),
    ) -> None:
        q_accs = (1, 2) if inter in (256, 512) else (2,)
        # Finalizers (with and without shared add)
        self._get_fin(False)
        self._get_fin(True)
        # Non-fused engines (for 5 <= M <= 16 and pre-routed topk)
        for qa in q_accs:
            self._get_engine(inter, qa, swiglu_limit, False, False, False)
        if self.fast_pack:
            fp_qas = sorted({_pick_q_acc(inter, m) for m in range(1, MOE_FP_MAX_M + 1)})
            for qa in fp_qas:
                self._get_engine(inter, qa, swiglu_limit, False, False, False, False, None, True)
        if self.fuse_quant:
            fq_qas = sorted({_pick_q_acc(inter, m) for m in range(1, MOE_FQ_MAX_M + 1)})
            for qa in fq_qas:
                self._get_engine(inter, qa, swiglu_limit, False, False, False, True)
                if self.fast_pack:
                    self._get_engine(inter, qa, swiglu_limit, False, False, False, True, None, True)
                    if self.xpre:
                        self._get_engine(inter, qa, swiglu_limit, False, False, False, True, None, True, True)
        # Routing + fused_route=True engines (for M <= fused_route_max_m), one per q_acc the
        # fused range can pick (TP4: q_acc 1 for M <= 6, 2 above; TP8: 1 for M <= 8).
        fused_qas = sorted(
            {_pick_q_acc(inter, m) for m in range(1, self.fused_route_max_m + 1)}
        )
        for lb in logits_bf16_modes:
            for bb in bias_bf16_modes:
                self._get_route(lb, bb)
                if self.xpre:
                    self._get_route(lb, bb, True)
                for qa in fused_qas:
                    self._get_engine(inter, qa, swiglu_limit, True, lb, bb)
                    if self.fuse_quant:
                        self._get_engine(inter, qa, swiglu_limit, True, lb, bb, True)

    def launch_moe_to_fp32(
        self,
        *,
        layer,
        hidden_states: torch.Tensor,
        router_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        routed_scaling_factor: float,
        topk_ids: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import cuda.bindings.driver as cuda
        from cutlass import Float32, Int32, Int64
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            quantize_hidden_states_fp4,
        )

        prepared = get_prepared_moe_layer(layer)
        if prepared is None:
            raise RuntimeError(
                "Nvfp4MoeSmallM_Flash layer is missing prepared SM103 metadata"
            )
        m = int(hidden_states.shape[0])
        inter = prepared.inter
        swiglu_limit = prepared.swiglu_limit
        qa = _pick_q_acc(inter, m)
        cstr = cuda.CUstream(
            torch.cuda.current_stream(hidden_states.device).cuda_stream
        )

        fq = (
            self.fuse_quant
            and m <= MOE_FQ_MAX_M
            and hidden_states.dtype == torch.bfloat16
        )
        if fq:
            # The engine quantizes in-kernel with FlashInfer fp4_quantize's exact math
            # (sf_vec 16, E4M3 scales, linear layout, global scale = input_scale_quant[0]).
            x_bf16 = hidden_states.contiguous()
            gscale = layer.w13_input_scale_quant
            if gscale.dtype != torch.float32 or not gscale.is_contiguous():
                gscale = gscale.float().contiguous()
            x_ptr = Int64(x_bf16.data_ptr())
            xs_ptr = Int64(gscale.data_ptr())
        else:
            # Quantize BF16 hidden_states -> linear-layout NVFP4 (exact FlashInfer TRT-LLM match)
            x_fp4, x_sf = quantize_hidden_states_fp4(
                hidden_states, layer.w13_input_scale_quant
            )
            x_fp4_u8 = x_fp4.view(torch.uint8).contiguous()
            x_sf_u8 = x_sf.view(torch.uint8).contiguous()
            x_ptr = Int64(x_fp4_u8.data_ptr())
            xs_ptr = Int64(x_sf_u8.data_ptr())

        out_slice = self.out_fp32[:m]
        fp = self.fast_pack and m <= MOE_FP_MAX_M

        if topk_ids is not None and topk_weights is not None:
            ids_arg = topk_ids.to(torch.int32).contiguous()
            wts_arg = topk_weights.to(torch.float32)
            if routed_scaling_factor != 1.0:
                wts_arg = wts_arg * float(routed_scaling_factor)
            wts_arg = wts_arg.contiguous()
            eng = self._get_engine(inter, qa, swiglu_limit, False, False, False, fq, None, fp)
            if self.union_stats is not None:
                self.union_stats.record(ids_arg, m)
            id_ptr = Int64(ids_arg.data_ptr())
            wt_ptr = Int64(wts_arg.data_ptr())
        else:
            assert router_logits is not None and routing_bias is not None
            logits_c = router_logits.contiguous()
            bias_c = routing_bias.contiguous()
            lb = logits_c.dtype == torch.bfloat16
            bb = bias_c.dtype == torch.bfloat16
            if m <= self.fused_route_max_m:
                # In-SMEM fused top-8 routing (zero routing launch!). Exact w.r.t. the standalone
                # path below: both call routing.top8_rows_288 on the same logits/bias loads with
                # the same routing_sigmoid / routing_key / routing_weight PTX; the standalone
                # kernel's FP32 global round-trip of ids/weights is lossless, and pack_in_smem
                # reads the same (ids, weights) pairs from SMEM instead of global memory.
                eng = self._get_engine(inter, qa, swiglu_limit, True, lb, bb, fq)
                id_ptr = Int64(logits_c.data_ptr())
                wt_ptr = Int64(bias_c.data_ptr())
            else:
                # PDL-overlapped standalone MoeRouteTop8_Flash
                xp = self.xpre and fq and fp
                r_fn = self._get_route(lb, bb, xp)
                r_fn(
                    Int64(logits_c.data_ptr()),
                    Int64(bias_c.data_ptr()),
                    Float32(routed_scaling_factor),
                    Int64(self.ids_buf.data_ptr()),
                    Int64(self.wts_buf.data_ptr()),
                    Int32(m),
                    cstr,
                )
                eng = self._get_engine(inter, qa, swiglu_limit, False, False, False, fq, None, fp, xp)
                if self.union_stats is not None:
                    self.union_stats.record(self.ids_buf, m)
                id_ptr = Int64(self.ids_buf.data_ptr())
                wt_ptr = Int64(self.wts_buf.data_ptr())

        eng(
            Int64(layer.w13_weight.data.data_ptr()),
            x_ptr,
            xs_ptr,
            id_ptr,
            wt_ptr,
            Int64(layer.g1_alphas.data.data_ptr()),
            Int64(layer.g2_alphas.data.data_ptr()),
            Int64(prepared.w2_input_scale_quant.data_ptr()),
            Float32(routed_scaling_factor),
            Int32(m),
            Int64(out_slice.data_ptr()),
            Int64(layer.w13_weight_scale.data.data_ptr()),
            Int64(prepared.fc2_records.data_ptr()),
            Int32(self.nclusters),
            cstr,
        )
        return out_slice

    def finalize_fp32_to_bf16(
        self,
        out_fp32: torch.Tensor,
        shared_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import cuda.bindings.driver as cuda
        from cutlass import Int32, Int64

        m = int(out_fp32.shape[0])
        out_bf16 = torch.empty(
            (m, HIDDEN), dtype=torch.bfloat16, device=out_fp32.device
        )
        add_shared = shared_output is not None and shared_output.numel() > 0
        sh_ptr = (
            Int64(shared_output.contiguous().data_ptr()) if add_shared else Int64(0)
        )
        cstr = cuda.CUstream(torch.cuda.current_stream(out_fp32.device).cuda_stream)
        self._get_fin(add_shared)(
            Int64(out_fp32.data_ptr()),
            sh_ptr,
            Int64(out_bf16.data_ptr()),
            Int32(m),
            cstr,
        )
        return out_bf16


def get_mega_moe_flash_runtime(
    device: Optional[torch.device] = None,
) -> Optional[MegaMoeFlashRuntime]:
    global _RUNTIME
    if _RUNTIME is None:
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (10, 0):
            return None
        dev = device or torch.device("cuda", torch.cuda.current_device())
        _RUNTIME = MegaMoeFlashRuntime(dev)
    return _RUNTIME


def prepare_nvfp4_moe_layer(layer, quant_method) -> bool:
    """Pack FC2 records & precompile Nvfp4MoeSmallM_Flash for GLM-5.3-Flash MoE layers.

    Raises ``ValueError`` / ``RuntimeError`` on contract or preparation failures
    instead of silently falling back.
    """
    if get_prepared_moe_layer(layer) is not None:
        return True
    rc = getattr(layer, "moe_runner_config", None)
    if rc is None:
        raise ValueError("Nvfp4MoeSmallM_Flash requires layer.moe_runner_config")
    if not rc.is_gated or rc.activation != "silu":
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires gated silu, got is_gated={rc.is_gated!r} "
            f"activation={rc.activation!r}"
        )
    raw_lim = getattr(rc, "gemm1_clamp_limit", None)
    if raw_lim is None:
        raw_lim = getattr(rc, "swiglu_limit", None)
    if raw_lim is None or abs(float(raw_lim) - SWIGLU_LIMIT) > 1e-6:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires swiglu_limit == {SWIGLU_LIMIT!r}, "
            f"got {raw_lim!r}"
        )
    swiglu_limit = float(raw_lim)

    if not torch.cuda.is_available():
        raise RuntimeError("Nvfp4MoeSmallM_Flash requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (10, 0):
        raise RuntimeError(
            f"Nvfp4MoeSmallM_Flash requires SM100+, got sm_{major}{minor}"
        )
    if not getattr(quant_method, "enable_flashinfer_trtllm_moe", False):
        raise ValueError("Nvfp4MoeSmallM_Flash requires enable_flashinfer_trtllm_moe")
    if getattr(quant_method.quant_config, "use_per_token_activation", False):
        raise ValueError("Nvfp4MoeSmallM_Flash does not support per-token activation")
    if int(getattr(layer, "num_experts", 0) or 0) != NUM_EXPERTS:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires {NUM_EXPERTS} experts, "
            f"got {getattr(layer, 'num_experts', None)!r}"
        )
    if int(getattr(layer, "num_local_experts", 0) or 0) != NUM_EXPERTS:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires {NUM_EXPERTS} local experts, "
            f"got {getattr(layer, 'num_local_experts', None)!r}"
        )
    if int(getattr(layer, "moe_ep_size", 1) or 1) != 1:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires moe_ep_size == 1, "
            f"got {getattr(layer, 'moe_ep_size', None)!r}"
        )
    if int(getattr(layer, "top_k", 0) or 0) != TOP_K:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires top_k == {TOP_K}, "
            f"got {getattr(layer, 'top_k', None)!r}"
        )
    if int(getattr(layer, "hidden_size", 0) or 0) != HIDDEN:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires hidden_size == {HIDDEN}, "
            f"got {getattr(layer, 'hidden_size', None)!r}"
        )
    padded_h = getattr(layer, "trtllm_padded_hidden_size", None)
    if padded_h is not None and int(padded_h) != HIDDEN:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires trtllm_padded_hidden_size == {HIDDEN}, "
            f"got {padded_h!r}"
        )
    inter = int(getattr(layer, "intermediate_size_per_partition", 0) or 0)
    if inter not in (256, 512, 1024):
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires intermediate_size_per_partition in "
            f"(256, 512, 1024), got {inter}"
        )

    w2_in_q = getattr(layer, "w2_input_scale_quant", None)
    if w2_in_q is None:
        raise ValueError("Nvfp4MoeSmallM_Flash requires layer.w2_input_scale_quant")
    if w2_in_q.numel() == 1:
        w2_in_q_vec = (
            w2_in_q.detach().to(torch.float32).expand(NUM_EXPERTS).contiguous()
        )
    elif w2_in_q.numel() == NUM_EXPERTS:
        w2_in_q_vec = w2_in_q.detach().to(torch.float32).contiguous()
    else:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires w2_input_scale_quant numel in "
            f"(1, {NUM_EXPERTS}), got {w2_in_q.numel()}"
        )
    if hasattr(layer, "g1_alphas_up") and not torch.equal(
        layer.g1_alphas.data, layer.g1_alphas_up.data
    ):
        raise ValueError("Nvfp4MoeSmallM_Flash requires g1_alphas == g1_alphas_up")

    dev = layer.w2_weight.device
    _verify_trtllm_layout_once(dev, inter)
    fc2_records = W.fc2_records(
        layer.w2_weight.data, layer.w2_weight_scale.data, inter=inter
    )
    register_prepared_moe_layer(
        layer,
        PreparedMoeLayer(
            fc2_records=fc2_records,
            w2_input_scale_quant=w2_in_q_vec,
            inter=inter,
            swiglu_limit=swiglu_limit,
        ),
    )

    rt = get_mega_moe_flash_runtime(dev)
    if rt is None:
        raise RuntimeError("Nvfp4MoeSmallM_Flash failed to initialize runtime")
    first = len(rt._engine_cache) == 0
    rt.precompile_for_inter(inter=inter, swiglu_limit=swiglu_limit)
    if first:
        logger.info(
            "Nvfp4MoeSmallM_Flash: ready (inter=%d, swiglu_limit=%.2f, max_m=%d, "
            "fused_route_max_m=%d, nclusters=%d)",
            inter,
            swiglu_limit,
            rt.max_m,
            rt.fused_route_max_m,
            rt.nclusters,
        )
    return True


def get_routing_bias(moe_module) -> Optional[torch.Tensor]:
    gate = getattr(moe_module, "gate", None)
    if gate is not None:
        b = getattr(gate, "e_score_correction_bias", None)
        if b is not None:
            return b
    topk = getattr(moe_module, "topk", None)
    if topk is not None:
        b = getattr(topk, "e_score_correction_bias", None)
        if b is not None:
            return b
        tc = getattr(topk, "topk_config", None)
        if tc is not None:
            b = getattr(tc, "correction_bias", None)
            if b is not None:
                return b
    return None


def _topk_output_format(moe_module):
    topk = getattr(moe_module, "topk", None)
    tc = getattr(topk, "topk_config", None) if topk is not None else None
    return getattr(tc, "output_format", None)


def _topk_num_expert_group(moe_module) -> Optional[int]:
    topk = getattr(moe_module, "topk", None)
    if topk is None:
        return None
    tc = getattr(topk, "topk_config", None)
    n_grp = (
        getattr(tc, "num_expert_group", None)
        if tc is not None
        else getattr(topk, "num_expert_group", None)
    )
    return int(n_grp) if n_grp is not None else None


def moe_module_routing_handback_reason(
    moe_module, *, force_bypass: bool = False
) -> Optional[str]:
    """Static routing checks that run before ``gate`` and ``topk`` (0 syncs)."""
    from sglang.srt.layers.moe.topk import TopKOutputFormat

    fmt = _topk_output_format(moe_module)
    if fmt == TopKOutputFormat.PACKED:
        return "topk_output_format=PACKED"
    if fmt == TopKOutputFormat.BYPASSED or force_bypass:
        if get_routing_bias(moe_module) is None:
            return "missing_routing_bias"
        n_grp = _topk_num_expert_group(moe_module)
        if n_grp is not None and n_grp > 1:
            return f"num_expert_group={n_grp}"
    elif fmt is not None and fmt != TopKOutputFormat.STANDARD:
        return f"unsupported_topk_format={fmt}"
    return None


def mega_nvfp4_moe_handback_reason(
    moe_module,
    hidden_states: torch.Tensor,
    *,
    force_bypass: bool = False,
) -> Optional[str]:
    """Pre-gate eligibility check returning a hand-back reason or ``None`` if eligible.

    Every static and dynamic check runs before ``self.gate`` and ``self.topk`` so a
    hand-back to SGLang never executes gate or topk twice.
    """
    experts = getattr(moe_module, "experts", None)
    if experts is None or get_prepared_moe_layer(experts) is None:
        return "layer_not_prepared"
    rt = get_mega_moe_flash_runtime()
    if rt is None:
        return "runtime_unavailable"
    m = int(hidden_states.shape[0])
    if m <= 0 or m > rt.max_m:
        return f"m_out_of_range(m={m},max_m={rt.max_m})"
    if hidden_states.dtype != torch.bfloat16:
        return f"hidden_dtype={hidden_states.dtype}"
    if hidden_states.shape[-1] != HIDDEN:
        return f"hidden_dim={hidden_states.shape[-1]}"
    if getattr(moe_module, "num_fused_shared_experts", 0) != 0:
        return "fused_shared_experts"
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():
        return "batch_invariant_mode"
    return moe_module_routing_handback_reason(moe_module, force_bypass=force_bypass)


def can_precheck_mega_nvfp4_moe(
    moe_module, hidden_states: torch.Tensor, *, force_bypass: bool = False
) -> bool:
    """Fast pre-gate eligibility check (0 syncs, CUDA-graph safe)."""
    return (
        mega_nvfp4_moe_handback_reason(
            moe_module, hidden_states, force_bypass=force_bypass
        )
        is None
    )
