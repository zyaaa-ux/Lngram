"""Lngram. Exact latent n-gram retrieval for Transformer layer inputs.

An injector returns the residual update Y. Add it once before attention, or
use patch_model_with_lngram to perform that addition inside a decoder.
"""

from __future__ import annotations

import math
import types
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _orders(values: Iterable[int]) -> tuple[int, ...]:
    result = tuple(sorted(set(values)))
    if not result or any(type(n) is not int or n <= 0 for n in result):
        raise ValueError("ngrams must contain positive integers.")
    return result


def _positive(**dimensions):
    for name, value in dimensions.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")


def _routes(hidden_size: int, bits: int, orders: tuple[int, ...]) -> int:
    _positive(hidden_size=hidden_size, bits_per_route=bits)
    if hidden_size % bits:
        raise ValueError("hidden_size must be divisible by bits_per_route.")
    routes = hidden_size // bits
    if bits * max(orders) + (routes - 1).bit_length() >= 63:
        raise ValueError("Table size exceeds the range of signed 64-bit indices.")
    return routes


@dataclass
class LngramConfig:
    """Main language experiment. Layer indices are zero-based."""

    enabled: bool = True
    layers: tuple[int, ...] = (1, 11)
    bits_per_route: int = 4
    ngrams: tuple[int, ...] = (2, 3)
    mem_dim: int = 144
    dropout: float = 0.0

    q_proj_init_std_scale: float = 1.0
    table_init_mode: str = "zeros"
    table_init_std_scale: float = 1.0
    out_proj_init_std_scale: float = 1.0

    surrogate_enable: bool = True
    surrogate_temp: float = 1.0
    surrogate_scale: float = 1.0
    surrogate_route_chunk_size: int = 32
    surrogate_accum_fp32: bool = True
    conv_kernel_size: int = 4
    conv_dilation: int | None = None

    def normalized_layers(self) -> tuple[int, ...]:
        layers = tuple(sorted(set(self.layers)))
        if any(type(i) is not int or i < 0 for i in layers):
            raise ValueError("layers must contain nonnegative decoder indices.")
        return layers

    def normalized_ngrams(self) -> tuple[int, ...]:
        return _orders(self.ngrams)


@dataclass
class LngramOptimizerConfig:
    table_lr_multiplier: float = 5.0
    table_weight_decay: float = 0.0


@dataclass
class LngramCache:
    """Per-layer inference state for one unpadded batch in a fixed batch order."""

    codes: torch.Tensor | None = None
    values: torch.Tensor | None = None

    def reset(self) -> None:
        self.codes = self.values = None

    def _check(self, module: nn.Module, hidden_states: torch.Tensor):
        if module.training or torch.is_grad_enabled():
            raise RuntimeError("Use eval() and torch.no_grad() with a LngramCache.")
        if self.codes is not None and self.codes.size(0) != hidden_states.size(0):
            raise ValueError("Batch size changed. Reset the cache before a new sequence.")


def _tail(x, count):
    # Clone to release the storage of a potentially long prefill.
    return x[..., -count:, :].clone() if count else None


def coerce_lngram_config(config: Any) -> LngramConfig:
    if isinstance(config, LngramConfig):
        return config
    if isinstance(config, dict):
        return LngramConfig(**config)

    values = {}
    for field_name in LngramConfig.__dataclass_fields__:
        if hasattr(config, field_name):
            values[field_name] = getattr(config, field_name)
    return LngramConfig(**values)


def _resolve_added_module_init_std(config: Any) -> float:
    std = float(getattr(config, "initializer_range", 0.02))
    return std if std > 0.0 else 0.02


@torch.no_grad()
def _init_added_linear_weight_(weight, std):
    if not math.isfinite(std) or std < 0:
        raise ValueError("Initialization std must be finite and nonnegative.")
    nn.init.normal_(weight, std=std)


def _init_added_embedding_weight_(weight, mode, std):
    if mode == "zeros":
        nn.init.zeros_(weight)
    elif mode == "normal":
        _init_added_linear_weight_(weight, std)
    else:
        raise ValueError("table_init_mode must be 'zeros' or 'normal'.")


def pack_symbols(logits: torch.Tensor, bits_per_route: int) -> torch.Tensor:
    """[..., T, d] -> [..., T, R]. Bit 0 is the least significant bit."""
    _positive(bits_per_route=bits_per_route)
    if logits.shape[-1] % bits_per_route or bits_per_route >= 63:
        raise ValueError("Invalid bit width for this projection.")
    bits = logits.unflatten(-1, (-1, bits_per_route)) > 0
    shifts = torch.arange(bits_per_route, device=logits.device)
    return (bits.long() << shifts).sum(-1)


def ngram_indices(codes: torch.Tensor, n: int, bits_per_route: int) -> torch.Tensor:
    """Only complete windows. The oldest symbol has stride 1."""
    _positive(n=n, bits_per_route=bits_per_route)
    if codes.size(-2) < n:
        return codes[..., :0, :].long()
    windows = codes.long().unfold(-2, n, 1)
    shifts = bits_per_route * torch.arange(n, device=codes.device)
    routes = torch.arange(codes.size(-1), device=codes.device)
    return (routes << (n * bits_per_route)) + (windows << shifts).sum(-1)


class _OneBit(torch.autograd.Function):
    """Identity on retrieved vectors, with a surrogate only for the logits."""

    @staticmethod
    def forward(ctx, retrieved, logits, indices, weight, n, bank):
        ctx.save_for_backward(logits, indices, weight)
        ctx.n = n
        ctx.bits = bank.bits_per_route
        ctx.temp = bank.surrogate_temp
        ctx.scale = bank.surrogate_scale
        ctx.chunk = bank.surrogate_route_chunk_size
        ctx.fp32 = bank.surrogate_accum_fp32
        return retrieved

    @staticmethod
    def backward(ctx, grad):
        logits, indices, weight = ctx.saved_tensors
        m, length, routes = ctx.bits, indices.size(-2), indices.size(-1)
        dtype = torch.float32 if ctx.fp32 else grad.dtype
        z = logits.unflatten(-1, (routes, m))
        dz = torch.zeros_like(z, dtype=dtype)
        # The global row index packs the n symbols into its low n*M bits.
        # Flipping one bit keeps the route and other symbols fixed.
        for start in range(0, routes, ctx.chunk):
            sl = slice(start, start + ctx.chunk)
            idx = indices[..., sl]
            upstream = grad[..., sl, :].to(dtype)
            observed = F.embedding(idx, weight).to(dtype)
            scores = dz[..., sl, :]
            for u in range(ctx.n):
                for j in range(m):
                    bit = 1 << (u * m + j)
                    other = F.embedding(idx ^ bit, weight).to(dtype)
                    diff = ((other - observed) * upstream).sum(-1)
                    # Convert E_flipped - E_observed to E_1 - E_0.
                    signed = torch.where((idx & bit) == 0, diff, -diff)
                    scores[..., u : u + length, :, j].add_(signed)
            p = torch.sigmoid(ctx.temp * z[..., sl, :].to(dtype))
            scores.mul_(ctx.scale * ctx.temp * p * (1 - p))
        # The original embedding lookup receives the exact upstream gradient.
        return grad, dz.reshape_as(logits).to(logits.dtype), None, None, None, None


class RouteExactNgramTableBank(nn.Module):
    """One exact embedding per order, partitioned into disjoint route ranges."""

    def __init__(
        self,
        hidden_size: int,
        bits_per_route: int,
        mem_dim: int,
        ngrams: Iterable[int] = (2, 3),
        dropout: float = 0.0,
        initializer_range: float = 0.02,
        table_init_mode: str = "zeros",
        table_init_std_scale: float = 1.0,
        surrogate_enable: bool = True,
        surrogate_temp: float = 1.0,
        surrogate_scale: float = 1.0,
        surrogate_accum_fp32: bool = True,
        surrogate_route_chunk_size: int = 32,
    ):
        super().__init__()
        self.ngrams = _orders(ngrams)
        self.num_routes = _routes(hidden_size, bits_per_route, self.ngrams)
        _positive(mem_dim=mem_dim, surrogate_route_chunk_size=surrogate_route_chunk_size)
        if not math.isfinite(surrogate_temp) or surrogate_temp <= 0:
            raise ValueError("surrogate_temp must be finite and positive.")
        if not math.isfinite(surrogate_scale):
            raise ValueError("surrogate_scale must be finite.")

        self.bits_per_route = bits_per_route
        self.alphabet_size = 1 << bits_per_route
        self.mem_dim = mem_dim
        self.suffix_flat_dim = self.num_routes * mem_dim
        self.flat_dim = len(self.ngrams) * self.suffix_flat_dim
        self.surrogate_enable = surrogate_enable
        self.surrogate_temp = surrogate_temp
        self.surrogate_scale = surrogate_scale
        self.surrogate_accum_fp32 = surrogate_accum_fp32
        self.surrogate_route_chunk_size = surrogate_route_chunk_size
        self.lookup_dropout = nn.Dropout(dropout)

        self.tables = nn.ModuleDict()
        for n in self.ngrams:
            rows = self.num_routes * self.alphabet_size**n
            weight = torch.empty(rows, mem_dim)
            _init_added_embedding_weight_(
                weight, table_init_mode, initializer_range * table_init_std_scale
            )
            self.tables[f"ngram_{n}"] = nn.Embedding.from_pretrained(weight, freeze=False)

    def lookup(self, route_codes_btr, output_dtype=None, *, q_logits=None, output_length=None):
        """Return [B, T, |N| * R * d_m]. Prefixes without n symbols have e=0."""
        codes = route_codes_btr
        if codes.ndim != 3 or codes.size(-1) != self.num_routes:
            raise ValueError(f"Expected route codes with shape [B, T, {self.num_routes}].")
        length = codes.size(1) if output_length is None else output_length
        if not 0 <= length <= codes.size(1):
            raise ValueError("output_length must fit the available history.")
        if q_logits is not None and (
            length != codes.size(1)
            or q_logits.shape != (*codes.shape[:2], self.num_routes * self.bits_per_route)
        ):
            raise ValueError("Training logits must span the entire sequence.")

        memories = []
        for n in self.ngrams:
            table = self.tables[f"ngram_{n}"]
            indices = ngram_indices(codes, n, self.bits_per_route)
            # During cached inference, keep only windows ending in the new chunk.
            indices = indices[:, max(0, indices.size(1) - length) :]
            retrieved = table(indices)
            if (
                self.surrogate_enable
                and q_logits is not None
                and q_logits.requires_grad
                and torch.is_grad_enabled()
                and indices.size(1)
            ):
                retrieved = _OneBit.apply(
                    retrieved, q_logits, indices, table.weight.detach(), n, self
                )
            prefix = length - indices.size(1)
            memories.append(F.pad(retrieved.flatten(2), (0, 0, prefix, 0)))

        flat = torch.cat(memories, dim=-1)
        if output_dtype is not None:
            flat = flat.to(output_dtype)
        return self.lookup_dropout(flat)


def _rms_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.weight * _rms_normalize(hidden_states, self.variance_epsilon)


class DepthwiseCausalConv(nn.Module):
    """Transform the fused values [B, T, d] with causal, channel-wise filters."""

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        dilation: int,
        eps: float,
        bias: bool = False,
        zero_init: bool = True,
    ):
        super().__init__()
        _positive(kernel_size=kernel_size, dilation=dilation)
        self.history_length = (kernel_size - 1) * dilation
        self.norm = RMSNorm(hidden_size, eps=eps)
        self.conv = nn.Conv1d(
            hidden_size, hidden_size, kernel_size, groups=hidden_size, dilation=dilation, bias=bias
        )
        if zero_init:
            nn.init.zeros_(self.conv.weight)
            if self.conv.bias is not None:
                nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 0:
            return x
        padded = F.pad(self.norm(x).transpose(1, 2), (self.history_length, 0))
        return F.silu(self.conv(padded)).transpose(1, 2)


class RouteExactNgramReadout(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        bits_per_route: int,
        mem_dim: int,
        ngrams: Iterable[int] = (2, 3),
        initializer_range: float = 0.02,
        out_proj_init_std_scale: float = 1.0,
        rmsnorm_eps: float = 1e-6,
        conv_kernel_size: int = 4,
        conv_dilation: int | None = None,
        conv_bias: bool = False,
        conv_zero_init: bool = True,
    ):
        super().__init__()
        self.ngrams = _orders(ngrams)
        self.hidden_size = hidden_size
        self.num_routes = _routes(hidden_size, bits_per_route, self.ngrams)
        self.suffix_flat_dim = self.num_routes * mem_dim
        self.flat_dim = len(self.ngrams) * self.suffix_flat_dim

        # Both the weights and biases are shared across all n-gram orders.
        self.key_proj = nn.Linear(self.suffix_flat_dim, hidden_size)
        self.value_proj = nn.Linear(self.suffix_flat_dim, hidden_size)
        for proj in (self.key_proj, self.value_proj):
            _init_added_linear_weight_(proj.weight, initializer_range * out_proj_init_std_scale)
            nn.init.zeros_(proj.bias)
        self.query_norm = RMSNorm(self.hidden_size, eps=float(rmsnorm_eps))
        self.key_norm = RMSNorm(self.hidden_size, eps=float(rmsnorm_eps))

        dilation = int(conv_dilation) if conv_dilation is not None else int(max(self.ngrams))
        self.short_conv = DepthwiseCausalConv(
            hidden_size=self.hidden_size,
            kernel_size=int(conv_kernel_size),
            dilation=dilation,
            eps=float(rmsnorm_eps),
            bias=bool(conv_bias),
            zero_init=bool(conv_zero_init),
        )
        self.inv_sqrt_hidden = 1.0 / math.sqrt(self.hidden_size)

    def proj_dtype(self) -> torch.dtype:
        return self.value_proj.weight.dtype

    def prepare_query(self, hidden_states):
        return self.query_norm(hidden_states).unsqueeze(2)

    def compute_mixed(self, flat_memory, query):
        # [B, T, |N|, R*d_m] -> [B, T, |N|, d]
        memory = flat_memory.unflatten(-1, (len(self.ngrams), self.suffix_flat_dim))
        key = self.key_norm(self.key_proj(memory))
        value = self.value_proj(memory)
        score = (query.float() * key.float()).sum(-1, keepdim=True) * self.inv_sqrt_hidden
        alpha = torch.sigmoid(score).to(value.dtype)
        return (alpha * value).sum(dim=2)

    def finalize_output(self, mixed, cache=None):
        length = mixed.size(1)
        if length == 0:
            return mixed
        if cache is not None:
            if cache.values is not None:
                mixed = torch.cat((cache.values, mixed), dim=1)
            cache.values = _tail(mixed, self.short_conv.history_length)
        conv = self.short_conv(mixed)
        return (mixed + conv)[:, -length:]

    def inject(self, hidden_states, flat_memory, query=None, *, cache=None):
        if query is None:
            query = self.prepare_query(hidden_states)
        mixed = self.compute_mixed(flat_memory, query)
        return self.finalize_output(mixed, cache).to(hidden_states.dtype)


class RouteExactNgramMemory(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        bits_per_route: int,
        mem_dim: int,
        ngrams: Iterable[int] = (2, 3),
        dropout: float = 0.0,
        initializer_range: float = 0.02,
        table_init_mode: str = "zeros",
        table_init_std_scale: float = 1.0,
        out_proj_init_std_scale: float = 1.0,
        rmsnorm_eps: float = 1e-6,
        conv_kernel_size: int = 4,
        conv_dilation: int | None = None,
        conv_bias: bool = False,
        conv_zero_init: bool = True,
        surrogate_enable: bool = True,
        surrogate_temp: float = 1.0,
        surrogate_scale: float = 1.0,
        surrogate_accum_fp32: bool = True,
        surrogate_route_chunk_size: int = 32,
    ):
        super().__init__()
        shared_ngrams = _orders(ngrams)
        self.table_bank = RouteExactNgramTableBank(
            hidden_size=hidden_size,
            bits_per_route=bits_per_route,
            mem_dim=mem_dim,
            ngrams=shared_ngrams,
            dropout=dropout,
            initializer_range=initializer_range,
            table_init_mode=table_init_mode,
            table_init_std_scale=table_init_std_scale,
            surrogate_enable=surrogate_enable,
            surrogate_temp=surrogate_temp,
            surrogate_scale=surrogate_scale,
            surrogate_accum_fp32=surrogate_accum_fp32,
            surrogate_route_chunk_size=surrogate_route_chunk_size,
        )
        self.readout = RouteExactNgramReadout(
            hidden_size=hidden_size,
            bits_per_route=bits_per_route,
            mem_dim=mem_dim,
            ngrams=shared_ngrams,
            initializer_range=initializer_range,
            out_proj_init_std_scale=out_proj_init_std_scale,
            rmsnorm_eps=rmsnorm_eps,
            conv_kernel_size=conv_kernel_size,
            conv_dilation=conv_dilation,
            conv_bias=conv_bias,
            conv_zero_init=conv_zero_init,
        )

    def lookup(self, route_codes_btr: torch.Tensor) -> torch.Tensor:
        return self.table_bank.lookup(route_codes_btr, output_dtype=self.readout.proj_dtype())

    def inject(
        self,
        hidden_states: torch.Tensor,
        flat_memory: torch.Tensor,
        query: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.readout.inject(hidden_states, flat_memory, query=query)

    def inject_from_route_codes(
        self, hidden_states, route_codes_btr, q_logits=None, query=None, *, cache=None
    ):
        codes = route_codes_btr
        if cache is not None:
            cache._check(self, hidden_states)
            if cache.codes is not None:
                codes = torch.cat((cache.codes, codes), dim=1)
            cache.codes = _tail(codes, max(self.table_bank.ngrams) - 1)
            q_logits = None
        memory = self.table_bank.lookup(
            codes, self.readout.proj_dtype(), q_logits=q_logits, output_length=hidden_states.size(1)
        )
        return self.readout.inject(hidden_states, memory, query, cache=cache)

    forward = inject_from_route_codes


class LngramInjector(nn.Module):
    """Single-table Lngram with a shared readout for all selected orders."""

    def __init__(
        self,
        hidden_size: int,
        bits_per_route: int = 4,
        mem_dim: int = 144,
        ngrams: Iterable[int] = (2, 3),
        dropout: float = 0.0,
        initializer_range: float = 0.02,
        table_init_mode: str = "zeros",
        table_init_std_scale: float = 1.0,
        out_proj_init_std_scale: float = 1.0,
        q_proj_init_std_scale: float = 1.0,
        rmsnorm_eps: float = 1e-6,
        conv_kernel_size: int = 4,
        conv_dilation: int | None = None,
        surrogate_enable: bool = True,
        surrogate_temp: float = 1.0,
        surrogate_scale: float = 1.0,
        surrogate_accum_fp32: bool = True,
        surrogate_route_chunk_size: int = 32,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bits_per_route = int(bits_per_route)
        self.surrogate_enable = bool(surrogate_enable)

        self.latent_q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        _init_added_linear_weight_(
            self.latent_q_proj.weight,
            std=float(initializer_range) * float(q_proj_init_std_scale),
        )

        self.memory = RouteExactNgramMemory(
            hidden_size=hidden_size,
            bits_per_route=bits_per_route,
            mem_dim=mem_dim,
            ngrams=_orders(ngrams),
            dropout=dropout,
            initializer_range=initializer_range,
            table_init_mode=table_init_mode,
            table_init_std_scale=table_init_std_scale,
            out_proj_init_std_scale=out_proj_init_std_scale,
            rmsnorm_eps=rmsnorm_eps,
            conv_kernel_size=conv_kernel_size,
            conv_dilation=conv_dilation,
            surrogate_enable=surrogate_enable,
            surrogate_temp=surrogate_temp,
            surrogate_scale=surrogate_scale,
            surrogate_accum_fp32=surrogate_accum_fp32,
            surrogate_route_chunk_size=surrogate_route_chunk_size,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        routed_hidden_states: torch.Tensor | None = None,
        *,
        cache: LngramCache | None = None,
    ) -> torch.Tensor:
        """Return Y. An optional routed_hidden_states must already be normalized."""
        if hidden_states.ndim != 3 or hidden_states.size(-1) != self.hidden_size:
            raise ValueError(f"Expected hidden states with shape [B, T, {self.hidden_size}].")
        if hidden_states.size(1) == 0:
            return torch.zeros_like(hidden_states)
        query = self.memory.readout.prepare_query(hidden_states)
        if routed_hidden_states is None:
            # Standalone routing has no decoder input norm to reuse. Keep
            # the learned query gain exclusive to the readout path.
            routed_hidden_states = _rms_normalize(
                hidden_states, self.memory.readout.query_norm.variance_epsilon
            )
        elif routed_hidden_states.shape != hidden_states.shape:
            raise ValueError("Routing input must have the same shape as hidden_states.")
        logits = self.latent_q_proj(routed_hidden_states)
        codes = pack_symbols(logits, self.bits_per_route)
        return self.memory(
            hidden_states, codes, logits if self.surrogate_enable else None, query, cache=cache
        )


def build_lngram_injector(
    hidden_size: int,
    config: LngramConfig | dict[str, Any],
    initializer_range: float = 0.02,
    rmsnorm_eps: float = 1e-6,
) -> nn.Module:
    cfg = coerce_lngram_config(config)
    ngrams = cfg.normalized_ngrams()
    conv_dilation = (
        cfg.conv_dilation if cfg.conv_dilation is not None else max(int(n) for n in ngrams)
    )
    _positive(
        mem_dim=cfg.mem_dim,
        conv_kernel_size=cfg.conv_kernel_size,
        conv_dilation=conv_dilation,
        surrogate_route_chunk_size=cfg.surrogate_route_chunk_size,
    )
    _routes(hidden_size, cfg.bits_per_route, ngrams)
    return LngramInjector(
        hidden_size=int(hidden_size),
        bits_per_route=int(cfg.bits_per_route),
        mem_dim=int(cfg.mem_dim),
        ngrams=ngrams,
        dropout=float(cfg.dropout),
        initializer_range=float(initializer_range),
        table_init_mode=str(cfg.table_init_mode),
        table_init_std_scale=float(cfg.table_init_std_scale),
        out_proj_init_std_scale=float(cfg.out_proj_init_std_scale),
        q_proj_init_std_scale=float(cfg.q_proj_init_std_scale),
        rmsnorm_eps=float(rmsnorm_eps),
        conv_kernel_size=int(cfg.conv_kernel_size),
        conv_dilation=conv_dilation,
        surrogate_enable=bool(cfg.surrogate_enable),
        surrogate_temp=float(cfg.surrogate_temp),
        surrogate_scale=float(cfg.surrogate_scale),
        surrogate_accum_fp32=bool(cfg.surrogate_accum_fp32),
        surrogate_route_chunk_size=int(cfg.surrogate_route_chunk_size),
    )


def estimate_lngram_params_per_layer(
    hidden_size: int,
    bits_per_route: int = 4,
    mem_dim: int = 144,
    ngrams: tuple[int, ...] = (2, 3),
    conv_kernel_size: int = 4,
    conv_bias: bool = False,
    return_breakdown: bool = False,
):
    """Count one new branch without allocating any of its tensors."""
    _positive(mem_dim=mem_dim, conv_kernel_size=conv_kernel_size)
    orders = _orders(ngrams)
    d = hidden_size
    r = _routes(d, bits_per_route, orders)
    k = 1 << bits_per_route
    tables = {f"ngram_{n}": r * k**n * mem_dim for n in orders}
    counts = {
        "q_proj_total": d * d,
        "tables_total": sum(tables.values()),
        "key_proj_total": (r * mem_dim + 1) * d,
        "value_proj_total": (r * mem_dim + 1) * d,
        "query_norm_params": d,
        "key_norm_params": d,
        "conv_norm_params": d,
        "short_conv_params": d * (conv_kernel_size + int(conv_bias)),
    }
    total = sum(counts.values())
    if return_breakdown:
        return total, {
            **counts,
            **tables,
            "num_routes": r,
            "alphabet_size": k,
            "suffix_flat_dim": r * mem_dim,
            "num_ngrams": len(orders),
        }
    return total


def summarize_lngram_budget(model: nn.Module, config) -> dict[str, Any]:
    cfg = coerce_lngram_config(config)
    layers = cfg.normalized_layers() if cfg.enabled else ()
    per_layer = estimate_lngram_params_per_layer(
        model.config.hidden_size,
        cfg.bits_per_route,
        cfg.mem_dim,
        cfg.normalized_ngrams(),
        conv_kernel_size=cfg.conv_kernel_size,
    )
    return {
        "layers": layers,
        "mem_dim": cfg.mem_dim,
        "added_params_per_layer": per_layer,
        "added_params_total": per_layer * len(layers),
        "model_params_total": sum(p.numel() for p in model.parameters()),
    }


def _decoder_cache(past, layer_idx):
    """Keep inference history on the current request's append-only KV cache."""
    if past is None:
        return None
    if not hasattr(past, "get_seq_length"):
        raise TypeError("Use a dynamic KV cache or disable caching on the decoder.")
    previous = past.get_seq_length(layer_idx)
    if not hasattr(past, "_lngram_states"):
        past._lngram_states = {}
    states = past._lngram_states
    if previous == 0:
        states[layer_idx] = LngramCache()
    if layer_idx not in states:
        raise ValueError("Missing Lngram history. Start from an empty decoder cache.")
    return states[layer_idx]


def _wrap_decoder_layer_forward(layer: nn.Module, idx: int) -> None:
    layer._original_forward_without_lngram = layer.forward

    def _forward_with_lngram(self, hidden_states, *args, **kwargs):
        if self.lngram_enabled:
            past = kwargs.get("past_key_value", kwargs.get("past_key_values"))
            cache = None
            if not self.training and not torch.is_grad_enabled():
                cache = _decoder_cache(past, idx)
            elif past is not None and past.get_seq_length(idx):
                raise RuntimeError("Use eval() and torch.no_grad() for cached decoding.")
            # Reuse the decoder input RMSNorm for U. The original decoder then
            # normalizes H + Y for attention, as it would any other layer input.
            normalized = self.input_layernorm(hidden_states)
            delta = self.lngram(hidden_states, routed_hidden_states=normalized, cache=cache)
            hidden_states = hidden_states + delta
        return self._original_forward_without_lngram(hidden_states, *args, **kwargs)

    layer.forward = types.MethodType(_forward_with_lngram, layer)


def patch_model_with_lngram(model: nn.Module, config, layers=None, verbose=False) -> nn.Module:
    """Attach the branch to selected pre-norm decoder blocks before training."""
    cfg = coerce_lngram_config(config)
    if not cfg.enabled:
        return model
    layers = list(model.model.layers if layers is None else layers)
    indices = cfg.normalized_layers()
    if not indices or indices[-1] >= len(layers):
        raise ValueError(f"Invalid layer indices {indices} for {len(layers)} decoder blocks.")
    if any(getattr(layer, "lngram", None) is not None for layer in layers):
        raise ValueError("This decoder already has Lngram weights.")
    if any(not hasattr(layers[i], "input_layernorm") for i in indices):
        raise AttributeError("Each selected layer must have an input_layernorm.")

    for i in indices:
        layer = layers[i]
        ref = next(layer.parameters(), None)
        if ref is None:
            ref = next(model.parameters())
        injector = build_lngram_injector(
            model.config.hidden_size,
            cfg,
            _resolve_added_module_init_std(model.config),
            getattr(model.config, "rms_norm_eps", 1e-6),
        )
        layer.lngram = injector.to(device=ref.device, dtype=ref.dtype).train(layer.training)
        layer.lngram_enabled = True
        _wrap_decoder_layer_forward(layer, i)
    model.lngram_config = cfg
    if verbose:
        print(summarize_lngram_budget(model, cfg))
    return model


def optimizer_groups(model, lr=3e-4, weight_decay=0.01, config=None):
    """Partition trainable parameters by identity, including a standalone injector."""
    cfg = config or LngramOptimizerConfig()
    tables = {
        id(p)
        for m in model.modules()
        if isinstance(m, RouteExactNgramTableBank)
        for p in m.tables.parameters()
    }
    routers = {id(m.latent_q_proj.weight) for m in model.modules() if isinstance(m, LngramInjector)}
    table, decay, no_decay = [], [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in tables:
            table.append(p)
        elif p.ndim < 2 or id(p) in routers:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"group_name": name, "params": params, "lr": rate, "weight_decay": wd}
        for name, params, rate, wd in (
            ("lngram_tables", table, lr * cfg.table_lr_multiplier, cfg.table_weight_decay),
            ("base_decay", decay, lr, weight_decay),
            ("base_no_decay", no_decay, lr, 0.0),
        )
        if params
    ]


def build_optimizers(model, lr=3e-4, weight_decay=0.01, config=None):
    """Create AdamW for dense weights and Adam for tables. Skip frozen groups."""
    groups = optimizer_groups(model, lr, weight_decay, config)
    dense = [g for g in groups if g["group_name"] != "lngram_tables"]
    tables = [g for g in groups if g["group_name"] == "lngram_tables"]
    opts = {}
    if dense:
        opts["dense"] = torch.optim.AdamW(dense, lr=lr, weight_decay=weight_decay)
    if tables:
        opts["tables"] = torch.optim.Adam(tables, lr=tables[0]["lr"])
    return opts


def __getattr__(name):
    # Keep the standalone module independent of the optional training stack.
    if name != "LngramTrainer":
        raise AttributeError(name)
    from transformers import Trainer

    class LngramTrainer(Trainer):
        """Trainer adapter using AdamW with zero decay on the table group."""

        def __init__(self, *args, lngram_optimizer_config=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.lngram_optimizer_config = lngram_optimizer_config or LngramOptimizerConfig()

        def _build_optimizer_grouped_parameters(self):
            return optimizer_groups(
                self.model,
                self.args.learning_rate,
                self.args.weight_decay,
                self.lngram_optimizer_config,
            )

        def create_optimizer(self):
            if self.optimizer is None:
                self.optimizer = torch.optim.AdamW(
                    self._build_optimizer_grouped_parameters(),
                    lr=self.args.learning_rate,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
            return self.optimizer

    globals()[name] = LngramTrainer
    return LngramTrainer
