# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)


@triton.jit
def _weighted_qk_rope_cache(
    QKV,
    Q_WEIGHT,
    K_WEIGHT,
    ROPE,
    POSITIONS,
    SLOTS,
    Q_OUT,
    CACHE,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    pair = tl.arange(0, D // 2)
    even = pair * 2
    is_query = head < Q_HEADS
    src = (token * (Q_HEADS + 2 * KV_HEADS) + head) * D
    x0 = tl.load(QKV + src + even).to(tl.float32)
    x1 = tl.load(QKV + src + even + 1).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, axis=0) / D + EPS)
    weights = tl.where(is_query, Q_WEIGHT, K_WEIGHT)
    x0 = x0 * inv_rms * tl.load(weights + even)
    x1 = x1 * inv_rms * tl.load(weights + even + 1)
    pos = tl.load(POSITIONS + token).to(tl.int64)
    cos = tl.load(ROPE + pos * D + pair)
    sin = tl.load(ROPE + pos * D + D // 2 + pair)
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    if is_query:
        dest = (token * Q_HEADS + head) * D + even
        tl.store(Q_OUT + dest, y0)
        tl.store(Q_OUT + dest + 1, y1)
    else:
        slot = tl.load(SLOTS + token, mask=token < NUM_SLOTS, other=-1).to(tl.int64)
        if slot >= 0:
            block = slot // BLOCK_SIZE
            offset = slot % BLOCK_SIZE
            dest = (
                block * BLOCK_STRIDE
                + (head - Q_HEADS) * HEAD_STRIDE
                + offset * SLOT_STRIDE
            )
            col = even * COL_STRIDE
            tl.store(CACHE + dest + col, y0)
            tl.store(CACHE + dest + col + COL_STRIDE, y1)
            v0 = tl.load(QKV + src + KV_HEADS * D + even)
            v1 = tl.load(QKV + src + KV_HEADS * D + even + 1)
            tl.store(CACHE + dest + D * COL_STRIDE + col, v0)
            tl.store(CACHE + dest + D * COL_STRIDE + col + COL_STRIDE, v1)


def _update_cache(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    rope: torch.Tensor,
    positions: torch.Tensor,
    q: torch.Tensor,
    eps: float,
    layer_name: LayerNameType,
) -> torch.Tensor:
    _, _, cache, slots = get_attention_context(_resolve_layer_name(layer_name))
    if slots is not None:
        _, kv_heads, block_size, _ = cache.shape
        _, q_heads, dim = q.shape
        _weighted_qk_rope_cache[(qkv.shape[0], q_heads + kv_heads)](
            qkv,
            qw,
            kw,
            rope,
            positions,
            slots,
            q,
            cache,
            q_heads,
            kv_heads,
            dim,
            block_size,
            eps,
            *cache.stride(),
            slots.numel(),
            num_warps=1,
            enable_fp_fusion=False,
        )
    else:
        q.zero_()
    return qkv.new_empty(0)


def _update_cache_fake(qkv, qw, kw, rope, positions, q, eps, layer_name):
    return qkv.new_empty(0)


direct_register_custom_op(
    op_name="ergo_amd_weighted_qk_rope_cache",
    op_func=_update_cache,
    mutates_args=["q"],
    fake_impl=_update_cache_fake,
)


def weighted_qk_attention(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    rope: torch.Tensor,
    positions: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    eps: float,
    layer_name: str,
) -> torch.Tensor:
    tokens = qkv.shape[0]
    head_dim = qw.numel()
    q = qkv.new_empty((tokens, q_heads, head_dim))
    output = torch.empty_like(q)
    _, k, v = qkv.view(tokens, q_heads + 2 * kv_heads, head_dim).split(
        (q_heads, kv_heads, kv_heads), dim=1
    )
    encoded = _encode_layer_name(layer_name)
    kv_dep = torch.ops.vllm.ergo_amd_weighted_qk_rope_cache(
        qkv, qw, kw, rope, positions, q, eps, encoded
    )
    torch.ops.vllm.unified_attention_with_output(
        q, k, v, output, encoded, kv_cache_dummy_dep=kv_dep
    )
    return output.flatten(1)
