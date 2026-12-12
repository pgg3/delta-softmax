"""Apple Silicon Metal Shading Language (MSL) inference kernels for Constant-KV Qwen3.5-DeltaSoftmax.

Compiled JIT at runtime via `torch.mps.compile_shader` with zero external C++/Xcode build dependencies:
1. `metal_int8_gemv_bf16`: Fused per-channel INT8 weight-only GEMV (streams 1 byte/weight directly in registers
   via SIMDgroup reductions, eliminating 9GB->18GB BF16 dequantization buffers on decode).
2. `metal_gdn_step`: Fused Qwen3.5 Gated DeltaNet depthwise conv1d + SiLU + L2-normalized recurrent delta-rule
   state update + gated RMSNorm*SiLU (collapses ~22 PyTorch fallback ops/layer into 2 coalesced Metal kernels).
"""
from __future__ import annotations

from typing import Any
import math
import torch

HAS_MPS_SHADER = bool(
    hasattr(torch, "backends")
    and hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
    and hasattr(torch.mps, "compile_shader")
)

_METAL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

kernel void int8_gemv_bf16(
    device const bfloat* x       [[buffer(0)]],
    device const char4* wq4      [[buffer(1)]],
    device const float* scale    [[buffer(2)]],
    device const bfloat* bias    [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    constant uint& N             [[buffer(5)]],
    constant uint& K4            [[buffer(6)]],
    constant uint& has_bias      [[buffer(7)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 8 + simd_id;
    if (row >= N) return;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    device const char4* w_row = wq4 + row * K4;
    float acc = 0.0f;

    uint col = simd_lane * 2;
    for (; col + 1 < K4; col += 64) {
        char4 w0 = w_row[col];
        char4 w1 = w_row[col + 1];
        bfloat4 x0 = x4[col];
        bfloat4 x1 = x4[col + 1];
        acc = fma(float(w0.x), float(x0.x), acc);
        acc = fma(float(w0.y), float(x0.y), acc);
        acc = fma(float(w0.z), float(x0.z), acc);
        acc = fma(float(w0.w), float(x0.w), acc);
        acc = fma(float(w1.x), float(x1.x), acc);
        acc = fma(float(w1.y), float(x1.y), acc);
        acc = fma(float(w1.z), float(x1.z), acc);
        acc = fma(float(w1.w), float(x1.w), acc);
    }
    if (col < K4) {
        char4 w0 = w_row[col];
        bfloat4 x0 = x4[col];
        acc = fma(float(w0.x), float(x0.x), acc);
        acc = fma(float(w0.y), float(x0.y), acc);
        acc = fma(float(w0.z), float(x0.z), acc);
        acc = fma(float(w0.w), float(x0.w), acc);
    }

    float sum = simd_sum(acc) * scale[row];
    if (has_bias != 0) sum += float(bias[row]);
    if (simd_lane == 0) out[row] = bfloat(sum);
}

kernel void gdn_conv1d_silu_step(
    device bfloat* conv_state       [[buffer(0)]],
    device const bfloat* proj_in    [[buffer(1)]],
    device const bfloat* conv_w     [[buffer(2)]],
    device const bfloat* conv_b     [[buffer(3)]],
    device float* conv_out          [[buffer(4)]],
    constant uint& conv_dim         [[buffer(5)]],
    constant uint& state_len        [[buffer(6)]],
    constant uint& has_bias         [[buffer(7)]],
    constant uint& seen_zero        [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= conv_dim) return;
    uint base_s = tid * state_len;
    uint k_sz = state_len + 1;
    uint base_w = tid * k_sz;
    float acc = (has_bias != 0) ? float(conv_b[tid]) : 0.0f;
    for (uint j = 0; j < state_len; ++j) {
        float sj = (seen_zero != 0) ? 0.0f : float(conv_state[base_s + j]);
        acc = fma(sj, float(conv_w[base_w + j]), acc);
        if (j + 1 < state_len) {
            conv_state[base_s + j] = (seen_zero != 0) ? bfloat(0.0f) : conv_state[base_s + j + 1];
        }
    }
    bfloat x_bf = proj_in[tid];
    conv_state[base_s + state_len - 1] = x_bf;
    acc = fma(float(x_bf), float(conv_w[base_w + state_len]), acc);
    float silu_v = acc / (1.0f + exp(-acc));
    conv_out[tid] = float(bfloat(silu_v));
}

kernel void gdn_recurrent_step(
    device const float* conv_out    [[buffer(0)]],
    device const bfloat* z_in       [[buffer(1)]],
    device const bfloat* b_in       [[buffer(2)]],
    device const bfloat* a_in       [[buffer(3)]],
    device const float* A_log       [[buffer(4)]],
    device const bfloat* dt_bias    [[buffer(5)]],
    device const bfloat* norm_w     [[buffer(6)]],
    device float* rec_state         [[buffer(7)]],
    device bfloat* gated_out        [[buffer(8)]],
    constant uint& head_dim         [[buffer(9)]],
    constant uint& key_dim          [[buffer(10)]],
    constant uint& kv_rep           [[buffer(11)]],
    constant float& rms_eps         [[buffer(12)]],
    constant uint& seen_zero        [[buffer(13)]],
    constant uint& z_offset         [[buffer(14)]],
    constant uint& b_offset         [[buffer(15)]],
    constant uint& a_offset         [[buffer(16)]],
    uint h_v       [[threadgroup_position_in_grid]],
    uint lid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint D = head_dim;
    uint n_simd = (D + 31) / 32;
    uint h_k = h_v / kv_rep;
    bool active = (lid < D);

    float q_raw = active ? conv_out[h_k * D + lid] : 0.0f;
    float k_raw = active ? conv_out[key_dim + h_k * D + lid] : 0.0f;
    float v_val = active ? conv_out[2 * key_dim + h_v * D + lid] : 0.0f;

    float q_sq = simd_sum(q_raw * q_raw);
    float k_sq = simd_sum(k_raw * k_raw);
    threadgroup float rq[4], rk[4];
    threadgroup float q_sh[128], k_sh[128];
    threadgroup float g_sh, beta_sh;

    if (simd_lane == 0 && simd_id < 4) {
        rq[simd_id] = (simd_id < n_simd) ? q_sq : 0.0f;
        rk[simd_id] = (simd_id < n_simd) ? k_sq : 0.0f;
    }
    if (lid == 0) {
        float bv = float(b_in[b_offset + h_v]);
        beta_sh = 1.0f / (1.0f + exp(-bv));
        float x_dt = float(a_in[a_offset + h_v]) + float(dt_bias[h_v]);
        float sp = (x_dt > 20.0f) ? x_dt : log(1.0f + exp(x_dt));
        g_sh = exp(-exp(A_log[h_v]) * sp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        float q_tot = rq[0] + rq[1] + rq[2] + rq[3];
        float k_tot = rk[0] + rk[1] + rk[2] + rk[3];
        float q_inv = rsqrt(q_tot + 1e-6f) * rsqrt(float(D));
        float k_inv = rsqrt(k_tot + 1e-6f);
        q_sh[lid] = q_raw * q_inv;
        k_sh[lid] = k_raw * k_inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_val = 0.0f;
    if (active) {
        device float* S_col = rec_state + (h_v * D * D) + lid;
        if (seen_zero != 0) {
            float delta = v_val * beta_sh;
            for (uint i = 0; i < D; ++i) {
                float sn = k_sh[i] * delta;
                S_col[i * D] = sn;
                out_val = fma(sn, q_sh[i], out_val);
            }
        } else {
            float s_reg[128];
            float kv_mem = 0.0f;
            float g_v = g_sh;
            for (uint i = 0; i < D; ++i) {
                float sd = S_col[i * D] * g_v;
                s_reg[i] = sd;
                kv_mem = fma(sd, k_sh[i], kv_mem);
            }
            float delta = (v_val - kv_mem) * beta_sh;
            for (uint i = 0; i < D; ++i) {
                float sn = fma(k_sh[i], delta, s_reg[i]);
                S_col[i * D] = sn;
                out_val = fma(sn, q_sh[i], out_val);
            }
        }
    }

    float o_sq = simd_sum(active ? (out_val * out_val) : 0.0f);
    if (simd_lane == 0 && simd_id < 4) {
        rq[simd_id] = (simd_id < n_simd) ? o_sq : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
        float o_tot = rq[0] + rq[1] + rq[2] + rq[3];
        float rrms = rsqrt(o_tot * (1.0f / float(D)) + rms_eps);
        float normed = float(bfloat(out_val * rrms)) * float(norm_w[lid]);
        float zv = float(z_in[z_offset + h_v * D + lid]);
        float silu_z = zv / (1.0f + exp(-zv));
        gated_out[h_v * D + lid] = bfloat(normed * silu_z);
    }
}

kernel void rmsnorm_1plw_bf16(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant uint& D4            [[buffer(3)]],
    constant float& eps          [[buffer(4)]],
    uint row       [[threadgroup_position_in_grid]],
    uint lid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x) + row * D4;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w);
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out) + row * D4;

    float sq = 0.0f;
    for (uint i = lid; i < D4; i += 256) {
        bfloat4 v = x4[i];
        float4 vf = float4(v);
        sq = fma(vf.x, vf.x, sq);
        sq = fma(vf.y, vf.y, sq);
        sq = fma(vf.z, vf.z, sq);
        sq = fma(vf.w, vf.w, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sh[8];
    if (simd_lane == 0) sh[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    float rrms = rsqrt(tot / float(D4 * 4) + eps);

    for (uint i = lid; i < D4; i += 256) {
        float4 vf = float4(x4[i]) * rrms;
        float4 wf = 1.0f + float4(w4[i]);
        o4[i] = bfloat4(vf * wf);
    }
}

kernel void int8_swiglu_gemv_bf16(
    device const bfloat* x          [[buffer(0)]],
    device const char4* w_gate4     [[buffer(1)]],
    device const float* s_gate      [[buffer(2)]],
    device const char4* w_up4       [[buffer(3)]],
    device const float* s_up        [[buffer(4)]],
    device bfloat* out              [[buffer(5)]],
    constant uint& N                [[buffer(6)]],
    constant uint& K4               [[buffer(7)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 8 + simd_id;
    if (row >= N) return;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    device const char4* g_row = w_gate4 + row * K4;
    device const char4* u_row = w_up4 + row * K4;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    uint col = simd_lane * 2;
    for (; col + 1 < K4; col += 64) {
        bfloat4 x0 = x4[col];
        bfloat4 x1 = x4[col + 1];
        char4 g0 = g_row[col];
        char4 g1 = g_row[col + 1];
        char4 u0 = u_row[col];
        char4 u1 = u_row[col + 1];
        acc_g = fma(float(g0.x), float(x0.x), acc_g);
        acc_g = fma(float(g0.y), float(x0.y), acc_g);
        acc_g = fma(float(g0.z), float(x0.z), acc_g);
        acc_g = fma(float(g0.w), float(x0.w), acc_g);
        acc_g = fma(float(g1.x), float(x1.x), acc_g);
        acc_g = fma(float(g1.y), float(x1.y), acc_g);
        acc_g = fma(float(g1.z), float(x1.z), acc_g);
        acc_g = fma(float(g1.w), float(x1.w), acc_g);

        acc_u = fma(float(u0.x), float(x0.x), acc_u);
        acc_u = fma(float(u0.y), float(x0.y), acc_u);
        acc_u = fma(float(u0.z), float(x0.z), acc_u);
        acc_u = fma(float(u0.w), float(x0.w), acc_u);
        acc_u = fma(float(u1.x), float(x1.x), acc_u);
        acc_u = fma(float(u1.y), float(x1.y), acc_u);
        acc_u = fma(float(u1.z), float(x1.z), acc_u);
        acc_u = fma(float(u1.w), float(x1.w), acc_u);
    }
    if (col < K4) {
        bfloat4 x0 = x4[col];
        char4 g0 = g_row[col];
        char4 u0 = u_row[col];
        acc_g = fma(float(g0.x), float(x0.x), acc_g);
        acc_g = fma(float(g0.y), float(x0.y), acc_g);
        acc_g = fma(float(g0.z), float(x0.z), acc_g);
        acc_g = fma(float(g0.w), float(x0.w), acc_g);
        acc_u = fma(float(u0.x), float(x0.x), acc_u);
        acc_u = fma(float(u0.y), float(x0.y), acc_u);
        acc_u = fma(float(u0.z), float(x0.z), acc_u);
        acc_u = fma(float(u0.w), float(x0.w), acc_u);
    }

    float g_val = simd_sum(acc_g) * s_gate[row];
    float u_val = simd_sum(acc_u) * s_up[row];
    if (simd_lane == 0) {
        float silu_g = float(bfloat(g_val / (1.0f + exp(-g_val))));
        out[row] = bfloat(silu_g * float(bfloat(u_val)));
    }
}

kernel void gather_partial_rope_kv_bf16(
    device const bfloat* k_blocks   [[buffer(0)]],
    device const bfloat* v_blocks   [[buffer(1)]],
    device const long* slots        [[buffer(2)]],
    device const float* positions   [[buffer(3)]],
    device const float* inv_freq    [[buffer(4)]],
    device bfloat* k_out            [[buffer(5)]],
    device bfloat* v_out            [[buffer(6)]],
    constant uint& H_kv             [[buffer(7)]],
    constant uint& B_sz             [[buffer(8)]],
    constant uint& D                [[buffer(9)]],
    constant uint& rot_half         [[buffer(10)]],
    constant uint& N_tok            [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // gid.x in [0, D - rot_half - 1]: [0..rot_half-1] handles rotated pair (d, d+rot_half); [rot_half..D-rot_half-1] copies pass-through + V
    // gid.y in [0, H_kv * N_tok - 1]
    uint h = gid.y / N_tok;
    uint t = gid.y % N_tok;
    if (h >= H_kv) return;

    uint page_idx = t / B_sz;
    uint blk_off = t % B_sz;
    long slot = slots[page_idx];
    uint src_base = ((uint(slot) * H_kv + h) * B_sz + blk_off) * D;
    uint dst_base = (h * N_tok + t) * D;

    uint c = gid.x;
    if (c < rot_half) {
        float pos = positions[h * N_tok + t];
        float angle = pos * inv_freq[c];
        float cs = cos(angle);
        float sn = sin(angle);
        float k1 = float(k_blocks[src_base + c]);
        float k2 = float(k_blocks[src_base + c + rot_half]);
        k_out[dst_base + c] = bfloat(k1 * cs - k2 * sn);
        k_out[dst_base + c + rot_half] = bfloat(k2 * cs + k1 * sn);
        v_out[dst_base + c] = v_blocks[src_base + c];
        v_out[dst_base + c + rot_half] = v_blocks[src_base + c + rot_half];
    } else {
        uint d_idx = c + rot_half;
        if (d_idx < D) {
            k_out[dst_base + d_idx] = k_blocks[src_base + d_idx];
            v_out[dst_base + d_idx] = v_blocks[src_base + d_idx];
        }
    }
}

kernel void paged_ckv_flash_decode_d256(
    device const bfloat* q_rot      [[buffer(0)]],
    device const bfloat* k_blocks   [[buffer(1)]],
    device const bfloat* v_blocks   [[buffer(2)]],
    device const long* slots        [[buffer(3)]],
    device const float* pos_blocks  [[buffer(4)]],
    device const float* page_ell    [[buffer(5)]],
    device const float* inv_freq    [[buffer(6)]],
    device float* split_m           [[buffer(7)]],
    device float* split_l           [[buffer(8)]],
    device float* split_o           [[buffer(9)]],
    constant uint& n_pages          [[buffer(10)]],
    constant uint& num_splits       [[buffer(11)]],
    constant float& scale           [[buffer(12)]],
    uint2 tgid      [[threadgroup_position_in_grid]],
    uint d          [[thread_index_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_id    [[simdgroup_index_in_threadgroup]]
) {
    uint s_idx = tgid.x;
    uint h_kv = tgid.y;
    uint pages_per_split = (n_pages + num_splits - 1) / num_splits;
    uint p_start = s_idx * pages_per_split;
    uint p_end = min(n_pages, p_start + pages_per_split);

    uint q_head_base = (h_kv * 4) * 256;
    float q0 = float(q_rot[q_head_base + 0 * 256 + d]) * scale;
    float q1 = float(q_rot[q_head_base + 1 * 256 + d]) * scale;
    float q2 = float(q_rot[q_head_base + 2 * 256 + d]) * scale;
    float q3 = float(q_rot[q_head_base + 3 * 256 + d]) * scale;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    float freq_d = (d < 32) ? inv_freq[d] : ((d < 64) ? inv_freq[d - 32] : 0.0f);

    threadgroup float k_rot_sh[64];
    threadgroup float red[4][8];
    threadgroup float scores_sh[4];

    for (uint p = p_start; p < p_end; ++p) {
        uint slot = uint(slots[p]);
        float ell = page_ell[h_kv * n_pages + p];
        uint kv_page_base = ((slot * 4 + h_kv) * 16) * 256;
        uint pos_page_base = (h_kv * n_pages + p) * 16;

        for (uint b = 0; b < 16; ++b) {
            float kd = float(k_blocks[kv_page_base + b * 256 + d]);
            if (d < 64) k_rot_sh[d] = kd;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (d < 32) {
                float angle = pos_blocks[pos_page_base + b] * freq_d;
                float cs = cos(angle), sn = sin(angle);
                kd = k_rot_sh[d] * cs - k_rot_sh[d + 32] * sn;
            } else if (d < 64) {
                float angle = pos_blocks[pos_page_base + b] * freq_d;
                float cs = cos(angle), sn = sin(angle);
                kd = k_rot_sh[d] * cs + k_rot_sh[d - 32] * sn;
            }

            float p0 = simd_sum(q0 * kd);
            float p1 = simd_sum(q1 * kd);
            float p2 = simd_sum(q2 * kd);
            float p3 = simd_sum(q3 * kd);
            if (simd_lane == 0) {
                red[0][simd_id] = p0;
                red[1][simd_id] = p1;
                red[2][simd_id] = p2;
                red[3][simd_id] = p3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (d < 4) {
                scores_sh[d] = (red[d][0]+red[d][1]+red[d][2]+red[d][3]+red[d][4]+red[d][5]+red[d][6]+red[d][7]) + ell;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float vd = float(v_blocks[kv_page_base + b * 256 + d]);
            float s0 = scores_sh[0], s1 = scores_sh[1], s2 = scores_sh[2], s3 = scores_sh[3];

            if (s0 > -INFINITY) {
                float mn = max(m0, s0);
                float alpha = (m0 == -INFINITY) ? 0.0f : exp(m0 - mn);
                float pr = exp(s0 - mn);
                l0 = l0 * alpha + pr; o0 = o0 * alpha + pr * vd; m0 = mn;
            }
            if (s1 > -INFINITY) {
                float mn = max(m1, s1);
                float alpha = (m1 == -INFINITY) ? 0.0f : exp(m1 - mn);
                float pr = exp(s1 - mn);
                l1 = l1 * alpha + pr; o1 = o1 * alpha + pr * vd; m1 = mn;
            }
            if (s2 > -INFINITY) {
                float mn = max(m2, s2);
                float alpha = (m2 == -INFINITY) ? 0.0f : exp(m2 - mn);
                float pr = exp(s2 - mn);
                l2 = l2 * alpha + pr; o2 = o2 * alpha + pr * vd; m2 = mn;
            }
            if (s3 > -INFINITY) {
                float mn = max(m3, s3);
                float alpha = (m3 == -INFINITY) ? 0.0f : exp(m3 - mn);
                float pr = exp(s3 - mn);
                l3 = l3 * alpha + pr; o3 = o3 * alpha + pr * vd; m3 = mn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint meta_base = (h_kv * num_splits + s_idx) * 4;
    if (d == 0) {
        split_m[meta_base + 0] = m0; split_m[meta_base + 1] = m1; split_m[meta_base + 2] = m2; split_m[meta_base + 3] = m3;
        split_l[meta_base + 0] = l0; split_l[meta_base + 1] = l1; split_l[meta_base + 2] = l2; split_l[meta_base + 3] = l3;
    }
    uint out_base = meta_base * 256;
    split_o[out_base + 0 * 256 + d] = o0;
    split_o[out_base + 1 * 256 + d] = o1;
    split_o[out_base + 2 * 256 + d] = o2;
    split_o[out_base + 3 * 256 + d] = o3;
}
"""

_COMPILED_LIB: Any = None
_DUMMY_BF16: dict[torch.device, torch.Tensor] = {}


def _get_metal_lib() -> Any:
    global _COMPILED_LIB
    if _COMPILED_LIB is None:
        _COMPILED_LIB = torch.mps.compile_shader(_METAL_SOURCE)
    return _COMPILED_LIB


def _dummy_bf16(device: torch.device) -> torch.Tensor:
    buf = _DUMMY_BF16.get(device)
    if buf is None:
        buf = torch.zeros(1, dtype=torch.bfloat16, device=device)
        _DUMMY_BF16[device] = buf
    return buf


def can_use_metal_int8_gemv(x: torch.Tensor, in_features: int) -> bool:
    return (
        HAS_MPS_SHADER
        and x.device.type == "mps"
        and x.dtype == torch.bfloat16
        and (x.numel() == in_features)
        and (in_features % 4 == 0)
        and not torch.is_grad_enabled()
    )


def metal_int8_gemv_bf16(
    x: torch.Tensor,
    weight_q: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    out_features, in_features = weight_q.shape
    x_c = x if x.is_contiguous() else x.contiguous()
    out_shape = (*x.shape[:-1], out_features)
    out = torch.empty(out_shape, dtype=torch.bfloat16, device=x.device)
    has_b = 1 if bias is not None else 0
    b_buf = bias.contiguous() if bias is not None else _dummy_bf16(x.device)
    n_groups = (out_features + 7) // 8
    _get_metal_lib().int8_gemv_bf16(
        x_c,
        weight_q,
        scale,
        b_buf,
        out,
        int(out_features),
        int(in_features // 4),
        has_b,
        threads=(n_groups * 256, 1, 1),
        group_size=(256, 1, 1),
    )
    return out


def can_use_metal_gdn_step(
    hidden_states: torch.Tensor,
    head_k_dim: int,
    head_v_dim: int,
    running_state: Any,
    differentiable_state: Any,
) -> bool:
    return (
        HAS_MPS_SHADER
        and hidden_states.device.type == "mps"
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape[:2] == (1, 1)
        and running_state is not None
        and differentiable_state is None
        and head_k_dim == head_v_dim
        and head_v_dim in (16, 32, 64, 128)
        and not torch.is_grad_enabled()
    )


def metal_gdn_fused_recurrent_step(
    proj_or_qkv: torch.Tensor,
    z_in: torch.Tensor,
    b_in: torch.Tensor,
    a_in: torch.Tensor,
    z_offset: int,
    b_offset: int,
    a_offset: int,
    conv_state: torch.Tensor,
    conv_w_2d: torch.Tensor,
    conv_b: torch.Tensor | None,
    conv_scratch: torch.Tensor,
    A_log_f32: torch.Tensor,
    dt_bias_bf16: torch.Tensor,
    norm_w_bf16: torch.Tensor,
    recurrent_state: torch.Tensor,
    conv_dim: int,
    state_len: int,
    num_v_heads: int,
    head_dim: int,
    key_dim: int,
    kv_rep: int,
    rms_eps: float,
    seen_tokens: int,
) -> torch.Tensor:
    dev = proj_or_qkv.device
    lib = _get_metal_lib()
    has_cb = 1 if conv_b is not None else 0
    cb_buf = conv_b if conv_b is not None else _dummy_bf16(dev)
    sz = 1 if seen_tokens == 0 else 0

    conv_tg = 256
    conv_threads = ((conv_dim + conv_tg - 1) // conv_tg) * conv_tg
    lib.gdn_conv1d_silu_step(
        conv_state,
        proj_or_qkv,
        conv_w_2d,
        cb_buf,
        conv_scratch,
        int(conv_dim),
        int(state_len),
        has_cb,
        sz,
        threads=(conv_threads, 1, 1),
        group_size=(conv_tg, 1, 1),
    )

    rec_tg = max(32, int(head_dim))
    gated_out = torch.empty((1, 1, num_v_heads * head_dim), dtype=torch.bfloat16, device=dev)
    lib.gdn_recurrent_step(
        conv_scratch,
        z_in,
        b_in,
        a_in,
        A_log_f32,
        dt_bias_bf16,
        norm_w_bf16,
        recurrent_state,
        gated_out,
        int(head_dim),
        int(key_dim),
        int(kv_rep),
        float(rms_eps),
        sz,
        int(z_offset),
        int(b_offset),
        int(a_offset),
        threads=(num_v_heads * rec_tg, 1, 1),
        group_size=(rec_tg, 1, 1),
    )
    return gated_out


def metal_rmsnorm_1plw_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dim = x.size(-1)
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    out = torch.empty_like(x_c)
    rows = x_c.numel() // dim
    _get_metal_lib().rmsnorm_1plw_bf16(
        x_c,
        w_c,
        out,
        int(dim // 4),
        float(eps),
        threads=(rows * 256, 1, 1),
        group_size=(256, 1, 1),
    )
    return out


def metal_int8_swiglu_mlp_step(
    x: torch.Tensor,
    gate_proj: Any,
    up_proj: Any,
    down_proj: Any,
) -> torch.Tensor:
    n_inter, k_in = gate_proj.weight_q.shape
    x_c = x if x.is_contiguous() else x.contiguous()
    inter = torch.empty((*x_c.shape[:-1], n_inter), dtype=torch.bfloat16, device=x_c.device)
    n_groups = (n_inter + 7) // 8
    _get_metal_lib().int8_swiglu_gemv_bf16(
        x_c,
        gate_proj.weight_q,
        gate_proj.scale,
        up_proj.weight_q,
        up_proj.scale,
        inter,
        int(n_inter),
        int(k_in // 4),
        threads=(n_groups * 256, 1, 1),
        group_size=(256, 1, 1),
    )
    return down_proj(inter)


def metal_gather_partial_rope_kv_bf16(
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    slot_t: torch.Tensor,
    positions: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, h_kv, b_sz, head_dim = k_blocks.shape
    p_cnt = int(slot_t.numel())
    n_tok = p_cnt * b_sz
    dev = k_blocks.device
    k_out = torch.empty((1, h_kv, n_tok, head_dim), dtype=torch.bfloat16, device=dev)
    v_out = torch.empty((1, h_kv, n_tok, head_dim), dtype=torch.bfloat16, device=dev)
    rot_half = rotary_dim // 2
    cols = head_dim - rot_half
    pos_c = positions if positions.is_contiguous() else positions.contiguous()
    slot_c = slot_t if slot_t.is_contiguous() else slot_t.contiguous()
    _get_metal_lib().gather_partial_rope_kv_bf16(
        k_blocks,
        v_blocks,
        slot_c,
        pos_c,
        inv_freq_f32,
        k_out,
        v_out,
        int(h_kv),
        int(b_sz),
        int(head_dim),
        int(rot_half),
        int(n_tok),
        threads=(cols, h_kv * n_tok, 1),
        group_size=(math.gcd(cols, 64) or 1, 1, 1),
    )
    return k_out, v_out


def metal_paged_ckv_flash_decode_d256(
    q_rot: torch.Tensor,
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    slot_t: torch.Tensor,
    pos_blocks: torch.Tensor,
    hist_ell_traj: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_pages = int(slot_t.numel())
    dev = q_rot.device
    num_splits = min(n_pages, 16 if n_pages >= 64 else max(1, (n_pages + 7) // 8))
    q_c = q_rot if q_rot.is_contiguous() else q_rot.contiguous()
    slot_c = slot_t if slot_t.is_contiguous() else slot_t.contiguous()
    pos_c = pos_blocks if pos_blocks.is_contiguous() else pos_blocks.contiguous()
    ell_c = hist_ell_traj if hist_ell_traj.is_contiguous() else hist_ell_traj.contiguous()

    split_m = torch.empty((4, num_splits, 4), dtype=torch.float32, device=dev)
    split_l = torch.empty((4, num_splits, 4), dtype=torch.float32, device=dev)
    split_o = torch.empty((4, num_splits, 4, 256), dtype=torch.float32, device=dev)

    _get_metal_lib().paged_ckv_flash_decode_d256(
        q_c,
        k_blocks,
        v_blocks,
        slot_c,
        pos_c,
        ell_c,
        inv_freq_f32,
        split_m,
        split_l,
        split_o,
        int(n_pages),
        int(num_splits),
        float(scaling),
        threads=(num_splits * 256, 4, 1),
        group_size=(256, 1, 1),
    )

    sm = split_m.permute(0, 2, 1).reshape(1, 16, 1, num_splits)
    sl = split_l.permute(0, 2, 1).reshape(1, 16, 1, num_splits)
    so = split_o.permute(0, 2, 1, 3).reshape(1, 16, num_splits, 256)
    m_acc = sm.amax(dim=-1, keepdim=True)
    m_safe = torch.where(m_acc == float("-inf"), 0.0, m_acc)
    scales = torch.where(sm > float("-inf"), torch.exp(sm - m_safe), 0.0)
    l_acc = (sl * scales).sum(dim=-1, keepdim=True)
    o_acc = torch.matmul(scales, so)
    return m_acc, l_acc, o_acc
