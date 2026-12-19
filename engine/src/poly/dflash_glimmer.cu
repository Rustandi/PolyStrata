// src/poly/dflash_glimmer.cu - Native CUDA DFlash-2 drafter for Meta's Muse Glimmer 1.5 30B INT4 GGUF.
#include "dflash_glimmer.hpp"

#include "wide_mmvq.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

constexpr uint32_t kGgmlF32 = 0;
constexpr uint32_t kGgmlQ8_0 = 8;
constexpr uint32_t kGgmlBF16 = 30;
constexpr int kHeadDim = 128;
constexpr int kFcStripRows = 512;   // 512 * 18,720 B = 9.14 MiB staging slab when fc_staged is active
constexpr int kHeadSliceRows = 8;   // 8 * 202,048 * 4 B = 6.17 MiB logit slice scratch (1 pass for --window 8)
constexpr int kTopKSplits = 32;     // 32 vocab splits x n_emit rows saturates all SMs and fits each slice in L1

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("Muse Glimmer DFlash-2 ") + what + ": " + cudaGetErrorString(e));
}

inline void ck_last(const char* what) { ck(cudaGetLastError(), what); }

inline float bf16_to_f32_host(uint16_t h) noexcept {
    uint32_t u = (uint32_t) h << 16;
    float f = 0.f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

#pragma pack(push, 1)
struct BlockQ80 {
    uint16_t d;
    int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ80) == 34, "ggml Q8_0 block must be 34 bytes");

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void glimmer_df2_capture_tap_kernel(const float* __restrict__ r_dev, float* __restrict__ taps_dev,
                                               int n_embd, int n_taps, int slot, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (c >= n_embd || row >= rows) return;
    taps_dev[((size_t) row * n_taps + slot) * n_embd + c] = r_dev[(size_t) row * n_embd + c];
}

__global__ void glimmer_df2_fill_mask_kernel(const float* __restrict__ mask_row, float* __restrict__ h_blk,
                                             int n_embd, int block_size) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y + 1;   // rows 1..block_size-1
    if (c >= n_embd || row >= block_size) return;
    h_blk[(size_t) row * n_embd + c] = mask_row[c];
}

__global__ void glimmer_df2_scatter_strip_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                                 int strip_rows, int dst_stride, int row0, int ncols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (r >= strip_rows || c >= ncols) return;
    dst[(size_t) c * dst_stride + (row0 + r)] = src[(size_t) c * strip_rows + r];
}

// Quantize row-major BF16 [n_out, n_in] -> ggml Q8_0 blocks [n_out * (n_in / 32)].
__global__ void glimmer_df2_bf16_to_q8_0_kernel(const uint16_t* __restrict__ src, BlockQ80* __restrict__ dst,
                                                int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint16_t* s = src + b * 32;
    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = __uint_as_float((uint32_t) s[i] << 16);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float d = amax / 127.0f;
    const float inv = d != 0.0f ? (1.0f / d) : 0.0f;
    BlockQ80 out;
    out.d = __half_as_ushort(__float2half(d));
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = __float2int_rn(v[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out.qs[i] = (int8_t) q;
    }
    dst[b] = out;
}

// Exact DFlash-2 two-tap dynamic convolution (matches ggml-org/llama.cpp src/models/dflash2.cpp:54-110).
// dyn: [B, 2 * 2 * G] (layout [group, tap, side, token]); base: [2, 2, H] (layout [c, tap, side]).
__global__ void glimmer_df2_conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                        const float* __restrict__ base, float* __restrict__ y,
                                        int H, int B, int group_size, int side, bool add_res) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= H || b >= B) return;
    const int G = H / group_size;
    const int g = c / group_size;
    const int proj = 4 * G;
    const float* base_s = base + (size_t) side * (2 * H);
    const float* dyn_s = dyn + (size_t) b * proj + (size_t) side * (2 * G);
    float acc = (base_s[c] + dyn_s[g]) * x[(size_t) b * H + c];
    if (b >= 1) {
        acc = fmaf(base_s[H + c] + dyn_s[G + g], x[(size_t) (b - 1) * H + c], acc);
    }
    if (add_res) y[(size_t) b * H + c] += acc;
    else y[(size_t) b * H + c] = acc;
}

// Per-head RMS norm + NeoX RoPE on injected K, plus FP16 KV ring write & epoch tag update.
// Grid: dim3(n_kv, n_rows), Block: 128 (head_dim).
__global__ void glimmer_df2_kv_store_kernel(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                            const float* __restrict__ k_norm, uint16_t* __restrict__ ring_k,
                                            uint16_t* __restrict__ ring_v, int64_t* __restrict__ ring_tag,
                                            int n_kv, int ring_slots, int64_t pos0, int32_t epoch,
                                            float eps, double rope_theta) {
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x;   // 0..127
    __shared__ float red[4];
    __shared__ float kn[kHeadDim];
    const size_t in_idx = ((size_t) r * n_kv + h) * kHeadDim + d;
    const float x = k_in[in_idx];
    float ss = warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float scale = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHeadDim + eps);
    const float val = x * scale * (k_norm ? k_norm[d] : 1.0f);
    kn[d] = val;
    __syncthreads();

    const int64_t pos = pos0 + r;
    const int pair = d & 63;
    const double inv_freq = pow(rope_theta, -(double) (2 * pair) / (double) kHeadDim);
    double ang = (double) pos * inv_freq;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    float s, c;
    sincosf((float) ang, &s, &c);
    const float kr = (d < 64) ? (val * c - kn[d + 64] * s) : (val * c + kn[d - 64] * s);

    const int slot = (int) (pos % ring_slots);
    const size_t dst_idx = ((size_t) slot * n_kv + h) * kHeadDim + d;
    ring_k[dst_idx] = __half_as_ushort(__float2half(kr));
    ring_v[dst_idx] = __half_as_ushort(__float2half(v_in[in_idx]));
    if (ring_tag && h == 0 && d == 0) {
        ring_tag[slot] = ((int64_t) epoch << 32) | pos;
    }
}

// Per-head RMS norm + NeoX RoPE on block Q and K in-place (reads anchor_pos from meta_dev[0] for graph capture).
// Grid: dim3(n_head + n_kv, B), Block: 128 (head_dim).
__global__ void glimmer_df2_qk_norm_rope_kernel(float* __restrict__ q, float* __restrict__ k,
                                                const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                                int n_head, int n_kv, const int64_t* __restrict__ meta_dev,
                                                float eps, double rope_theta) {
    const int hh = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x;
    const bool is_q = hh < n_head;
    const int h = is_q ? hh : (hh - n_head);
    const int nh = is_q ? n_head : n_kv;
    float* buf = is_q ? q : k;
    const float* nw = is_q ? q_norm : k_norm;
    __shared__ float red[4];
    __shared__ float normed[kHeadDim];
    const size_t idx = ((size_t) r * nh + h) * kHeadDim + d;
    const float x = buf[idx];
    float ss = warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float scale = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kHeadDim + eps);
    const float val = x * scale * (nw ? nw[d] : 1.0f);
    normed[d] = val;
    __syncthreads();

    const int64_t pos = meta_dev[0] + r;
    const int pair = d & 63;
    const double inv_freq = pow(rope_theta, -(double) (2 * pair) / (double) kHeadDim);
    double ang = (double) pos * inv_freq;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    float s, c;
    sincosf((float) ang, &s, &c);
    buf[idx] = (d < 64) ? (val * c - normed[d + 64] * s) : (val * c + normed[d - 64] * s);
}

// Warp-vectorized, barrier-free FP32 online-softmax GQA attention over FP16 context ring + FP32 block KV.
// Reads anchor_pos = meta_dev[0], epoch = (int32_t)meta_dev[1] so the entire draft pass can run inside one CUDA Graph.
// Grid: dim3((n_head + 3) / 4, B), Block: dim3(32, 4).
__global__ void glimmer_df2_attn_kernel(const float* __restrict__ q,
                                        const uint16_t* __restrict__ ring_k, const uint16_t* __restrict__ ring_v,
                                        const int64_t* __restrict__ ring_tag,
                                        const float* __restrict__ k_blk, const float* __restrict__ v_blk,
                                        float* __restrict__ out,
                                        int n_head, int n_kv, int B, int window, int ring_slots,
                                        const int64_t* __restrict__ meta_dev, bool is_causal) {
    const int h = blockIdx.x * 4 + threadIdx.y;
    const int b = blockIdx.y;
    if (h >= n_head) return;
    const int lane = threadIdx.x;   // 0..31 -> dims 4*lane + {0,1,2,3}
    const int kvh = h / (n_head / n_kv);
    const float scale = rsqrtf((float) kHeadDim);

    const float4 qv = reinterpret_cast<const float4*>(q + ((size_t) b * n_head + h) * kHeadDim)[lane];
    const float q0 = qv.x * scale;
    const float q1 = qv.y * scale;
    const float q2 = qv.z * scale;
    const float q3 = qv.w * scale;

    float m = -INFINITY;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int64_t anchor_pos = meta_dev[0];
    const int64_t ep_hi = (int64_t) ((int32_t) meta_dev[1]) << 32;
    const int64_t q_pos = anchor_pos + b;
    const int64_t lo = (window > 0 && q_pos - (window - 1) > 0) ? (q_pos - (window - 1)) : 0;

    // 1. Attend committed context KV ring [lo, anchor_pos)
    for (int64_t p = lo; p < anchor_pos; ++p) {
        const int slot = (int) (p % ring_slots);
        if (ring_tag[slot] != (ep_hi | p)) continue;
        const size_t base = ((size_t) slot * n_kv + kvh) * kHeadDim;
        const uint2 kr = reinterpret_cast<const uint2*>(ring_k + base)[lane];
        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
        const float score = warp_sum(fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y))));

        const uint2 vr = reinterpret_cast<const uint2*>(ring_v + base)[lane];
        const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
        const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
        const float m_new = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float w = expf(score - m_new);
        l = l * alpha + w;
        o0 = fmaf(o0, alpha, w * v01.x);
        o1 = fmaf(o1, alpha, w * v01.y);
        o2 = fmaf(o2, alpha, w * v23.x);
        o3 = fmaf(o3, alpha, w * v23.y);
        m = m_new;
    }

    // 2. Attend in-block KV [0, is_causal ? b + 1 : B)
    const int k_end = is_causal ? (b + 1) : B;
    for (int k = 0; k < k_end; ++k) {
        const size_t base = ((size_t) k * n_kv + kvh) * kHeadDim;
        const float4 kv = reinterpret_cast<const float4*>(k_blk + base)[lane];
        const float score = warp_sum(fmaf(q0, kv.x, fmaf(q1, kv.y, fmaf(q2, kv.z, q3 * kv.w))));

        const float4 vv = reinterpret_cast<const float4*>(v_blk + base)[lane];
        const float m_new = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float w = expf(score - m_new);
        l = l * alpha + w;
        o0 = fmaf(o0, alpha, w * vv.x);
        o1 = fmaf(o1, alpha, w * vv.y);
        o2 = fmaf(o2, alpha, w * vv.z);
        o3 = fmaf(o3, alpha, w * vv.w);
        m = m_new;
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    reinterpret_cast<float4*>(out + ((size_t) b * n_head + h) * kHeadDim)[lane] =
        make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
}

// Pass 1 of exact parallel top-K (K = 16): split vocab into kTopKSplits L1-resident chunks per row.
// Grid: dim3(kTopKSplits, n_rows), Block: 256 threads (8 warps).
__global__ void glimmer_df2_topk_split_kernel(const float* __restrict__ logits, int n_vocab,
                                              int32_t* __restrict__ part_ids, float* __restrict__ part_vals) {
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (n_vocab + kTopKSplits - 1) / kTopKSplits;
    const int lo = s * chunk;
    const int hi = min(n_vocab, lo + chunk);
    const float* x = logits + (size_t) row * n_vocab;
    const int out_base = (row * kTopKSplits + s) * GlimmerDFlash2::kTopK;

    __shared__ float w_val[8];
    __shared__ int32_t w_idx[8];
    __shared__ int32_t picked[GlimmerDFlash2::kTopK];

    for (int k = 0; k < GlimmerDFlash2::kTopK; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = n_vocab;
        for (int i = lo + tid; i < hi; i += 256) {
            bool used = false;
            for (int p = 0; p < k; ++p) {
                if (i == picked[p]) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float v = x[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            w_val[warp] = best_v;
            w_idx[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = w_val[0];
            int32_t bi = w_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (w_val[w] > bv || (w_val[w] == bv && w_idx[w] < bi)) {
                    bv = w_val[w];
                    bi = w_idx[w];
                }
            }
            picked[k] = bi;
            part_ids[out_base + k] = bi;
            part_vals[out_base + k] = bv;
        }
        __syncthreads();
    }
}

// Pass 2 of exact parallel top-K (K = 16): merge kTopKSplits * 16 = 512 partial candidates per row.
// Grid: dim3(n_rows), Block: 256 threads (8 warps).
__global__ void glimmer_df2_topk_merge_kernel(const int32_t* __restrict__ part_ids,
                                              const float* __restrict__ part_vals, int n_vocab,
                                              int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kCand = kTopKSplits * GlimmerDFlash2::kTopK;   // 512
    const int32_t* ids = part_ids + row * kCand;
    const float* vals = part_vals + row * kCand;

    __shared__ float w_val[8];
    __shared__ int32_t w_idx[8];
    __shared__ int32_t w_pos[8];
    __shared__ int32_t picked_pos[GlimmerDFlash2::kTopK];

    for (int k = 0; k < GlimmerDFlash2::kTopK; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = n_vocab;
        int32_t best_p = -1;
        for (int p = tid; p < kCand; p += 256) {
            bool used = false;
            for (int q = 0; q < k; ++q) {
                if (p == picked_pos[q]) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const int32_t id = ids[p];
            if (id >= n_vocab) continue;
            const float v = vals[p];
            if (v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
                best_p = p;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            const int32_t op = __shfl_xor_sync(0xffffffffu, best_p, o);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
                best_p = op;
            }
        }
        if (lane == 0) {
            w_val[warp] = best_v;
            w_idx[warp] = best_i;
            w_pos[warp] = best_p;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = w_val[0];
            int32_t bi = w_idx[0];
            int32_t bp = w_pos[0];
            for (int w = 1; w < 8; ++w) {
                if (w_val[w] > bv || (w_val[w] == bv && w_idx[w] < bi)) {
                    bv = w_val[w];
                    bi = w_idx[w];
                    bp = w_pos[w];
                }
            }
            picked_pos[k] = bp;
            out_ids[row * GlimmerDFlash2::kTopK + k] = (bi < n_vocab) ? bi : 0;
            out_vals[row * GlimmerDFlash2::kTopK + k] = bv;
        }
        __syncthreads();
    }
}

}  // namespace

struct GlimmerDFlash2::Impl {
    struct Mat {
        void* dev = nullptr;
        const uint8_t* host_ptr = nullptr;
        uint32_t type = 0;
        int n_in = 0;
        int n_out = 0;
        size_t bytes = 0;
    };

    struct LayerTensors {
        const TensorInfo *an = nullptr, *fn = nullptr, *qn = nullptr, *kn = nullptr;
        const TensorInfo *acb = nullptr, *fcb = nullptr, *acp = nullptr, *fcp = nullptr;
        const TensorInfo *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
        const TensorInfo *fg = nullptr, *fu = nullptr, *fd = nullptr;
    };

    struct Layer {
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* attn_conv_base = nullptr;
        float* ffn_conv_base = nullptr;
        Mat attn_conv_proj;
        Mat ffn_conv_proj;
        Mat wq, wk, wv, wo;
        Mat ffn_gate, ffn_up, ffn_down;
        uint16_t* ring_k = nullptr;
        uint16_t* ring_v = nullptr;
    };

    struct DraftGraph {
        int B = 0;
        int n_emit = 0;
        cudaGraphExec_t exec = nullptr;
    };

    std::unique_ptr<GgufFile> gguf;
    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;
    std::vector<DraftGraph> draft_graphs;

    bool allocated = false;
    int device = 0;
    size_t reserve_vram_bytes = size_t(192) << 20;
    int n_layer = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = kHeadDim;
    int n_vocab = 0;
    int block_size = 16;
    int window = 2048;
    int ring_slots = 2064;
    int conv_kernel = 2;
    int conv_group = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    int mask_tok = 0;
    int max_tap_rows = 128;
    bool is_causal = false;
    float rms_eps = 1e-5f;
    double rope_theta = 500000.0;
    std::vector<int> target_layers;
    Budget bud{};

    // Validated tensor metadata cached from Phase 1 (validate_and_open) for Phase 2 (allocate_and_upload)
    const TensorInfo* t_fc = nullptr;
    const TensorInfo* t_enc_norm = nullptr;
    const TensorInfo* t_out_norm = nullptr;
    const TensorInfo* t_sel_h = nullptr;
    const TensorInfo* t_sel_p = nullptr;
    const TensorInfo* t_sel_s = nullptr;
    std::vector<LayerTensors> lts;
    size_t q4k_layers_bytes = 0;
    size_t conv_proj_bf16_bytes = 0;
    size_t conv_proj_q8_bytes = 0;
    size_t norms_bytes = 0;
    size_t max_stream_mat_bytes = 0;

    // Weights
    Mat fc;
    const uint8_t* fc_host_ptr = nullptr;   // used when bud.fc_staged == true
    size_t fc_row_bytes = 0;
    void* stream_slab_dev = nullptr;        // reusable weight slab when bud.stream_layers == true
    void* fc_strip_dev = nullptr;           // aliases stream_slab_dev when stream_layers, else dedicated
    float* fc_strip_out_dev = nullptr;

    float* enc_norm = nullptr;
    float* out_norm = nullptr;
    uint16_t* sel_hidden_bf16 = nullptr;
    const uint16_t* sel_pred_host = nullptr;   // mmapped BF16 [vocab, rank]
    const uint16_t* sel_succ_host = nullptr;   // mmapped BF16 [vocab, rank]
    std::vector<Layer> layers;

    // KV ring validity tags (shared across layers; written when layer 0 stores)
    int64_t* ring_tag = nullptr;
    int32_t epoch = 1;

    // Target bindings
    HostEmbedFn host_embed;
    const void* target_out_dev = nullptr;
    uint32_t target_out_type = 0;
    float target_out_scale = 1.0f;
    float* mask_embd_dev = nullptr;
    float* h_anchor_embd = nullptr;
    int64_t* d_draft_meta = nullptr;   // [2]: {anchor_pos, epoch}
    int64_t* h_draft_meta = nullptr;   // pinned [2]

    // Tap landing & scratch buffers
    float* taps_dev = nullptr;         // [max_tap_rows, n_taps * n_embd]
    float* taps_backup_dev = nullptr;  // [kMaxBlockSize, n_taps * n_embd]
    float* fc_out_dev = nullptr;       // [kMaxBlockSize, n_embd]
    float* h_blk_dev = nullptr;        // [kMaxBlockSize, n_embd]
    float* xn_dev = nullptr;           // [kMaxBlockSize, n_embd]
    float* xc_dev = nullptr;           // [kMaxBlockSize, n_embd]
    float* dyn_dev = nullptr;          // [kMaxBlockSize, 4 * (n_embd / conv_group)]
    float* q_dev = nullptr;            // [kMaxBlockSize, n_head * head_dim]
    float* k_dev = nullptr;            // [kMaxBlockSize, n_kv * head_dim]
    float* v_dev = nullptr;            // [kMaxBlockSize, n_kv * head_dim]
    float* att_dev = nullptr;          // [kMaxBlockSize, n_head * head_dim]
    float* ao_dev = nullptr;           // [kMaxBlockSize, n_embd]
    float* ffn_g_dev = nullptr;        // [kMaxBlockSize, n_ff]
    float* ffn_u_dev = nullptr;        // [kMaxBlockSize, n_ff]
    float* ffn_h_dev = nullptr;        // [kMaxBlockSize, n_ff]
    void* q8_scratch_dev = nullptr;    // [kMaxBlockSize, native_q8_1_bytes(max(n_taps*n_embd, n_ff))]
    float* gate_dev = nullptr;         // [kMaxDrafts, selector_rank]
    float* logits_slice_dev = nullptr; // [kHeadSliceRows, n_vocab]
    int32_t* topk_part_ids_dev = nullptr;   // [kHeadSliceRows, kTopKSplits * kTopK]
    float* topk_part_vals_dev = nullptr;    // [kHeadSliceRows, kTopKSplits * kTopK]
    int32_t* topk_ids_dev = nullptr;   // [kMaxDrafts, kTopK]
    float* topk_vals_dev = nullptr;    // [kMaxDrafts, kTopK]

    // Host readback buffers
    float* h_gate = nullptr;
    int32_t* h_topk_ids = nullptr;
    float* h_topk_vals = nullptr;

    ~Impl() { free_all(); }

    void free_all() {
        int prev_dev = -1;
        if (!dev_allocs.empty() || !draft_graphs.empty()) {
            (void) cudaGetDevice(&prev_dev);
            (void) cudaSetDevice(device);
        }
        for (DraftGraph& dg : draft_graphs) {
            if (dg.exec) (void) cudaGraphExecDestroy(dg.exec);
        }
        draft_graphs.clear();
        for (void* p : dev_allocs) {
            if (p) (void) cudaFree(p);
        }
        dev_allocs.clear();
        if (prev_dev >= 0 && prev_dev != device) (void) cudaSetDevice(prev_dev);
        for (void* p : host_allocs) {
            if (p) (void) cudaFreeHost(p);
        }
        host_allocs.clear();
        allocated = false;
    }

    void* dalloc(size_t bytes, const char* what) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        ck(cudaMalloc(&p, bytes), what);
        dev_allocs.push_back(p);
        return p;
    }

    void* halloc(size_t bytes, const char* what) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        ck(cudaHostAlloc(&p, bytes, cudaHostAllocDefault), what);
        host_allocs.push_back(p);
        return p;
    }

    const void* stage_mat(const Mat& m, void* stream) {
        if (m.dev) return m.dev;
        ck(cudaMemcpyAsync(stream_slab_dev, m.host_ptr, m.bytes, cudaMemcpyHostToDevice, cs(stream)),
           "stream weight h2d");
        return stream_slab_dev;
    }

    void mat_mul_q(const void* w, uint32_t w_type, const float* x, float* y, int n_in, int n_out, int ncols,
                   void* stream, bool x_already_q8 = false) {
        if (!x_already_q8) {
            kernels::native_quantize_q8_1(x, q8_scratch_dev, n_in * ncols, 1, stream);
        }
        if (wide_mmvq::enabled()) {
            if (wide_mmvq::run_fast((int) w_type, w, q8_scratch_dev, y, n_in, n_out, ncols, stream))
                return;
            if (wide_mmvq::run((int) w_type, w, q8_scratch_dev, y, n_in, n_out, ncols, stream))
                return;
        }
        const size_t tok_bytes = kernels::native_q8_1_bytes(n_in);
        for (int at = 0; at < ncols; at += 8) {
            const int m = std::min(8, ncols - at);
            kernels::native_mmvq((int) w_type, w,
                                 static_cast<const uint8_t*>(q8_scratch_dev) + (size_t) at * tok_bytes,
                                 y + (size_t) at * n_out, n_in, n_out, m, stream);
        }
    }

    void mat_mul_layer(const Mat& m, const float* x, float* y, int ncols, void* stream, bool x_already_q8 = false) {
        const void* w = stage_mat(m, stream);
        mat_mul_q(w, m.type, x, y, m.n_in, m.n_out, ncols, stream, x_already_q8);
    }

    void mat_mul_conv_proj(const Mat& m, const float* x, float* y, int ncols, void* stream) {
        const void* w = stage_mat(m, stream);
        if (m.type == kGgmlBF16) {
            gemv_bf16(static_cast<const uint16_t*>(w), x, y, m.n_in, m.n_out, m.n_out, ncols, stream);
        } else {
            mat_mul_q(w, m.type, x, y, m.n_in, m.n_out, ncols, stream, false);
        }
    }

    void run_fc(const float* taps_chunk, float* out, int ncols, void* stream) {
        const int n_in = fc.n_in;
        const int n_out = fc.n_out;
        kernels::native_quantize_q8_1(taps_chunk, q8_scratch_dev, n_in * ncols, 1, stream);
        if (!bud.fc_staged) {
            mat_mul_q(fc.dev, fc.type, taps_chunk, out, n_in, n_out, ncols, stream, true);
            return;
        }
        for (int row0 = 0; row0 < n_out; row0 += kFcStripRows) {
            const int m_rows = std::min(kFcStripRows, n_out - row0);
            const size_t strip_bytes = (size_t) m_rows * fc_row_bytes;
            ck(cudaMemcpyAsync(fc_strip_dev, fc_host_ptr + (size_t) row0 * fc_row_bytes, strip_bytes,
                               cudaMemcpyHostToDevice, cs(stream)),
               "fc strip h2d");
            mat_mul_q(fc_strip_dev, fc.type, taps_chunk, fc_strip_out_dev, n_in, m_rows, ncols, stream, true);
            glimmer_df2_scatter_strip_kernel<<<dim3((m_rows + 255) / 256, ncols), 256, 0, cs(stream)>>>(
                fc_strip_out_dev, out, m_rows, n_out, row0, ncols);
            ck_last("fc strip scatter");
        }
    }
};

GlimmerDFlash2::GlimmerDFlash2() = default;
GlimmerDFlash2::~GlimmerDFlash2() = default;

void GlimmerDFlash2::validate_and_open(const std::string& gguf_path, const TargetSpec& target) {
    auto imp = std::make_unique<Impl>();
    imp->device = target.device;
    imp->reserve_vram_bytes = target.reserve_vram_bytes;
    imp->max_tap_rows = std::max(kMaxBlockSize, target.max_tap_rows);

    imp->gguf = std::make_unique<GgufFile>(gguf_path);
    const GgufFile& g = *imp->gguf;

    const auto need_meta = [&](const std::string& key) -> const MetaValue& {
        const MetaValue* v = g.get(key);
        if (!v) throw std::runtime_error("Muse Glimmer DFlash-2: missing GGUF metadata key '" + key + "'");
        return *v;
    };
    const auto req_int = [&](const std::string& key) -> int {
        const MetaValue& v = need_meta(key);
        if (!v.is_num() || v.type == MetaType::F32 || v.type == MetaType::F64 || v.type == MetaType::BOOL)
            throw std::runtime_error("Muse Glimmer DFlash-2: metadata '" + key + "' is not an integer");
        return (int) (int64_t) v.u;
    };
    const auto req_flt = [&](const std::string& key) -> float {
        const MetaValue& v = need_meta(key);
        if (!v.is_num()) throw std::runtime_error("Muse Glimmer DFlash-2: metadata '" + key + "' is not numeric");
        return (float) v.num();
    };

    const MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "dflash") {
        throw std::runtime_error("Muse Glimmer DFlash-2: expected general.architecture='dflash', got '" +
                                 (arch ? arch->s : std::string("<missing>")) + "'");
    }

    imp->n_layer = req_int("dflash.block_count");
    imp->n_embd = req_int("dflash.embedding_length");
    imp->n_ff = req_int("dflash.feed_forward_length");
    imp->n_head = req_int("dflash.attention.head_count");
    imp->n_kv = req_int("dflash.attention.head_count_kv");
    imp->head_dim = req_int("dflash.attention.key_length");
    const int val_dim = req_int("dflash.attention.value_length");
    imp->window = req_int("dflash.attention.sliding_window");
    imp->block_size = req_int("dflash.block_size");
    imp->conv_kernel = req_int("dflash.conv_kernel_size");
    imp->conv_group = req_int("dflash.conv_group_size");
    imp->selector_rank = req_int("dflash.selector_rank");
    imp->selector_top_k = req_int("dflash.selector_top_k");
    imp->rms_eps = req_flt("dflash.attention.layer_norm_rms_epsilon");
    imp->rope_theta = (double) req_flt("dflash.rope.freq_base");
    if (const MetaValue* c = g.get("dflash.attention.causal")) imp->is_causal = (c->u != 0);

    // Strict compatibility checks against target Muse Glimmer geometry
    if (imp->n_layer < 1 || imp->n_layer > 32)
        throw std::runtime_error("Muse Glimmer DFlash-2: unsupported dflash.block_count=" + std::to_string(imp->n_layer));
    if (imp->n_embd != target.n_embd)
        throw std::runtime_error("Muse Glimmer DFlash-2: embedding_length mismatch (draft=" + std::to_string(imp->n_embd) +
                                 ", target=" + std::to_string(target.n_embd) + ")");
    if (imp->n_ff != target.n_ff)
        throw std::runtime_error("Muse Glimmer DFlash-2: feed_forward_length mismatch (draft=" + std::to_string(imp->n_ff) +
                                 ", target=" + std::to_string(target.n_ff) + ")");
    if (imp->head_dim != kHeadDim || val_dim != kHeadDim)
        throw std::runtime_error("Muse Glimmer DFlash-2: only head_dim=128 is supported");
    if (imp->n_head <= 0 || imp->n_kv <= 0 || (imp->n_head % imp->n_kv) != 0)
        throw std::runtime_error("Muse Glimmer DFlash-2: invalid head_count / head_count_kv");
    if (imp->block_size < 2 || imp->block_size > kMaxBlockSize)
        throw std::runtime_error("Muse Glimmer DFlash-2: unsupported block_size=" + std::to_string(imp->block_size));
    if (imp->conv_kernel != 2 || imp->conv_group <= 0 || (imp->n_embd % imp->conv_group) != 0)
        throw std::runtime_error("Muse Glimmer DFlash-2: unsupported conv_kernel/conv_group");
    if (imp->selector_rank != 256 || imp->selector_top_k != kTopK)
        throw std::runtime_error("Muse Glimmer DFlash-2: only selector_rank=256 and selector_top_k=16 are supported");
    if (imp->window <= 0 || !std::isfinite(imp->rms_eps) || imp->rms_eps <= 0.f || !std::isfinite(imp->rope_theta) ||
        imp->rope_theta <= 0.0)
        throw std::runtime_error("Muse Glimmer DFlash-2: invalid window / rms_eps / rope_theta");

    // Target feature tap layers
    const MetaValue& tl = need_meta("dflash.target_layers");
    if (tl.type != MetaType::ARRAY || tl.items.empty())
        throw std::runtime_error("Muse Glimmer DFlash-2: dflash.target_layers must be a non-empty array");
    for (const auto& it : tl.items) {
        const int lid = (int) (int64_t) it.u;
        if (lid < 0 || lid >= target.n_layer)
            throw std::runtime_error("Muse Glimmer DFlash-2: target layer " + std::to_string(lid) +
                                     " out of target range [0, " + std::to_string(target.n_layer) + ")");
        imp->target_layers.push_back(lid);
    }

    // Tokenizer pairing verification
    const MetaValue& toks = need_meta("tokenizer.ggml.tokens");
    if (toks.type != MetaType::ARRAY || (int) toks.count != target.n_vocab)
        throw std::runtime_error("Muse Glimmer DFlash-2: vocab size mismatch (draft=" + std::to_string(toks.count) +
                                 ", target=" + std::to_string(target.n_vocab) + ")");
    imp->n_vocab = target.n_vocab;
    imp->mask_tok = req_int("tokenizer.ggml.mask_token_id");
    if (imp->mask_tok < 0 || imp->mask_tok >= imp->n_vocab)
        throw std::runtime_error("Muse Glimmer DFlash-2: invalid mask_token_id=" + std::to_string(imp->mask_tok));
    if (target.bos_id >= 0 && g.get("tokenizer.ggml.bos_token_id") && req_int("tokenizer.ggml.bos_token_id") != target.bos_id)
        throw std::runtime_error("Muse Glimmer DFlash-2: BOS token ID mismatch with target model");
    if (target.eos_id >= 0 && g.get("tokenizer.ggml.eos_token_id") && req_int("tokenizer.ggml.eos_token_id") != target.eos_id)
        throw std::runtime_error("Muse Glimmer DFlash-2: EOS token ID mismatch with target model");
    if (target.eot_id >= 0 && g.get("tokenizer.ggml.eot_token_id") && req_int("tokenizer.ggml.eot_token_id") != target.eot_id)
        throw std::runtime_error("Muse Glimmer DFlash-2: EOT token ID mismatch with target model");

    // Verify sliding_window_pattern (all layers SWA)
    if (const MetaValue* swp = g.get("dflash.attention.sliding_window_pattern")) {
        if (swp->type != MetaType::ARRAY || (int) swp->items.size() != imp->n_layer)
            throw std::runtime_error("Muse Glimmer DFlash-2: sliding_window_pattern length mismatch");
        for (const auto& b : swp->items)
            if (b.u == 0)
                throw std::runtime_error("Muse Glimmer DFlash-2: prototype expects all drafter layers to use sliding_window");
    }

    // Validate required tensors & shapes before allocating any GPU memory
    const auto req_tensor = [&](const std::string& name, std::initializer_list<uint64_t> expect_shape,
                                uint32_t expect_type_or_any_q) -> const TensorInfo& {
        const TensorInfo* t = g.find(name);
        if (!t) throw std::runtime_error("Muse Glimmer DFlash-2: missing tensor '" + name + "'");
        if (t->shape.size() != expect_shape.size())
            throw std::runtime_error("Muse Glimmer DFlash-2: rank mismatch on '" + name + "'");
        size_t idx = 0;
        for (uint64_t d : expect_shape) {
            if (t->shape[idx++] != d)
                throw std::runtime_error("Muse Glimmer DFlash-2: shape mismatch on '" + name + "'");
        }
        if (expect_type_or_any_q == UINT32_MAX) {
            if (!kernels::native_mmvq_supported((int) t->type))
                throw std::runtime_error("Muse Glimmer DFlash-2: unsupported quantized type " +
                                         std::to_string(t->type) + " on '" + name + "'");
        } else if (t->type != expect_type_or_any_q) {
            throw std::runtime_error("Muse Glimmer DFlash-2: unexpected dtype " + std::to_string(t->type) +
                                     " on '" + name + "'");
        }
        const uint64_t bytes = tensor_payload_bytes(*t);
        const uint64_t payload = g.file_size() - g.data_start();
        if (bytes == 0 || t->offset > payload || bytes > payload - t->offset)
            throw std::runtime_error("Muse Glimmer DFlash-2: out-of-bounds payload on '" + name + "'");
        return *t;
    };

    const int n_taps = (int) imp->target_layers.size();
    const uint64_t H = (uint64_t) imp->n_embd;
    const uint64_t I = (uint64_t) imp->n_ff;
    const uint64_t Q_DIM = (uint64_t) imp->n_head * kHeadDim;
    const uint64_t KV_DIM = (uint64_t) imp->n_kv * kHeadDim;
    const uint64_t PROJ = (uint64_t) 4 * (imp->n_embd / imp->conv_group);

    imp->t_fc = &req_tensor("fc.weight", {(uint64_t) n_taps * H, H}, UINT32_MAX);
    imp->t_enc_norm = &req_tensor("enc.output_norm.weight", {H}, kGgmlF32);
    imp->t_out_norm = &req_tensor("output_norm.weight", {H}, kGgmlF32);
    imp->t_sel_h = &req_tensor("selector_hidden.weight", {H, (uint64_t) imp->selector_rank}, kGgmlBF16);
    imp->t_sel_p = &req_tensor("selector_predecessor.weight", {(uint64_t) imp->selector_rank, (uint64_t) imp->n_vocab}, kGgmlBF16);
    imp->t_sel_s = &req_tensor("selector_successor.weight", {(uint64_t) imp->selector_rank, (uint64_t) imp->n_vocab}, kGgmlBF16);

    imp->lts.resize((size_t) imp->n_layer);
    imp->q4k_layers_bytes = 0;
    imp->conv_proj_bf16_bytes = 0;
    imp->conv_proj_q8_bytes = 0;
    imp->norms_bytes = tensor_payload_bytes(*imp->t_enc_norm) + tensor_payload_bytes(*imp->t_out_norm) +
                       tensor_payload_bytes(*imp->t_sel_h);
    imp->max_stream_mat_bytes = 0;

    for (int il = 0; il < imp->n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        Impl::LayerTensors& lt = imp->lts[(size_t) il];
        lt.an = &req_tensor(p + "attn_norm.weight", {H}, kGgmlF32);
        lt.fn = &req_tensor(p + "ffn_norm.weight", {H}, kGgmlF32);
        lt.qn = &req_tensor(p + "attn_q_norm.weight", {(uint64_t) kHeadDim}, kGgmlF32);
        lt.kn = &req_tensor(p + "attn_k_norm.weight", {(uint64_t) kHeadDim}, kGgmlF32);
        lt.acb = &req_tensor(p + "attn_conv_base", {H, 2, 2}, kGgmlF32);
        lt.fcb = &req_tensor(p + "ffn_conv_base", {H, 2, 2}, kGgmlF32);
        lt.acp = &req_tensor(p + "attn_conv_proj.weight", {H, PROJ}, kGgmlBF16);
        lt.fcp = &req_tensor(p + "ffn_conv_proj.weight", {H, PROJ}, kGgmlBF16);
        lt.wq = &req_tensor(p + "attn_q.weight", {H, Q_DIM}, UINT32_MAX);
        lt.wk = &req_tensor(p + "attn_k.weight", {H, KV_DIM}, UINT32_MAX);
        lt.wv = &req_tensor(p + "attn_v.weight", {H, KV_DIM}, UINT32_MAX);
        lt.wo = &req_tensor(p + "attn_output.weight", {Q_DIM, H}, UINT32_MAX);
        lt.fg = &req_tensor(p + "ffn_gate.weight", {H, I}, UINT32_MAX);
        lt.fu = &req_tensor(p + "ffn_up.weight", {H, I}, UINT32_MAX);
        lt.fd = &req_tensor(p + "ffn_down.weight", {I, H}, UINT32_MAX);

        for (const TensorInfo* mt : {lt.wq, lt.wk, lt.wv, lt.wo, lt.fg, lt.fu, lt.fd}) {
            const size_t nb = tensor_payload_bytes(*mt);
            imp->q4k_layers_bytes += nb;
            imp->max_stream_mat_bytes = std::max(imp->max_stream_mat_bytes, nb);
        }
        for (const TensorInfo* ct : {lt.acp, lt.fcp}) {
            const size_t nb = tensor_payload_bytes(*ct);
            imp->conv_proj_bf16_bytes += nb;
            imp->max_stream_mat_bytes = std::max(imp->max_stream_mat_bytes, nb);
        }
        imp->conv_proj_q8_bytes += 2 * (size_t) PROJ * (size_t) (H / 32) * sizeof(BlockQ80);
        imp->norms_bytes += tensor_payload_bytes(*lt.an) + tensor_payload_bytes(*lt.fn) +
                            tensor_payload_bytes(*lt.qn) + tensor_payload_bytes(*lt.kn) +
                            tensor_payload_bytes(*lt.acb) + tensor_payload_bytes(*lt.fcb);
    }

    impl_ = std::move(imp);
}

void GlimmerDFlash2::allocate_and_upload() {
    if (!impl_) throw std::logic_error("GlimmerDFlash2::allocate_and_upload before validate_and_open");
    Impl& m = *impl_;
    if (m.allocated) return;
    ck(cudaSetDevice(m.device), "cudaSetDevice");
    if (wide_mmvq::enabled()) wide_mmvq::warm();

    const GgufFile& g = *m.gguf;
    const int n_taps = (int) m.target_layers.size();
    const uint64_t H = (uint64_t) m.n_embd;
    const uint64_t I = (uint64_t) m.n_ff;
    const uint64_t Q_DIM = (uint64_t) m.n_head * kHeadDim;
    const uint64_t KV_DIM = (uint64_t) m.n_kv * kHeadDim;
    const uint64_t PROJ = (uint64_t) 4 * (m.n_embd / m.conv_group);

    // =========================================================================
    // VRAM Budgeting & Clean Insufficient-Memory Rejection
    // =========================================================================
    m.ring_slots = m.window + kRingSlack;

    const size_t fc_bytes = tensor_payload_bytes(*m.t_fc);
    m.fc_row_bytes = fc_bytes / (size_t) H;
    const size_t fc_strip_w_bytes = (size_t) kFcStripRows * m.fc_row_bytes;
    const size_t fc_strip_out_bytes = (size_t) kMaxBlockSize * kFcStripRows * sizeof(float);
    const size_t fc_stage_bytes = fc_strip_w_bytes + fc_strip_out_bytes;
    const size_t stream_slab_bytes = std::max(m.max_stream_mat_bytes, fc_strip_w_bytes);
    const size_t kv_ring_bytes = (size_t) m.n_layer * 2 * (size_t) m.ring_slots * (size_t) KV_DIM * sizeof(uint16_t) +
                                 (size_t) m.ring_slots * sizeof(int64_t);
    const size_t taps_bytes = (size_t) (m.max_tap_rows + kMaxBlockSize) * (size_t) n_taps * (size_t) H * sizeof(float);
    const int q8_max_in = std::max(n_taps * m.n_embd, m.n_ff);
    const size_t scratch_bytes =
        (size_t) kMaxBlockSize * (size_t) (5 * H + PROJ + Q_DIM + 2 * KV_DIM + Q_DIM + 3 * I) * sizeof(float) +
        (size_t) H * sizeof(float) +
        (size_t) kMaxBlockSize * kernels::native_q8_1_bytes(q8_max_in) +
        (size_t) kMaxDrafts * (size_t) m.selector_rank * sizeof(float) +
        (size_t) kHeadSliceRows * (size_t) m.n_vocab * sizeof(float) +
        (size_t) kHeadSliceRows * kTopKSplits * kTopK * (sizeof(int32_t) + sizeof(float)) +
        (size_t) kMaxDrafts * kTopK * (sizeof(int32_t) + sizeof(float)) +
        2 * sizeof(int64_t);

    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    size_t avail_b = free_b;
    if (const char* cap_env = std::getenv("STRATA_POLY_GLIMMER_DF2_MAX_VRAM_MIB"); cap_env && *cap_env) {
        const long long cap_mib = std::atoll(cap_env);
        if (cap_mib >= 0) avail_b = std::min(avail_b, (size_t) cap_mib << 20);
    }

    const auto env_on = [](const char* k) {
        const char* v = std::getenv(k);
        return v && v[0] == '1';
    };
    const auto env_opt = [](const char* k, bool def) {
        const char* v = std::getenv(k);
        if (!v || !*v) return def;
        return v[0] != '0';
    };
    const bool stream_layers = env_on("STRATA_POLY_GLIMMER_DF2_STREAM_LAYERS");
    // In resident mode default conv_proj to Q8_0 (halves VRAM and uses wide_mmvq Tensor Cores at B=16).
    // Set STRATA_POLY_GLIMMER_DF2_CONV_Q8=0 to keep BF16 gemv_bf16.
    bool conv_q8 = !stream_layers && env_opt("STRATA_POLY_GLIMMER_DF2_CONV_Q8", /*def=*/true);
    bool fc_staged = stream_layers || env_on("STRATA_POLY_GLIMMER_DF2_STAGE_FC");
    const size_t reserve_b = stream_layers ? std::min(m.reserve_vram_bytes, size_t(128) << 20) : m.reserve_vram_bytes;

    size_t need_b = 0;
    if (stream_layers) {
        need_b = stream_slab_bytes + fc_strip_out_bytes + m.norms_bytes + kv_ring_bytes + taps_bytes + scratch_bytes;
    } else {
        const auto total_for = [&](bool cq8, bool fcs) -> size_t {
            return m.q4k_layers_bytes + (fcs ? fc_stage_bytes : fc_bytes) +
                   (cq8 ? m.conv_proj_q8_bytes : m.conv_proj_bf16_bytes) +
                   m.norms_bytes + kv_ring_bytes + taps_bytes + scratch_bytes;
        };
        if (total_for(conv_q8, fc_staged) + reserve_b > avail_b) conv_q8 = true;
        if (total_for(conv_q8, fc_staged) + reserve_b > avail_b) fc_staged = true;
        need_b = total_for(conv_q8, fc_staged);
    }

    if (need_b + reserve_b > avail_b) {
        char msg[640];
        std::snprintf(
            msg, sizeof(msg),
            "Muse Glimmer DFlash-2: insufficient VRAM (dev=%d, mode=%s, need %.1f MiB + %.1f MiB reserve = %.1f MiB, "
            "available %.1f MiB of %.1f MiB total; weights=%.1f MiB, conv=%s %.1f MiB, fc=%s %.1f MiB, "
            "kv=%.1f MiB, taps=%.1f MiB, scratch=%.1f MiB%s)",
            m.device, stream_layers ? "stream-layers" : "resident",
            need_b / 1048576.0, reserve_b / 1048576.0, (need_b + reserve_b) / 1048576.0,
            avail_b / 1048576.0, total_b / 1048576.0,
            (stream_layers ? stream_slab_bytes : m.q4k_layers_bytes) / 1048576.0,
            stream_layers ? "stream-BF16" : (conv_q8 ? "Q8_0" : "BF16"),
            (stream_layers ? 0.0 : (conv_q8 ? m.conv_proj_q8_bytes : m.conv_proj_bf16_bytes)) / 1048576.0,
            fc_staged ? "staged" : "gpu",
            (stream_layers ? fc_strip_out_bytes : (fc_staged ? fc_stage_bytes : fc_bytes)) / 1048576.0,
            kv_ring_bytes / 1048576.0, taps_bytes / 1048576.0, scratch_bytes / 1048576.0,
            stream_layers ? "" : "; set STRATA_POLY_GLIMMER_DF2_STREAM_LAYERS=1 for 16 GiB streaming mode (~144 MiB VRAM)");
        throw std::runtime_error(msg);
    }

    try {
        m.bud.q4k_layers_bytes = stream_layers ? 0 : m.q4k_layers_bytes;
        m.bud.fc_gpu_bytes = stream_layers ? fc_strip_out_bytes : (fc_staged ? fc_stage_bytes : fc_bytes);
        m.bud.conv_proj_gpu_bytes = stream_layers ? 0 : (conv_q8 ? m.conv_proj_q8_bytes : m.conv_proj_bf16_bytes);
        m.bud.stream_slab_bytes = stream_layers ? stream_slab_bytes : 0;
        m.bud.norms_and_misc_bytes = m.norms_bytes;
        m.bud.kv_ring_bytes = kv_ring_bytes;
        m.bud.taps_bytes = taps_bytes;
        m.bud.scratch_bytes = scratch_bytes;
        m.bud.total_gpu_bytes = need_b;
        m.bud.host_selector_bytes = tensor_payload_bytes(*m.t_sel_p) + tensor_payload_bytes(*m.t_sel_s);
        m.bud.host_streamed_bytes = stream_layers ? (m.q4k_layers_bytes + m.conv_proj_bf16_bytes + fc_bytes)
                                                  : (fc_staged ? fc_bytes : 0);
        m.bud.free_vram_before = free_b;
        m.bud.conv_q8 = conv_q8;
        m.bud.fc_staged = fc_staged;
        m.bud.stream_layers = stream_layers;

        // Exact BF16 selector codebooks always stay mmapped on host -> 0 MiB VRAM
        m.sel_pred_host = reinterpret_cast<const uint16_t*>(g.tensor_data(*m.t_sel_p));
        m.sel_succ_host = reinterpret_cast<const uint16_t*>(g.tensor_data(*m.t_sel_s));

        const auto upload_raw = [&](const TensorInfo& t, const char* what) -> void* {
            const size_t nb = tensor_payload_bytes(t);
            void* p = m.dalloc(nb, what);
            ck(cudaMemcpy(p, g.tensor_data(t), nb, cudaMemcpyHostToDevice), what);
            return p;
        };
        const auto bind_or_upload_mat = [&](const TensorInfo& t, int nin, int nout, const char* what) -> Impl::Mat {
            Impl::Mat mat;
            mat.type = t.type;
            mat.n_in = nin;
            mat.n_out = nout;
            mat.bytes = tensor_payload_bytes(t);
            if (stream_layers) {
                mat.host_ptr = g.tensor_data(t);
            } else {
                mat.dev = upload_raw(t, what);
            }
            return mat;
        };

        if (stream_layers) {
            m.stream_slab_dev = m.dalloc(stream_slab_bytes, "df2 stream slab");
        }

        m.fc.type = m.t_fc->type;
        m.fc.n_in = n_taps * m.n_embd;
        m.fc.n_out = m.n_embd;
        m.fc.bytes = fc_bytes;
        if (fc_staged) {
            m.fc_host_ptr = g.tensor_data(*m.t_fc);
            m.fc_strip_dev = stream_layers ? m.stream_slab_dev : m.dalloc(fc_strip_w_bytes, "fc strip");
            m.fc_strip_out_dev = static_cast<float*>(m.dalloc(fc_strip_out_bytes, "fc strip out"));
        } else {
            m.fc.dev = upload_raw(*m.t_fc, "fc.weight");
        }

        m.enc_norm = static_cast<float*>(upload_raw(*m.t_enc_norm, "enc.output_norm"));
        m.out_norm = static_cast<float*>(upload_raw(*m.t_out_norm, "output_norm"));
        m.sel_hidden_bf16 = static_cast<uint16_t*>(upload_raw(*m.t_sel_h, "selector_hidden"));

        uint16_t* tmp_conv_bf16 = nullptr;
        if (conv_q8) {
            ck(cudaMalloc(&tmp_conv_bf16, (size_t) PROJ * (size_t) H * sizeof(uint16_t)), "tmp conv bf16");
        }
        struct TmpFree {
            uint16_t* p;
            ~TmpFree() { if (p) (void) cudaFree(p); }
        } tmp_guard{tmp_conv_bf16};

        const auto bind_or_upload_conv = [&](const TensorInfo& t, const char* what) -> Impl::Mat {
            Impl::Mat mat;
            mat.n_in = m.n_embd;
            mat.n_out = (int) PROJ;
            if (stream_layers) {
                mat.type = kGgmlBF16;
                mat.bytes = tensor_payload_bytes(t);
                mat.host_ptr = g.tensor_data(t);
                return mat;
            }
            if (!conv_q8) {
                mat.type = kGgmlBF16;
                mat.bytes = tensor_payload_bytes(t);
                mat.dev = upload_raw(t, what);
                return mat;
            }
            const int64_t n_blocks = (int64_t) PROJ * (int64_t) (H / 32);
            mat.type = kGgmlQ8_0;
            mat.bytes = (size_t) n_blocks * sizeof(BlockQ80);
            mat.dev = m.dalloc(mat.bytes, what);
            ck(cudaMemcpy(tmp_conv_bf16, g.tensor_data(t), tensor_payload_bytes(t), cudaMemcpyHostToDevice), what);
            glimmer_df2_bf16_to_q8_0_kernel<<<(unsigned) ((n_blocks + 255) / 256), 256>>>(
                tmp_conv_bf16, static_cast<BlockQ80*>(mat.dev), n_blocks);
            ck_last("bf16_to_q8_0");
            ck(cudaDeviceSynchronize(), "bf16_to_q8_0 sync");
            return mat;
        };

        m.layers.resize((size_t) m.n_layer);
        for (int il = 0; il < m.n_layer; ++il) {
            const Impl::LayerTensors& lt = m.lts[(size_t) il];
            Impl::Layer& L = m.layers[(size_t) il];
            L.attn_norm = static_cast<float*>(upload_raw(*lt.an, "attn_norm"));
            L.ffn_norm = static_cast<float*>(upload_raw(*lt.fn, "ffn_norm"));
            L.q_norm = static_cast<float*>(upload_raw(*lt.qn, "attn_q_norm"));
            L.k_norm = static_cast<float*>(upload_raw(*lt.kn, "attn_k_norm"));
            L.attn_conv_base = static_cast<float*>(upload_raw(*lt.acb, "attn_conv_base"));
            L.ffn_conv_base = static_cast<float*>(upload_raw(*lt.fcb, "ffn_conv_base"));
            L.attn_conv_proj = bind_or_upload_conv(*lt.acp, "attn_conv_proj");
            L.ffn_conv_proj = bind_or_upload_conv(*lt.fcp, "ffn_conv_proj");
            L.wq = bind_or_upload_mat(*lt.wq, m.n_embd, (int) Q_DIM, "attn_q");
            L.wk = bind_or_upload_mat(*lt.wk, m.n_embd, (int) KV_DIM, "attn_k");
            L.wv = bind_or_upload_mat(*lt.wv, m.n_embd, (int) KV_DIM, "attn_v");
            L.wo = bind_or_upload_mat(*lt.wo, (int) Q_DIM, m.n_embd, "attn_output");
            L.ffn_gate = bind_or_upload_mat(*lt.fg, m.n_embd, m.n_ff, "ffn_gate");
            L.ffn_up = bind_or_upload_mat(*lt.fu, m.n_embd, m.n_ff, "ffn_up");
            L.ffn_down = bind_or_upload_mat(*lt.fd, m.n_ff, m.n_embd, "ffn_down");
            L.ring_k = static_cast<uint16_t*>(m.dalloc((size_t) m.ring_slots * (size_t) KV_DIM * sizeof(uint16_t), "df2 ring_k"));
            L.ring_v = static_cast<uint16_t*>(m.dalloc((size_t) m.ring_slots * (size_t) KV_DIM * sizeof(uint16_t), "df2 ring_v"));
        }

        m.ring_tag = static_cast<int64_t*>(m.dalloc((size_t) m.ring_slots * sizeof(int64_t), "df2 ring_tag"));
        ck(cudaMemset(m.ring_tag, 0, (size_t) m.ring_slots * sizeof(int64_t)), "df2 ring_tag zero");

        // Tap landing, backup, & scratch buffers
        m.taps_dev = static_cast<float*>(m.dalloc((size_t) m.max_tap_rows * (size_t) n_taps * (size_t) H * sizeof(float), "df2 taps"));
        m.taps_backup_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) n_taps * (size_t) H * sizeof(float), "df2 taps_bak"));
        m.fc_out_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) H * sizeof(float), "df2 fc_out"));
        m.h_blk_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) H * sizeof(float), "df2 h_blk"));
        m.xn_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) H * sizeof(float), "df2 xn"));
        m.xc_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) H * sizeof(float), "df2 xc"));
        m.ao_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) H * sizeof(float), "df2 ao"));
        m.dyn_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) PROJ * sizeof(float), "df2 dyn"));
        m.q_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) Q_DIM * sizeof(float), "df2 q"));
        m.k_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) KV_DIM * sizeof(float), "df2 k"));
        m.v_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) KV_DIM * sizeof(float), "df2 v"));
        m.att_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) Q_DIM * sizeof(float), "df2 att"));
        m.ffn_g_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) I * sizeof(float), "df2 ffn_g"));
        m.ffn_u_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) I * sizeof(float), "df2 ffn_u"));
        m.ffn_h_dev = static_cast<float*>(m.dalloc((size_t) kMaxBlockSize * (size_t) I * sizeof(float), "df2 ffn_h"));
        m.mask_embd_dev = static_cast<float*>(m.dalloc((size_t) H * sizeof(float), "df2 mask_embd"));
        m.d_draft_meta = static_cast<int64_t*>(m.dalloc(2 * sizeof(int64_t), "df2 draft_meta"));
        m.q8_scratch_dev = m.dalloc((size_t) kMaxBlockSize * kernels::native_q8_1_bytes(q8_max_in), "df2 q8");
        m.gate_dev = static_cast<float*>(m.dalloc((size_t) kMaxDrafts * (size_t) m.selector_rank * sizeof(float), "df2 gate"));
        m.logits_slice_dev = static_cast<float*>(m.dalloc((size_t) kHeadSliceRows * (size_t) m.n_vocab * sizeof(float), "df2 logits"));
        m.topk_part_ids_dev = static_cast<int32_t*>(m.dalloc((size_t) kHeadSliceRows * kTopKSplits * kTopK * sizeof(int32_t), "df2 topk_part_ids"));
        m.topk_part_vals_dev = static_cast<float*>(m.dalloc((size_t) kHeadSliceRows * kTopKSplits * kTopK * sizeof(float), "df2 topk_part_vals"));
        m.topk_ids_dev = static_cast<int32_t*>(m.dalloc((size_t) kMaxDrafts * kTopK * sizeof(int32_t), "df2 topk_ids"));
        m.topk_vals_dev = static_cast<float*>(m.dalloc((size_t) kMaxDrafts * kTopK * sizeof(float), "df2 topk_vals"));

        m.h_anchor_embd = static_cast<float*>(m.halloc((size_t) H * sizeof(float), "df2 h_anchor"));
        m.h_draft_meta = static_cast<int64_t*>(m.halloc(2 * sizeof(int64_t), "df2 h_draft_meta"));
        m.h_gate = static_cast<float*>(m.halloc((size_t) kMaxDrafts * (size_t) m.selector_rank * sizeof(float), "df2 h_gate"));
        m.h_topk_ids = static_cast<int32_t*>(m.halloc((size_t) kMaxDrafts * kTopK * sizeof(int32_t), "df2 h_topk_ids"));
        m.h_topk_vals = static_cast<float*>(m.halloc((size_t) kMaxDrafts * kTopK * sizeof(float), "df2 h_topk_vals"));
        m.allocated = true;
    } catch (...) {
        m.free_all();
        throw;
    }

    size_t free_after = 0, total_after = 0;
    ck(cudaMemGetInfo(&free_after, &total_after), "cudaMemGetInfo after");
    m.bud.free_vram_after = free_after;

    std::fprintf(
        stderr,
        "strata-poly: Muse Glimmer DFlash-2 loaded (dev=%d, %s, %d layers, block=%d, causal=%s, mask=%d, taps=[",
        m.device, stream_layers ? "16GiB-stream" : "resident", m.n_layer, m.block_size, m.is_causal ? "true" : "false", m.mask_tok);
    for (size_t i = 0; i < m.target_layers.size(); ++i)
        std::fprintf(stderr, "%s%d", i ? "," : "", m.target_layers[i]);
    std::fprintf(
        stderr,
        "]) | VRAM: %.1f MiB (slab/layers=%.1f, fc=%s %.1f, conv=%s %.1f, norms=%.1f, kv=%.1f, taps=%.1f, scratch=%.1f) "
        "| Host mmap selector=%.1f MiB streamed=%.1f MiB | Free VRAM: %.1f -> %.1f MiB\n",
        m.bud.total_gpu_bytes / 1048576.0,
        (stream_layers ? m.bud.stream_slab_bytes : m.bud.q4k_layers_bytes) / 1048576.0,
        fc_staged ? "staged" : "gpu", m.bud.fc_gpu_bytes / 1048576.0,
        stream_layers ? "stream-BF16" : (conv_q8 ? "Q8_0" : "BF16"), m.bud.conv_proj_gpu_bytes / 1048576.0,
        m.bud.norms_and_misc_bytes / 1048576.0, m.bud.kv_ring_bytes / 1048576.0,
        m.bud.taps_bytes / 1048576.0, m.bud.scratch_bytes / 1048576.0,
        m.bud.host_selector_bytes / 1048576.0, m.bud.host_streamed_bytes / 1048576.0,
        free_b / 1048576.0, free_after / 1048576.0);
}

void GlimmerDFlash2::load(const std::string& gguf_path, const TargetSpec& target) {
    validate_and_open(gguf_path, target);
    allocate_and_upload();
}

void GlimmerDFlash2::bind(HostEmbedFn host_embed, const void* target_output_dev, uint32_t target_output_type,
                          float target_output_scale, void* stream) {
    if (!impl_ || !impl_->allocated) throw std::logic_error("GlimmerDFlash2::bind before allocate_and_upload");
    if (!host_embed || !target_output_dev) throw std::invalid_argument("GlimmerDFlash2::bind: null target binding");
    impl_->host_embed = std::move(host_embed);
    impl_->target_out_dev = target_output_dev;
    impl_->target_out_type = target_output_type;
    impl_->target_out_scale = target_output_scale;

    // Pre-cache constant mask token embedding row on GPU once
    std::vector<float> mask_host((size_t) impl_->n_embd, 0.0f);
    impl_->host_embed(impl_->mask_tok, mask_host.data());
    ck(cudaMemcpyAsync(impl_->mask_embd_dev, mask_host.data(), (size_t) impl_->n_embd * sizeof(float),
                       cudaMemcpyHostToDevice, cs(stream)),
       "mask_embd upload");
    ck(cudaStreamSynchronize(cs(stream)), "mask_embd sync");
}

void GlimmerDFlash2::capture_tap(int slot, const float* r_dev, int n, void* stream) {
    if (!impl_ || !impl_->allocated || n <= 0) return;
    if (n > impl_->max_tap_rows)
        throw std::logic_error("GlimmerDFlash2::capture_tap: n exceeds max_tap_rows");
    const int n_taps = (int) impl_->target_layers.size();
    glimmer_df2_capture_tap_kernel<<<dim3((impl_->n_embd + 255) / 256, n), 256, 0, cs(stream)>>>(
        r_dev, impl_->taps_dev, impl_->n_embd, n_taps, slot, n);
    ck_last("capture_tap");
}

void GlimmerDFlash2::backup_taps(int rows, void* stream) {
    if (!impl_ || !impl_->allocated || rows <= 0) return;
    const int r = std::min(rows, kMaxBlockSize);
    const size_t bytes = (size_t) r * impl_->target_layers.size() * (size_t) impl_->n_embd * sizeof(float);
    ck(cudaMemcpyAsync(impl_->taps_backup_dev, impl_->taps_dev, bytes, cudaMemcpyDeviceToDevice, cs(stream)),
       "df2 backup_taps");
}

void GlimmerDFlash2::restore_taps(int rows, void* stream) {
    if (!impl_ || !impl_->allocated || rows <= 0) return;
    const int r = std::min(rows, kMaxBlockSize);
    const size_t bytes = (size_t) r * impl_->target_layers.size() * (size_t) impl_->n_embd * sizeof(float);
    ck(cudaMemcpyAsync(impl_->taps_dev, impl_->taps_backup_dev, bytes, cudaMemcpyDeviceToDevice, cs(stream)),
       "df2 restore_taps");
}

void GlimmerDFlash2::inject(int n, int64_t pos0, void* stream, const float* taps_override) {
    if (!impl_ || !impl_->allocated || n <= 0) return;
    const Clock::time_point t0 = Clock::now();
    Impl& m = *impl_;
    const int n_taps = (int) m.target_layers.size();
    const size_t tap_stride = (size_t) n_taps * (size_t) m.n_embd;
    const float* src = taps_override ? taps_override : m.taps_dev;

    for (int off = 0; off < n; off += kMaxBlockSize) {
        const int c = std::min(kMaxBlockSize, n - off);
        m.run_fc(src + (size_t) off * tap_stride, m.fc_out_dev, c, stream);
        rms_norm(m.fc_out_dev, m.enc_norm, m.xn_dev, m.n_embd, c, m.rms_eps, stream);
        kernels::native_quantize_q8_1(m.xn_dev, m.q8_scratch_dev, m.n_embd * c, 1, stream);

        for (int il = 0; il < m.n_layer; ++il) {
            const Impl::Layer& L = m.layers[(size_t) il];
            m.mat_mul_layer(L.wk, m.xn_dev, m.k_dev, c, stream, true);
            m.mat_mul_layer(L.wv, m.xn_dev, m.v_dev, c, stream, true);
            glimmer_df2_kv_store_kernel<<<dim3(m.n_kv, c), kHeadDim, 0, cs(stream)>>>(
                m.k_dev, m.v_dev, L.k_norm, L.ring_k, L.ring_v, (il == 0) ? m.ring_tag : nullptr,
                m.n_kv, m.ring_slots, pos0 + off, m.epoch, m.rms_eps, m.rope_theta);
            ck_last("kv_store");
        }
    }
    ms_inject += ms_since(t0);
}

int GlimmerDFlash2::draft(int32_t anchor_tok, int64_t anchor_pos, int n_want, int32_t* out_toks, float* out_probs,
                          void* stream) {
    if (!impl_ || !impl_->allocated || n_want <= 0) return 0;
    const Clock::time_point t0 = Clock::now();
    Impl& m = *impl_;

    // Always run full trained block_size (16) through the 5 transformer layers to preserve bidirectional attention;
    // opt-in diagnostic STRATA_POLY_GLIMMER_DF2_SHORT_BLOCK=1 shrinks internal block to demonstrate degradation.
    const bool short_diag = [] {
        const char* v = std::getenv("STRATA_POLY_GLIMMER_DF2_SHORT_BLOCK");
        return v && v[0] == '1';
    }();
    const int B = short_diag ? std::clamp(n_want + 1, 2, m.block_size) : m.block_size;
    const int n_cand = B - 1;
    const int n_emit = std::min(n_want, n_cand);

    // Prepare host inputs in fixed pinned memory (read by captured CUDA Graph or eager launches)
    m.host_embed(anchor_tok, m.h_anchor_embd);
    m.h_draft_meta[0] = anchor_pos;
    m.h_draft_meta[1] = (int64_t) m.epoch;

    const auto run_gpu = [&] {
        // 1. Input block embeddings + dynamic metadata: [anchor_tok, mask_tok * (B-1)]
        ck(cudaMemcpyAsync(m.h_blk_dev, m.h_anchor_embd, (size_t) m.n_embd * sizeof(float),
                           cudaMemcpyHostToDevice, cs(stream)),
           "anchor embd h2d");
        ck(cudaMemcpyAsync(m.d_draft_meta, m.h_draft_meta, 2 * sizeof(int64_t),
                           cudaMemcpyHostToDevice, cs(stream)),
           "draft meta h2d");
        glimmer_df2_fill_mask_kernel<<<dim3((m.n_embd + 255) / 256, B - 1), 256, 0, cs(stream)>>>(
            m.mask_embd_dev, m.h_blk_dev, m.n_embd, B);
        ck_last("fill_mask");

        // 2. Five DFlash-2 transformer layers with two-tap dynamic convolutions + non-causal SWA-2048 attention
        const dim3 conv_grid((m.n_embd + 255) / 256, B);
        const dim3 attn_grid((m.n_head + 3) / 4, B);
        const dim3 attn_block(32, 4);
        for (int il = 0; il < m.n_layer; ++il) {
            const Impl::Layer& L = m.layers[(size_t) il];

            // Attention block
            rms_norm(m.h_blk_dev, L.attn_norm, m.xn_dev, m.n_embd, B, m.rms_eps, stream);
            m.mat_mul_conv_proj(L.attn_conv_proj, m.xn_dev, m.dyn_dev, B, stream);
            glimmer_df2_conv_kernel<<<conv_grid, 256, 0, cs(stream)>>>(
                m.xn_dev, m.dyn_dev, L.attn_conv_base, m.xc_dev, m.n_embd, B, m.conv_group, 0, false);
            ck_last("attn_conv_in");

            kernels::native_quantize_q8_1(m.xc_dev, m.q8_scratch_dev, m.n_embd * B, 1, stream);
            m.mat_mul_layer(L.wq, m.xc_dev, m.q_dev, B, stream, true);
            m.mat_mul_layer(L.wk, m.xc_dev, m.k_dev, B, stream, true);
            m.mat_mul_layer(L.wv, m.xc_dev, m.v_dev, B, stream, true);

            glimmer_df2_qk_norm_rope_kernel<<<dim3(m.n_head + m.n_kv, B), kHeadDim, 0, cs(stream)>>>(
                m.q_dev, m.k_dev, L.q_norm, L.k_norm, m.n_head, m.n_kv, m.d_draft_meta, m.rms_eps, m.rope_theta);
            ck_last("qk_norm_rope");

            glimmer_df2_attn_kernel<<<attn_grid, attn_block, 0, cs(stream)>>>(
                m.q_dev, L.ring_k, L.ring_v, m.ring_tag, m.k_dev, m.v_dev, m.att_dev,
                m.n_head, m.n_kv, B, m.window, m.ring_slots, m.d_draft_meta, m.is_causal);
            ck_last("attn");

            m.mat_mul_layer(L.wo, m.att_dev, m.ao_dev, B, stream, false);
            glimmer_df2_conv_kernel<<<conv_grid, 256, 0, cs(stream)>>>(
                m.ao_dev, m.dyn_dev, L.attn_conv_base, m.h_blk_dev, m.n_embd, B, m.conv_group, 1, true);
            ck_last("attn_conv_out");

            // FFN block (SwiGLU + two-tap dynamic conv)
            rms_norm(m.h_blk_dev, L.ffn_norm, m.xn_dev, m.n_embd, B, m.rms_eps, stream);
            m.mat_mul_conv_proj(L.ffn_conv_proj, m.xn_dev, m.dyn_dev, B, stream);
            glimmer_df2_conv_kernel<<<conv_grid, 256, 0, cs(stream)>>>(
                m.xn_dev, m.dyn_dev, L.ffn_conv_base, m.xc_dev, m.n_embd, B, m.conv_group, 0, false);
            ck_last("ffn_conv_in");

            kernels::native_quantize_q8_1(m.xc_dev, m.q8_scratch_dev, m.n_embd * B, 1, stream);
            m.mat_mul_layer(L.ffn_gate, m.xc_dev, m.ffn_g_dev, B, stream, true);
            m.mat_mul_layer(L.ffn_up, m.xc_dev, m.ffn_u_dev, B, stream, true);
            swiglu_clamp(m.ffn_g_dev, m.ffn_u_dev, m.ffn_h_dev, B * m.n_ff, INFINITY, stream);
            m.mat_mul_layer(L.ffn_down, m.ffn_h_dev, m.ao_dev, B, stream, false);
            glimmer_df2_conv_kernel<<<conv_grid, 256, 0, cs(stream)>>>(
                m.ao_dev, m.dyn_dev, L.ffn_conv_base, m.h_blk_dev, m.n_embd, B, m.conv_group, 1, true);
            ck_last("ffn_conv_out");
        }

        // 3. Final RMS norm -> selector gate + sliced shared target LM head -> 2-pass parallel top-16
        rms_norm(m.h_blk_dev + (size_t) m.n_embd, m.out_norm, m.xn_dev, m.n_embd, n_emit, m.rms_eps, stream);
        const float* cand_h = m.xn_dev;
        gemv_bf16(m.sel_hidden_bf16, cand_h, m.gate_dev, m.n_embd, m.selector_rank, m.selector_rank, n_emit, stream);

        for (int off = 0; off < n_emit; off += kHeadSliceRows) {
            const int slice = std::min(kHeadSliceRows, n_emit - off);
            m.mat_mul_q(m.target_out_dev, m.target_out_type, cand_h + (size_t) off * m.n_embd,
                        m.logits_slice_dev, m.n_embd, m.n_vocab, slice, stream, false);
            if (m.target_out_scale != 1.0f) {
                axpy(m.logits_slice_dev, m.target_out_scale, m.logits_slice_dev, slice * m.n_vocab, false, stream);
            }
            glimmer_df2_topk_split_kernel<<<dim3(kTopKSplits, slice), 256, 0, cs(stream)>>>(
                m.logits_slice_dev, m.n_vocab, m.topk_part_ids_dev, m.topk_part_vals_dev);
            ck_last("topk_split");
            glimmer_df2_topk_merge_kernel<<<slice, 256, 0, cs(stream)>>>(
                m.topk_part_ids_dev, m.topk_part_vals_dev, m.n_vocab,
                m.topk_ids_dev + off * kTopK, m.topk_vals_dev + off * kTopK);
            ck_last("topk_merge");
        }

        ck(cudaMemcpyAsync(m.h_gate, m.gate_dev, (size_t) n_emit * m.selector_rank * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(stream)),
           "gate d2h");
        ck(cudaMemcpyAsync(m.h_topk_ids, m.topk_ids_dev, (size_t) n_emit * kTopK * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(stream)),
           "topk_ids d2h");
        ck(cudaMemcpyAsync(m.h_topk_vals, m.topk_vals_dev, (size_t) n_emit * kTopK * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(stream)),
           "topk_vals d2h");
    };

    const bool use_graph = !m.bud.stream_layers && [] {
        const char* v = std::getenv("STRATA_POLY_GLIMMER_DF2_GRAPH");
        return !(v && v[0] == '0');
    }();
    if (use_graph) {
        cudaGraphExec_t exec = nullptr;
        for (const Impl::DraftGraph& dg : m.draft_graphs) {
            if (dg.B == B && dg.n_emit == n_emit) {
                exec = dg.exec;
                break;
            }
        }
        if (!exec) {
            ck(cudaStreamSynchronize(cs(stream)), "df2 pre-capture sync");
            cudaGraph_t graph = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(cs(stream), cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                try {
                    run_gpu();
                    ce = cudaStreamEndCapture(cs(stream), &graph);
                } catch (...) {
                    cudaGraph_t discard = nullptr;
                    (void) cudaStreamEndCapture(cs(stream), &discard);
                    if (discard) (void) cudaGraphDestroy(discard);
                    throw;
                }
                if (ce == cudaSuccess && graph) {
                    ce = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    (void) cudaGraphDestroy(graph);
                    if (ce == cudaSuccess && exec) {
                        m.draft_graphs.push_back({B, n_emit, exec});
                    } else {
                        exec = nullptr;
                        (void) cudaGetLastError();
                    }
                } else {
                    if (graph) (void) cudaGraphDestroy(graph);
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        if (exec) {
            ck(cudaGraphLaunch(exec, cs(stream)), "df2 draft graph launch");
        } else {
            run_gpu();
        }
    } else {
        run_gpu();
    }
    ck(cudaStreamSynchronize(cs(stream)), "draft sync");

    // 4. Exact BF16 host-resident rank-256 bilinear path selector (0 MiB VRAM, < 0.15 ms)
    const int rank = m.selector_rank;
    float cond[256];
    int32_t prev = (anchor_tok >= 0 && anchor_tok < m.n_vocab) ? anchor_tok : 0;
    for (int i = 0; i < n_emit; ++i) {
        const uint16_t* pred_row = m.sel_pred_host + (size_t) prev * rank;
        const float* g_row = m.h_gate + (size_t) i * rank;
        for (int r = 0; r < rank; ++r) {
            cond[r] = bf16_to_f32_host(pred_row[r]) * g_row[r];
        }
        float scores[kTopK];
        float best_s = -INFINITY;
        int32_t best_tok = 0;
        for (int k = 0; k < kTopK; ++k) {
            const int32_t tok_id = m.h_topk_ids[i * kTopK + k];
            float dot = 0.0f;
            if (tok_id >= 0 && tok_id < m.n_vocab) {
                const uint16_t* succ_row = m.sel_succ_host + (size_t) tok_id * rank;
                for (int r = 0; r < rank; ++r) {
                    dot += bf16_to_f32_host(succ_row[r]) * cond[r];
                }
            }
            const float s = m.h_topk_vals[i * kTopK + k] + dot;
            scores[k] = s;
            if (k == 0 || s > best_s || (s == best_s && tok_id < best_tok)) {
                best_s = s;
                best_tok = tok_id;
            }
        }
        float z = 0.0f;
        for (int k = 0; k < kTopK; ++k) z += std::exp(scores[k] - best_s);
        out_toks[i] = best_tok;
        if (out_probs) out_probs[i] = (z > 0.0f && std::isfinite(z)) ? (1.0f / z) : 0.0f;
        prev = (best_tok >= 0 && best_tok < m.n_vocab) ? best_tok : 0;
    }

    ms_draft += ms_since(t0);
    ++draft_rounds;
    return n_emit;
}

void GlimmerDFlash2::reset() {
    if (!impl_ || !impl_->allocated) return;
    ++impl_->epoch;
    if (impl_->epoch <= 0) {
        impl_->epoch = 1;
        ck(cudaSetDevice(impl_->device), "df2 reset device");
        ck(cudaMemset(impl_->ring_tag, 0, (size_t) impl_->ring_slots * sizeof(int64_t)), "df2 ring_tag reset");
    }
}

bool GlimmerDFlash2::is_allocated() const { return impl_ && impl_->allocated; }
int GlimmerDFlash2::n_layer() const { return impl_ ? impl_->n_layer : 0; }
int GlimmerDFlash2::block_size() const { return impl_ ? impl_->block_size : 0; }
int GlimmerDFlash2::window() const { return impl_ ? impl_->window : 0; }
int GlimmerDFlash2::mask_token_id() const { return impl_ ? impl_->mask_tok : -1; }
int GlimmerDFlash2::max_tap_rows() const { return impl_ ? impl_->max_tap_rows : 0; }
bool GlimmerDFlash2::is_causal() const { return impl_ ? impl_->is_causal : false; }
const std::vector<int>& GlimmerDFlash2::target_layers() const {
    static const std::vector<int> kEmpty;
    return impl_ ? impl_->target_layers : kEmpty;
}
const GlimmerDFlash2::Budget& GlimmerDFlash2::budget() const {
    static const Budget kZero{};
    return impl_ ? impl_->bud : kZero;
}
float* GlimmerDFlash2::taps_dev() const { return impl_ ? impl_->taps_dev : nullptr; }

}  // namespace strata::poly
