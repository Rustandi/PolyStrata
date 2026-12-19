// src/poly/dflash_glimmer.hpp - Native CUDA DFlash-2 drafter for Meta's Muse Glimmer 1.5 30B INT4 GGUF.
//
// Loads Meta's official companion assistant GGUF (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, architecture "dflash")
// directly via strata::GgufFile with strict target-pairing validation, 16 GiB VRAM budgeting, native Q4_K projections,
// two-tap dynamic convolutions, non-causal SWA-2048 block-diffusion attention (block_size=16), shared target
// embeddings + LM head, exact BF16 host-resident bilinear path selector (saving 197.3 MiB VRAM), and optional
// 16 GiB single-slab tensor streaming mode (`STRATA_POLY_GLIMMER_DF2_STREAM_LAYERS=1`, ~143 MiB total VRAM).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::poly {

class GlimmerDFlash2 {
public:
    static constexpr int kMaxBlockSize = 16;
    static constexpr int kMaxDrafts = 15;
    static constexpr int kRingSlack = 16;
    static constexpr int kTopK = 16;

    struct TargetSpec {
        int n_layer = 0;
        int n_embd = 0;
        int n_ff = 0;
        int n_vocab = 0;
        int bos_id = -1;
        int eos_id = -1;
        int eot_id = -1;
        int max_tap_rows = 128;   ///< target prompt_batch / rows_ (sized for prefill tap capture)
        int device = 0;
        size_t reserve_vram_bytes = size_t(192) << 20;   ///< safety VRAM headroom left after load
    };

    struct Budget {
        size_t q4k_layers_bytes = 0;
        size_t fc_gpu_bytes = 0;
        size_t conv_proj_gpu_bytes = 0;
        size_t stream_slab_bytes = 0;
        size_t norms_and_misc_bytes = 0;
        size_t kv_ring_bytes = 0;
        size_t taps_bytes = 0;
        size_t scratch_bytes = 0;
        size_t total_gpu_bytes = 0;
        size_t host_selector_bytes = 0;
        size_t host_streamed_bytes = 0;
        size_t free_vram_before = 0;
        size_t free_vram_after = 0;
        bool conv_q8 = false;
        bool fc_staged = false;
        bool stream_layers = false;
    };

    using HostEmbedFn = std::function<void(int32_t token, float* out_host)>;

    GlimmerDFlash2();
    ~GlimmerDFlash2();
    GlimmerDFlash2(const GlimmerDFlash2&) = delete;
    GlimmerDFlash2& operator=(const GlimmerDFlash2&) = delete;

    /// Phase 1 (0 bytes VRAM): open GGUF and strictly validate metadata, target pairing, and all tensor shapes/types.
    /// Throws std::runtime_error on any incompatible or corrupt artifact.
    void validate_and_open(const std::string& gguf_path, const TargetSpec& target);

    /// Phase 2 (after base model VRAM allocations): check true remaining VRAM budget and allocate/upload GPU state.
    /// Throws std::runtime_error on insufficient VRAM, leaving zero leaked GPU allocations.
    void allocate_and_upload();

    /// Convenience one-shot load (calls validate_and_open + allocate_and_upload).
    void load(const std::string& gguf_path, const TargetSpec& target);

    /// Bind target host embedding callback (raw un-normalized token_embd) and shared GPU LM head (`output.weight`).
    void bind(HostEmbedFn host_embed, const void* target_output_dev, uint32_t target_output_type,
              float target_output_scale, void* stream);

    /// Capture one target layer's input residual `r_dev` ([n, n_embd] FP32) into `slot` of `taps_dev()`.
    void capture_tap(int slot, const float* r_dev, int n, void* stream);

    /// Backup / restore the first `rows` (<= kMaxBlockSize) of `taps_dev()` around keep() rollback replay.
    void backup_taps(int rows, void* stream);
    void restore_taps(int rows, void* stream);

    /// Ingest `n` captured rows from `taps_dev` (default: internal landing buffer) for positions `[pos0, pos0 + n)`.
    void inject(int n, int64_t pos0, void* stream, const float* taps_override = nullptr);

    /// Run DFlash-2 block diffusion from `anchor_tok` at `anchor_pos` and write up to `n_want` drafted tokens/probs.
    /// Returns number of drafted tokens written (<= min(n_want, block_size() - 1)).
    int draft(int32_t anchor_tok, int64_t anchor_pos, int n_want, int32_t* out_toks, float* out_probs, void* stream);

    /// Reset drafter KV ring (invalidates all prior context slots via epoch increment; O(1), no zeroing).
    void reset();

    bool is_allocated() const;
    int n_layer() const;
    int block_size() const;
    int window() const;
    int mask_token_id() const;
    int max_tap_rows() const;
    bool is_causal() const;
    const std::vector<int>& target_layers() const;
    const Budget& budget() const;
    float* taps_dev() const;

    // Diagnostics / timing
    double ms_inject = 0.0;
    double ms_draft = 0.0;
    int64_t draft_rounds = 0;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::poly
