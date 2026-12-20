// Muse Glimmer 1.5 30B text decoder. The full and sliding-window KV caches,
// their snapshots and dense SwiGLU are shared with Flint.
// Supports opt-in native DFlash-2 speculative drafting (`--draft-model PATH`)
// on both single-GPU and dual-GPU (`--layer-split`) configurations.
#pragma once

#include "dflash_glimmer.hpp"
#include "flint.hpp"

#include <memory>
#include <vector>

namespace strata::poly {

class MuseGlimmer final : public Flint {
public:
    ~MuseGlimmer() override;

    // Even a short burst can lose Flint's sliding-window cache on partial acceptance.
    // Burst verification and replay also bypass the exact Q4_K path used by window().
    bool can_burst_window() const override { return false; }
    bool sees() const override { return true; }

    void set_prompt_end_hint(int64_t end_pos) override {
        df2_prompt_end_hint_ = end_pos;
        if (next_) next_->set_prompt_end_hint(end_pos);
    }

protected:
    bool own_blocks() const override { return df2_ != nullptr; }
    int carry_rows() const override { return df2_carry_count_; }
    float* carried(int i) override { return df2_carry_bufs_[(size_t) i]; }
    void load_geometry() override;
    void begin_pass() override;
    void load_layer(int il) override;
    void assign_scratch() override;
    void load_block_drafter() override;
    void on_loaded() override;
    void layer_head(Layer& L, int il, int n) override;
    void finish_logits(float* logits, int rows) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void on_eval_done(int64_t pos0, int n) override;
    void on_end_read() override;
    void on_keep_replay(bool active) override;
    void on_keep(int64_t pos0, int n) override;
    void on_reset() override;
    void guess_block(int32_t token) override;
    bool batch_heads() const override { return false; }

private:
    struct Extra {
        Dev gate, post_attn, post_ffn;
    };
    std::vector<Extra> extra_;
    float logit_scale_ = 0.f, cap_ = 0.f;

    // Opt-in native DFlash-2 speculative drafter (resident on last card when --draft-model is passed)
    std::unique_ptr<GlimmerDFlash2> df2_;
    std::vector<int> df2_tap_slot_;         // [n_layer], local tap slot on last card (-1 if not local tap)
    std::vector<int> df2_carry_slots_;      // tap slots carried from previous card onto last card
    std::vector<int> df2_carry_layer_idx_;  // [n_layer], carry buffer index on card 0 (-1 if not carried tap)
    std::vector<float*> df2_carry_bufs_;    // [df2_carry_count_] scratch buffers of [rows_, n_embd_]
    int df2_carry_count_ = 0;
    int64_t df2_prompt_end_hint_ = -1;
    bool df2_in_replay_ = false;
    int df2_replay_rows_ = 0;
};

}  // namespace strata::poly
