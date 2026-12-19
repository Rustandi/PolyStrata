// Muse Glimmer 1.5 30B text decoder. The full and sliding-window KV caches,
// their snapshots and dense SwiGLU are shared with Flint.
#pragma once

#include "flint.hpp"

namespace strata::poly {

class MuseGlimmer final : public Flint {
public:
    // Even a short burst can lose Flint's sliding-window cache on partial acceptance.
    // Burst verification and replay also bypass the exact Q4_K path used by window().
    bool can_burst_window() const override { return false; }

protected:
    void load_geometry() override;
    void begin_pass() override;
    void load_layer(int il) override;
    void layer_head(Layer& L, int il, int n) override;
    void finish_logits(float* logits, int rows) override;
    bool batch_heads() const override { return false; }

private:
    struct Extra {
        Dev gate, post_attn, post_ffn;
    };
    std::vector<Extra> extra_;
    float logit_scale_ = 0.f, cap_ = 0.f;
};

}  // namespace strata::poly
