// The text graph of Muse Glimmer 1.5 30B GGUFs.
#include "muse_glimmer.hpp"

#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cmath>
#include <stdexcept>

namespace strata::poly {

void MuseGlimmer::load_geometry() {
    check_tu_abi("muse-glimmer");
    // The fast Q4_K MMA reduction changed a greedy pick on a copy prompt.
    exact_window_mmvq_ = true;
    // All blocks are dense. There are no expert counts or next-token blocks.
    n_layer_ = n_dense_ = shape_i("block_count");
    n_embd_ = shape_i("embedding_length");
    n_ff_ = shape_i("feed_forward_length");
    // Some GGUF writers omit the redundant vocabulary size and RoPE overrides.
    const TensorInfo* te = gg_->find("token_embd.weight");
    n_vocab_ = meta_in(*gg_, "vocab_size") ? shape_i("vocab_size")
                                           : te && te->shape.size() >= 2 ? (int) te->shape[1] : 0;
    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    window_ = shape_i("attention.sliding_window");
    const int rope_dim = meta_in(*gg_, "rope.dimension_count") ? shape_i("rope.dimension_count") : head_dim_;
    if (n_layer_ != 52 || n_embd_ != 6656 || n_ff_ != 19968 || n_vocab_ != 202048 ||
        n_head_ != 32 || n_kv_ != 2 || head_dim_ != 128 || shape_i("attention.value_length") != head_dim_ ||
        rope_dim != head_dim_ || window_ != 2048)
        throw std::runtime_error("unsupported Muse Glimmer geometry (expected 1.5 30B)");
    const MetaValue* pattern = meta_in(*gg_, "attention.sliding_window_pattern");
    if (!pattern || pattern->type != MetaType::ARRAY || pattern->items.size() != (size_t) n_layer_)
        throw std::runtime_error("Muse Glimmer needs a sliding_window_pattern entry for each layer");
    for (const auto& item : pattern->items)
        if (item.type != MetaType::BOOL) throw std::runtime_error("expected a boolean sliding_window_pattern");
    if (!gg_->find("output.weight")) throw std::runtime_error("Muse Glimmer requires output.weight");
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    const float base = shape_f(meta_in(*gg_, "rope.freq_base_swa") ? "rope.freq_base_swa" : "rope.freq_base");
    logit_scale_ = shape_f("logit_scale");
    cap_ = shape_f("final_logit_softcapping");
    for (float f : {rms_eps_, base, logit_scale_, cap_})
        if (!std::isfinite(f) || f <= 0.f) throw std::runtime_error("invalid Muse Glimmer normalization or scale");
    theta_scale_ = std::pow(base, -2.f / (float) head_dim_);
    clamp_shexp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_exp_ = clamp_shexp_;
}

void MuseGlimmer::begin_pass() {
    Flint::begin_pass();
    extra_.assign(layers_.size(), Extra{});
}

void MuseGlimmer::load_layer(int il) {
    load_projections(il, false);
    Extra& E = extra_[(size_t) il];
    auto norm = [&](const char* name) { return upload(tensor(il, name), blk(il, name), n_embd_, 1, kF32); };
    E.gate = upload(tensor(il, "attn_gate.weight"), blk(il, "attn_gate.weight"), n_embd_,
                    n_head_ * head_dim_, kAnyMat);
    E.post_attn = norm("post_attention_norm.weight");
    E.post_ffn = norm("post_ffw_norm.weight");
}

void MuseGlimmer::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const Extra& E = extra_[(size_t) il];
    const int threads = sum_threads(n_embd_);
    const int width = n_head_ * head_dim_;
    constexpr float post_eps = 1e-8f;
    if (il == 0) {
        // The first residual is the unweighted RMS-normalized embedding.
        rms_norm(r_, nullptr, cur_, n_embd_, n, rms_eps_, st_);
        axpy(cur_, 1.f, r_, n * n_embd_, false, st_);
    }
    kernels::native_add_rms_norm_q8_1(r_, nullptr, fp(L.attn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    // The gate fits in cur_ (width <= n_embd_) until the attention is consumed.
    lin_pair(B.wq, E.gate, xn_, qraw_, cur_, n, xq_);
    lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
    // GGUF folds the QK scale into the per-head weights. Only local layers
    // rotate, pairing adjacent values (normal RoPE).
    rms_norm(qraw_, fp(B.q_norm), q_, head_dim_, n * n_head_, rms_eps_, st_);
    rms_norm(kraw_, fp(B.k_norm), k_, head_dim_, n * n_kv_, rms_eps_, st_);
    if (B.swa) {
        Rope rope;
        rope.theta_scale = theta_scale_;
        // A recorded launch reads pairs of cache and rotary positions.
        const long long* turns = recording_ ? at_ + 1 : nullptr;
        dsv4_rope(q_, q_, head_dim_, n_head_, 0, head_dim_, rope, turn(pos_), 1, n, false, 0.f, false, st_, turns);
        dsv4_rope(k_, k_, head_dim_, n_kv_, 0, head_dim_, rope, turn(pos_), 1, n, false, 0.f, false, st_, turns);
    }
    attend_cache(B, pos_, n);
    mul_sigmoid(att_, cur_, width, n, width, false, st_);
    lin(B.wo, att_, ao_, n);
    rms_norm(ao_, fp(E.post_attn), cur_, n_embd_, n, post_eps, st_);
    kernels::native_add_rms_norm_q8_1(r_, cur_, fp(L.ffn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    dense_ffn(B, il, n);
    rms_norm(fo_, fp(E.post_ffn), cur_, n_embd_, n, post_eps, st_);
    axpy(cur_, 1.f, r_, n * n_embd_, true, st_);
}

void MuseGlimmer::finish_logits(float* logits, int rows) {
    axpy(logits, logit_scale_, logits, rows * n_vocab_, false, st_);
    softcap(logits, (size_t) rows * n_vocab_, cap_, st_);
}

}  // namespace strata::poly
