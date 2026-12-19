// The text graph of Meta's Muse Glimmer 1.5 30B GGUFs, with opt-in native DFlash-2 drafting
// across single-GPU and dual-GPU (`--layer-split`) configurations.
#include "muse_glimmer.hpp"

#include "gguf_types.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {

MuseGlimmer::~MuseGlimmer() {
    if (df2_ && df2_->draft_rounds > 0) {
        const char* st = std::getenv("STRATA_POLY_GLIMMER_DF2_STATS");
        if (st && st[0] == '1') {
            std::fprintf(stderr,
                         "strata-poly: Muse Glimmer DFlash-2 stats: rounds=%lld inject_ms=%.1f draft_ms=%.1f "
                         "(%.2f ms/round)\n",
                         (long long) df2_->draft_rounds, df2_->ms_inject, df2_->ms_draft,
                         df2_->ms_draft / (double) df2_->draft_rounds);
        }
    }
}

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

void MuseGlimmer::assign_scratch() {
    Flint::assign_scratch();
    df2_carry_bufs_.assign((size_t) df2_carry_count_, nullptr);
    for (int i = 0; i < df2_carry_count_; ++i) {
        df2_carry_bufs_[(size_t) i] = fbuf((size_t) rows_ * (size_t) n_embd_);
    }
}

void MuseGlimmer::load_block_drafter() {
    df2_.reset();
    df2_tap_slot_.clear();
    df2_carry_slots_.clear();
    df2_carry_layer_idx_.clear();
    df2_carry_bufs_.clear();
    df2_carry_count_ = 0;

    if (opt_.draft_model.empty() || opt_.window <= 1 || dg_) return;
    const bool is_last = (hi_ == n_layer_);
    if (is_last && !opt_.draft) return;

    auto opt_tok = [&](const char* key) -> int {
        const MetaValue* v = gg_->get(key);
        return (v && v->is_num()) ? (int) (int64_t) v->u : -1;
    };

    GlimmerDFlash2::TargetSpec spec;
    spec.n_layer = n_layer_;
    spec.n_embd = n_embd_;
    spec.n_ff = n_ff_;
    spec.n_vocab = n_vocab_;
    spec.bos_id = opt_tok("tokenizer.ggml.bos_token_id");
    spec.eos_id = opt_tok("tokenizer.ggml.eos_token_id");
    spec.eot_id = opt_tok("tokenizer.ggml.eot_token_id");
    spec.max_tap_rows = std::max(GlimmerDFlash2::kMaxBlockSize, opt_.prompt_batch);
    spec.device = device_;

    // Phase 1: open and strictly validate metadata + target pairing + tensor layout (0 bytes VRAM).
    // Fails fast on incompatible/wrong draft models before allocating KV caches or scratch.
    auto d = std::make_unique<GlimmerDFlash2>();
    d->validate_and_open(opt_.draft_model, spec);

    const auto& taps = d->target_layers();
    if (!is_last) {
        // Card 0 of a 2-card --layer-split: capture taps belonging to [lo_, hi_) and forward them
        // via Engine::carry_out() -> Engine::carry_in() to the last card hosting DFlash-2.
        df2_carry_layer_idx_.assign((size_t) n_layer_, -1);
        int ci = 0;
        for (size_t s = 0; s < taps.size(); ++s) {
            const int lid = taps[s];
            if (lid < hi_) {
                if (lid >= lo_) df2_carry_layer_idx_[(size_t) lid] = ci;
                ++ci;
            }
        }
        df2_carry_count_ = ci;
        return;   // df2_ remains nullptr on Card 0 -> own_blocks() == false
    }

    // Last card (or single-GPU): host the DFlash-2 drafter, receive earlier-card taps via carry_in(),
    // and capture local taps [lo_, hi_) directly from r_.
    df2_tap_slot_.assign((size_t) n_layer_, -1);
    for (size_t s = 0; s < taps.size(); ++s) {
        const int lid = taps[s];
        if (lid < lo_) {
            df2_carry_slots_.push_back((int) s);
        } else if (lid < hi_) {
            df2_tap_slot_[(size_t) lid] = (int) s;
        }
    }
    df2_carry_count_ = (int) df2_carry_slots_.size();
    df2_ = std::move(d);
}

void MuseGlimmer::on_loaded() {
    if (!df2_) return;
    sync_st("glimmer dflash2 load sync");

    // Phase 2: check true post-KV/scratch free VRAM and upload drafter weights/buffers.
    // Throws cleanly with itemized VRAM budget on insufficient memory (zero leaked allocations).
    try {
        df2_->allocate_and_upload();
    } catch (...) {
        df2_.reset();
        df2_tap_slot_.clear();
        df2_carry_slots_.clear();
        throw;
    }

    const uint8_t* te = tok_embd_;
    const uint32_t tt = tok_type_;
    const size_t trow = tok_row_;
    const int ne = n_embd_;
    const int nv = n_vocab_;
    df2_->bind(
        [te, tt, trow, ne, nv](int32_t tok, float* out) {
            if (tok < 0 || tok >= nv || !te) {
                std::memset(out, 0, (size_t) ne * sizeof(float));
                return;
            }
            const uint8_t* src = te + (size_t) tok * trow;
            if (tt == kTypeF32) std::memcpy(out, src, (size_t) ne * sizeof(float));
            else type_to_floats(tt, src, out, ne);
        },
        output_.p, output_.type, /*target_output_scale=*/1.0f, st_);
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
    // Card 0 tap capture for dual-GPU DFlash-2: copy input residual into carried scratch buffer (CUDA-graph safe).
    if (hi_ < n_layer_ && il < (int) df2_carry_layer_idx_.size()) {
        const int ci = df2_carry_layer_idx_[(size_t) il];
        if (ci >= 0) axpy(r_, 1.f, df2_carry_bufs_[(size_t) ci], n * n_embd_, false, st_);
    }
    // Last card (or single-GPU) DFlash-2 tap landing: scatter carried taps at il == lo_ and capture local taps.
    if (df2_ && df2_->is_allocated() && !df2_in_replay_) {
        if (il == lo_ && df2_carry_count_ > 0) {
            for (int ci = 0; ci < df2_carry_count_; ++ci) {
                df2_->capture_tap(df2_carry_slots_[(size_t) ci], df2_carry_bufs_[(size_t) ci], n, st_);
            }
        }
        if (il < (int) df2_tap_slot_.size()) {
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0) df2_->capture_tap(slot, r_, n, st_);
        }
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

void MuseGlimmer::load_extra(const uint8_t* src, int64_t pos) {
    Flint::load_extra(src, pos);
    df2_prompt_end_hint_ = -1;
    if (df2_) df2_->reset();
}

void MuseGlimmer::on_eval_done(int64_t pos0, int n) {
    if (!df2_ || !df2_->is_allocated() || n <= 0) return;
    if (df2_prompt_end_hint_ > 0) {
        const int64_t keep_from = df2_prompt_end_hint_ - (int64_t) df2_->window();
        if (pos0 + n <= keep_from) return;   // outside DFlash-2 SWA-2048 ring window; evicted before decode
    }
    df2_->inject(n, pos0, st_);
    if (df2_prompt_end_hint_ > 0 && (pos0 + n) >= df2_prompt_end_hint_) {
        df2_prompt_end_hint_ = -1;
    }
}

void MuseGlimmer::on_end_read() {
    df2_prompt_end_hint_ = -1;
}

void MuseGlimmer::on_keep_replay(bool active) {
    if (!df2_ || !df2_->is_allocated()) return;
    if (active) {
        df2_in_replay_ = true;
        df2_replay_rows_ = std::min(win_, GlimmerDFlash2::kMaxBlockSize);
        df2_->backup_taps(df2_replay_rows_, st_);
    } else {
        df2_->restore_taps(df2_replay_rows_, st_);
        df2_in_replay_ = false;
        df2_replay_rows_ = 0;
    }
}

void MuseGlimmer::on_keep(int64_t pos0, int n) {
    df2_prompt_end_hint_ = -1;
    if (df2_ && df2_->is_allocated() && n > 0) {
        df2_->inject(n, pos0, st_);
    }
}

void MuseGlimmer::on_reset() {
    df2_prompt_end_hint_ = -1;
    if (df2_) df2_->reset();
}

void MuseGlimmer::guess_block(int32_t token) {
    df2_prompt_end_hint_ = -1;
    block_n_ = 0;
    if (!df2_ || !df2_->is_allocated()) return;
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
    if (room < 1) return;
    int32_t toks[GlimmerDFlash2::kMaxDrafts] = {};
    float probs[GlimmerDFlash2::kMaxDrafts] = {};
    const int n_want = std::min(room, GlimmerDFlash2::kMaxDrafts);
    const int got = df2_->draft(token, pos_, n_want, toks, probs, st_);
    for (int i = 0; i < got; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = got;
}

}  // namespace strata::poly
