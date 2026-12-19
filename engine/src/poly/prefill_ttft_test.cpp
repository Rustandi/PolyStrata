#include "engine.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

using strata::poly::Engine;
using strata::poly::Layer;
using strata::poly::Workers;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "prefill_ttft_test FAILED: %s\n", what);
        std::exit(1);
    }
}

class PrefillTestEngine final : public Engine {
public:
    PrefillTestEngine() {
        n_expert_ = 8;
        n_used_ = 4;
        n_moe_ = 1;
        cached_ = 2;
        layers_.resize(1);
        layers_[0].moe = true;
        layers_[0].slot.assign(8, nullptr);
        dummy_vram_.assign(2, 1);
        layers_[0].slot[0] = &dummy_vram_[0];
        layers_[0].slot[1] = &dummy_vram_[1];
    }

    void set_opts(float pbias, int pbias_max, float skip_w, float pf_skip_w, bool tail_renorm) {
        opt_.prefill_cache_bias = pbias;
        opt_.prefill_cache_bias_max = pbias_max;
        opt_.skip_weight = skip_w;
        opt_.prefill_skip_weight = pf_skip_w;
        opt_.tail_renorm = tail_renorm;
    }
    void set_all_cached(bool v) { cached_ = v ? n_expert_ : 2; }
    void set_block_pass(bool v) { block_pass_ = v; }
    void set_in_step(bool v) { in_step_ = v; }

    void set_prefill_prefetch(bool v) { opt_.prefill_prefetch = v; }
    void set_cache_bias_from_rank(int k) { opt_.cache_bias_from_rank = k; }
    void set_stage_ahead(int v) { opt_.stage_ahead = v; }
    void set_shared_ahead(bool v) { shared_ahead_ = v; }
    void set_host_pages_dropped(bool v) { host_pages_dropped_ = v; }
    void set_stage_uncached(bool v) { stage_uncached_ = v; }
    void set_kept(std::vector<uint8_t> v) { kept_ = std::move(v); }
    bool test_stage_expert_uncached(int il, size_t e) const noexcept { return stage_expert_uncached(il, e); }

    bool test_pbias_active(int n) const { return prefill_bias_active(n); }
    bool test_moe_rows_ahead(int n) const { return moe_rows_ahead(n); }
    bool test_read_cross_layer_prefetch(int all) const { return read_cross_layer_prefetch(all); }
    void call_prefetch_layer(int il) const { prefetch_layer_cold_experts(il); }
    static int test_adaptive_swap_trade_cap(int base_cap, std::optional<uint64_t> avail_bytes,
                                            uint64_t min_free_bytes, int in_flight = 0) noexcept {
        return adaptive_swap_trade_cap(base_cap, avail_bytes, min_free_bytes, in_flight);
    }
    float test_eff_skip(bool pb) const { return effective_prefill_skip_weight(pb); }
    int64_t test_prune(int n, int32_t* ids, float* w, float thresh = -1.f) const {
        return prune_prefill_tail_cold(layers_[0], 0, n, ids, w, thresh);
    }
    void test_route_pbias(const float* scores, float bias, int* ids, float* w) const {
        std::vector<float> tmp(2 * (size_t) n_expert_, 0.f);
        std::vector<float> bbuf((size_t) n_expert_, 0.f);
        route_prefill_cached(layers_[0], 0, scores, 0, bias, ids, w, tmp.data(), bbuf.data());
    }

#if defined(STRATA_GPU_METAL)
    static bool test_parse_stage_sort(const char* raw) { return parse_metal_stage_sort_env(raw); }
    static int test_parse_stagers(const char* raw) { return parse_metal_stagers_env(raw); }

    void test_stage_copy_parity() {
        Layer& L = layers_[0];
        const int ne = 16;
        n_expert_ = ne;
        L.slot.assign((size_t) ne, nullptr);
        L.gu_bytes = 64;
        L.u_bytes = 64;
        L.d_bytes = 96;
        L.gu_stride = 64;
        L.u_stride = 64;
        L.gu_step = 128;
        std::vector<uint8_t> g((size_t) ne * L.gu_bytes);
        std::vector<uint8_t> u((size_t) ne * L.u_bytes);
        std::vector<uint8_t> d((size_t) ne * L.d_bytes);
        for (size_t i = 0; i < g.size(); ++i) g[i] = (uint8_t) ((i * 7 + 3) & 0xFF);
        for (size_t i = 0; i < u.size(); ++i) u[i] = (uint8_t) ((i * 11 + 5) & 0xFF);
        for (size_t i = 0; i < d.size(); ++i) d[i] = (uint8_t) ((i * 13 + 9) & 0xFF);
        L.exp_gate = g.data();
        L.exp_up = u.data();
        L.exp_down = d.data();
        opt_.ram_experts_mib = -1;
        bounded_pinned_ = false;
        pool_.reset();

        const int32_t experts[] = {11, 2, 15, 0, 7, 4, 9, 1};
        const int m = 8;
        const size_t down_at = (size_t(m) * L.gu_step + 255) & ~size_t(255);
        const size_t total = down_at + (size_t) m * L.d_bytes + 4096;
        std::vector<uint8_t> dst_unsorted(total, 0xCC);
        std::vector<uint8_t> dst_sorted(total, 0xDD);
        std::vector<StageCopyItem> scratch;
        Workers w1(1), w4(4);

        metal_stage_sort_ = false;
        metal_stage_copy(L, 0, experts, m, dst_unsorted.data(), w1, scratch);

        metal_stage_sort_ = true;
        metal_stage_copy(L, 0, experts, m, dst_sorted.data(), w4, scratch);

        require(std::memcmp(dst_unsorted.data(), dst_sorted.data(), down_at + (size_t) m * L.d_bytes) == 0,
                "STRATA_METAL_STAGE_SORT=1 must produce bit-identical staged buffer");
        // Verify sorted scratch order is ascending by expert_id.
        for (size_t i = 1; i < scratch.size(); ++i)
            require(scratch[i - 1].expert <= scratch[i].expert, "stage_order not sorted ascending");
    }

#if defined(STRATA_HAS_METAL_SME)
    using Engine::SmePrefillEnv;
    static SmePrefillEnv test_parse_sme(const char* en, bool has_sme, const char* sh,
                                        const char* mr, const char* f32, const char* lng) {
        return parse_sme_prefill_env(en, has_sme, sh, mr, f32, lng);
    }
    bool test_sme_eligible(const SmePrefillEnv& cfg, int n, bool pb, bool ahead) const {
        return sme_prefill_eligible_for(cfg, n, pb, ahead, 8, 8, 8);   // Q8_0
    }
    int test_select_sme_cold_only() {
        Layer& L = layers_[0];
        n_expert_ = 32;
        L.slot.assign(32, nullptr);
        dummy_vram_.assign(4, 1);
        // Experts 0..3 are VRAM-hot; 4..7 are in L.ahead; 8..31 are disk-only cold.
        for (int e = 0; e < 4; ++e) L.slot[(size_t) e] = &dummy_vram_[(size_t) e];
        L.ahead = {4, 5, 6, 7};
        dummy_exp_.assign(64, 1);
        L.exp_gate = dummy_exp_.data();
        L.exp_up = dummy_exp_.data();
        L.exp_down = dummy_exp_.data();
        count_.assign(32, 10);
        SmePrefillEnv env = parse_sme_prefill_env(nullptr, true, "0.8", "4", nullptr, "1");
        const int rows = select_sme_prefill_experts(L, 0, env, 320, 4);
        for (int e = 0; e < 8; ++e)
            require(on_sme_[(size_t) e] == 0, "cold-only SME_LONG must never select VRAM-hot or L.ahead experts");
        // Disk-only cap: <= 16 experts and <= target_rows / 2 rows
        require((int) sme_experts_.size() <= 16, "cold-only SME_LONG must cap disk-only experts at 16");
        return rows;
    }
#endif
#endif

    static constexpr int kRingExperts = 32;

    void init_gpu_stream() {
        if (!st_) {
            cudaStream_t s = nullptr;
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("cudaStreamCreateWithFlags failed");
            st_ = s;
        }
    }

    Layer& layer_mut(int il) { return layers_[(size_t) il]; }

    void init_ring_test(size_t gu_bytes, size_t d_bytes, size_t stage_bytes, bool metal_ring) {
        if (!workers_) workers_ = std::make_unique<Workers>(2);
        n_expert_ = kRingExperts;
        cached_ = 0;
        for (Layer& L : layers_) {
            L.moe = true;
            L.slot.assign((size_t) kRingExperts, nullptr);
            L.gu_bytes = gu_bytes;
            L.u_bytes = gu_bytes;
            L.gu_stride = gu_bytes;
            L.u_stride = gu_bytes;
            L.gu_step = 2 * gu_bytes;
            L.d_bytes = d_bytes;
        }
        metal_stage_ring_ = metal_ring;
        stage_bytes_ = stage_bytes;
        ring_for_ = 0;
        ring_half_ = 0;
        ring_stride_ = 0;
        ring_seq_ = 0;
        ring_il_ = -1;
    }

    void set_stage_bytes(size_t b) { stage_bytes_ = b; }
    void set_metal_stage_ring(bool on) { metal_stage_ring_ = on; }
    void set_opt_stage_ring(bool on) { opt_.stage_ring = on; }
    void create_ring_events(bool with_up) {
        for (void** e : {&ev_free_, &ev_slot_free_[0], &ev_slot_free_[1], &ev_slot_ready_[0], &ev_slot_ready_[1]}) {
            if (!*e) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess)
                    throw std::runtime_error("cudaEventCreateWithFlags failed");
                *e = ev;
            }
        }
        if (with_up && !up_) {
            cudaStream_t u = nullptr;
            if (cudaStreamCreateWithFlags(&u, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("cudaStreamCreateWithFlags failed");
            up_ = u;
        }
    }
    void drop_slot_event(int idx) {
        if (ev_slot_free_[idx]) {
            cudaEventDestroy((cudaEvent_t) ev_slot_free_[idx]);
            ev_slot_free_[idx] = nullptr;
        }
    }
    bool call_ring_plan(int* half) { return ring_plan(half); }
    size_t get_ring_stride() const { return ring_stride_; }
    void call_plan_ahead(int il) { plan_ahead(layers_[(size_t) il], il); }
    void alloc_stage_buf() { stage_ = (uint8_t*) dmalloc(stage_bytes_ + 256 + strata::poly::kTail, "test stage"); }
    uint8_t* stage_ptr() const { return stage_; }
    void call_stage_ring(int il, const int32_t* ex, int m, unsigned slot) {
        ring_stage(layers_[(size_t) il], ex, m, st_, false, slot);
    }
    void call_stage_non_ring(int il, const int32_t* ex, int m) {
        ring_staging_ = false;
        stage(layers_[(size_t) il], ex, m, st_, false, 0);
    }
    void set_ring_il(int il) { ring_il_ = il; }
    int get_ring_il() const { return ring_il_; }
    bool is_ring_staging() const { return ring_staging_; }
    void* ev_slot_free(int slot) const { return ev_slot_free_[slot]; }
    void* ev_free() const { return ev_free_; }

    void* test_dmalloc(size_t bytes) { return dmalloc(bytes, "test"); }
    void test_h2d(void* dst, const void* src, size_t bytes) { h2d(dst, src, bytes); }
    void* stream() const { return st_; }

protected:
    void route(int, const float* scores, int32_t, int* ids, float* w, float*) const override {
        std::vector<int> ord((size_t) n_expert_);
        for (int i = 0; i < n_expert_; ++i) ord[(size_t) i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return scores[a] > scores[b]; });
        float mx = scores[ord[0]], sum = 0.f;
        for (int k = 0; k < n_used_; ++k) {
            ids[k] = ord[(size_t) k];
            w[k] = std::exp(scores[ids[k]] - mx);
            sum += w[k];
        }
        for (int k = 0; k < n_used_; ++k) w[k] /= sum;
    }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    std::vector<uint8_t> dummy_vram_;
    std::vector<uint8_t> dummy_exp_;
};

namespace {
void test_metal_stage_ring_plan_and_lifecycle() {
    using strata::poly::kTail;
    using strata::poly::pad;

    // 1. ring_plan() sizing & edge cases (0 / 1 / 2+ experts per half, resize, event/stream guards)
    {
        PrefillTestEngine eng;
        const size_t gu = 1024, d = 2048;   // step = 2048, one expert = 4096
        const size_t one_half_1 = pad(pad(2048) + 2048 + kTail);
        eng.init_ring_test(gu, d, 4096, /*metal_ring=*/true);

        // Pure CPU/logic checks (no GPU device required):
        // Without ring events -> ring_plan must return false while still computing half/stride sizing
        int half = -1;
        require(!eng.call_ring_plan(&half) && half == 0 && eng.get_ring_stride() == 0,
                "ring_plan must be false without ev_slot_free_ when buffer holds < 2 experts");
        eng.set_stage_bytes(2 * one_half_1);
        require(!eng.call_ring_plan(&half) && half == 1 && eng.get_ring_stride() == one_half_1,
                "ring_plan must compute half==1 and stride without events while returning false");
        eng.set_stage_bytes(10 * 4096);
        require(!eng.call_ring_plan(&half) && half >= 4,
                "ring_plan must recompute half>=4 after stage_bytes_ resize without events");

        // Event-backed ring_plan checks (always runs on Metal; guarded by has_gpu on non-Metal CI)
        bool has_gpu = true;
#if !defined(STRATA_GPU_METAL)
        int dev_count = 0;
        has_gpu = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0);
#endif
        if (has_gpu) {
            eng.create_ring_events(/*with_up=*/false);
            // stage_bytes_ = 4096 holds only 1 expert total -> half == 0 -> false
            eng.set_stage_bytes(4096);
            require(!eng.call_ring_plan(&half) && half == 0 && eng.get_ring_stride() == 0,
                    "ring_plan must fail when buffer holds < 2 experts");

            // stage_bytes_ = 2 * one_half_1 -> holds 1 expert per half; metal_stage_ring_ works even without up_
            eng.set_stage_bytes(2 * one_half_1);
            require(eng.call_ring_plan(&half) && half == 1, "ring_plan must succeed with half==1 on Metal without up_");
            require(eng.get_ring_stride() == one_half_1, "ring_stride_ must match padded 1-expert half");
            require(2 * eng.get_ring_stride() <= 2 * one_half_1 + 256 + kTail, "two halves must fit stage buffer");

            // Non-Metal (metal_stage_ring_ == false) without up_ must return false
            eng.set_metal_stage_ring(false);
            require(!eng.call_ring_plan(&half), "ring_plan without metal_stage_ring_ requires up_");
            eng.set_metal_stage_ring(true);
            require(eng.call_ring_plan(&half), "ring_plan with metal_stage_ring_ succeeds again");

            // Resize larger -> recomputes half >= 4
            eng.set_stage_bytes(10 * 4096);
            require(eng.call_ring_plan(&half) && half >= 4, "ring_plan must recompute after stage_bytes_ resize");
            require(2 * eng.get_ring_stride() <= 10 * 4096 + 256 + kTail, "resized two halves must fit stage buffer");

            // plan_ahead() must cap L.ahead to 2 * ring_half_ when metal_stage_ring_ is true (even if opt_.stage_ring is false)
            eng.set_opt_stage_ring(false);
            eng.call_plan_ahead(0);
            require(eng.layer_mut(0).ahead.size() == (size_t) (2 * half),
                    "plan_ahead must cap L.ahead to 2 * ring_half_ under metal_stage_ring_");

            // Dropping ev_slot_free_[1] must disable ring_plan()
            eng.drop_slot_event(1);
            require(!eng.call_ring_plan(&half), "ring_plan must require both ev_slot_free_[0] and [1]");
        }
    }

#if defined(STRATA_GPU_METAL)
    // 2. Metal UMA ping-pong ring lifecycle: 0 rounds, 1 round, 2 rounds, and 4 rounds with GPU consumer on st_
    {
        PrefillTestEngine eng;
        eng.init_gpu_stream();
        const size_t gu = 1024, d = 2048;   // step = 2048, down = 2048
        const size_t stage_bytes = 64 * 1024;
        eng.init_ring_test(gu, d, stage_bytes, /*metal_ring=*/true);
        eng.create_ring_events(/*with_up=*/true);
        int half = 0;
        require(eng.call_ring_plan(&half) && half >= 4, "Metal lifecycle test expects half >= 4");
        eng.alloc_stage_buf();
        const size_t stride = eng.get_ring_stride();

        // Synthetic mapped expert arrays with distinct deterministic byte patterns per expert
        constexpr int kE = PrefillTestEngine::kRingExperts;
        std::vector<uint8_t> exp_g((size_t) kE * gu);
        std::vector<uint8_t> exp_u((size_t) kE * gu);
        std::vector<uint8_t> exp_d((size_t) kE * d);
        for (int e = 0; e < kE; ++e) {
            std::memset(exp_g.data() + (size_t) e * gu, (uint8_t) (0x10 + (e & 0x3F)), gu);
            std::memset(exp_u.data() + (size_t) e * gu, (uint8_t) (0x50 + (e & 0x3F)), gu);
            std::memset(exp_d.data() + (size_t) e * d,  (uint8_t) (0x90 + (e & 0x3F)), d);
        }
        Layer& L = eng.layer_mut(0);
        L.exp_gate = exp_g.data();
        L.exp_up = exp_u.data();
        L.exp_down = exp_d.data();

        // Exception safety of Engine::ring_stage(): throwing inside stage() must unwind ring_staging_ -> false
        // via RAII and eagerly invalidate ring_il_ -> -1 without manual recovery.
        eng.set_ring_il(0);
        bool threw_bad_off = false;
        int32_t one_e = 0;
        try {
            eng.call_stage_ring(0, &one_e, 1, /*slot=*/2u);
        } catch (const std::logic_error&) {
            threw_bad_off = true;
        }
        require(threw_bad_off, "Metal ring_stage() must reject offset != 0 && offset != ring_stride_");
        require(!eng.is_ring_staging(), "ring_stage() exception must reset ring_staging_ via RAII");
        require(eng.get_ring_il() == -1, "ring_stage() must eagerly reset ring_il_ to -1 before stage()");

        // GPU consumer destination buffers (one per round) to verify GPU reads exact staged half without CPU overwrite race
        const int per_round = std::min(half, 3);
        const size_t round_bytes = pad((size_t) per_round * L.gu_step) + (size_t) per_round * d + kTail;
        require(round_bytes <= stride, "round_bytes fits in ring half");
        const int max_rounds = 4;
        std::vector<uint8_t*> d_out(max_rounds, nullptr);
        for (int r = 0; r < max_rounds; ++r) d_out[(size_t) r] = (uint8_t*) eng.test_dmalloc(round_bytes);

        auto verify_round_buf = [&](const uint8_t* got, const int32_t* ex, int m) {
            const size_t down_at = pad((size_t) m * L.gu_step);
            for (int j = 0; j < m; ++j) {
                const int e = ex[j];
                const uint8_t eg = (uint8_t) (0x10 + (e & 0x3F));
                const uint8_t eu = (uint8_t) (0x50 + (e & 0x3F));
                const uint8_t ed = (uint8_t) (0x90 + (e & 0x3F));
                for (size_t k = 0; k < gu; ++k) {
                    require(got[(size_t) j * L.gu_step + k] == eg, "staged gate byte mismatch");
                    require(got[(size_t) j * L.gu_step + gu + k] == eu, "staged up byte mismatch");
                }
                for (size_t k = 0; k < d; ++k)
                    require(got[down_at + (size_t) j * d + k] == ed, "staged down byte mismatch");
            }
            for (size_t k = 0; k < kTail; ++k)
                require(got[down_at + (size_t) m * d + k] == 0, "staged kTail must be zeroed");
        };

        // Transition test: non-ring stage -> GPU read -> record ev_slot_free_[0..1] -> ring rounds (0, 1, 2, 4 rounds)
        int32_t non_ring_ex[2] = {30, 31};
        eng.call_stage_non_ring(0, non_ring_ex, 2);
        const size_t nr_bytes = pad(2 * L.gu_step) + 2 * d + kTail;
        strata::poly::copy2(eng.stage_ptr(), d_out[0], (int) (nr_bytes / 4), nullptr, nullptr, 0, eng.stream());
        require(cudaEventRecord((cudaEvent_t) eng.ev_free(), (cudaStream_t) eng.stream()) == cudaSuccess, "record ev_free");
        require(cudaEventRecord((cudaEvent_t) eng.ev_slot_free(0), (cudaStream_t) eng.stream()) == cudaSuccess, "record slot0");
        require(cudaEventRecord((cudaEvent_t) eng.ev_slot_free(1), (cudaStream_t) eng.stream()) == cudaSuccess, "record slot1");

        unsigned ring_seq = 0;
        for (int n_rounds : {0, 1, 2, 4}) {
            std::vector<std::vector<int32_t>> round_ex((size_t) n_rounds);
            for (int r = 0; r < n_rounds; ++r) {
                const unsigned slot = (ring_seq + (unsigned) r) & 1u;
                for (int j = 0; j < per_round; ++j)
                    round_ex[(size_t) r].push_back((r * per_round + j + n_rounds * 7) % kE);
                eng.call_stage_ring(0, round_ex[(size_t) r].data(), per_round, slot);
                const uint8_t* sb = eng.stage_ptr() + (size_t) slot * stride;
                strata::poly::copy2(sb, d_out[(size_t) r], (int) (round_bytes / 4), nullptr, nullptr, 0, eng.stream());
                require(strata::gpu::metal::submit((strata::gpu::Stream) eng.stream()) == strata::gpu::kSuccess,
                        "metal submit round");
                require(cudaEventRecord((cudaEvent_t) eng.ev_slot_free((int) slot), (cudaStream_t) eng.stream()) ==
                            cudaSuccess,
                        "record ev_slot_free");
            }
            ring_seq += (unsigned) n_rounds;
            require(cudaStreamSynchronize((cudaStream_t) eng.stream()) == cudaSuccess, "sync rounds");
            if (n_rounds == 0) {
                // Non-ring read from prior step must be intact
                const uint8_t* nr_host = static_cast<const uint8_t*>(strata::gpu::host_view(d_out[0]));
                require(nr_host != nullptr, "host_view d_out[0]");
                verify_round_buf(nr_host, non_ring_ex, 2);
            }
            for (int r = 0; r < n_rounds; ++r) {
                const uint8_t* h = static_cast<const uint8_t*>(strata::gpu::host_view(d_out[(size_t) r]));
                require(h != nullptr, "host_view round output");
                verify_round_buf(h, round_ex[(size_t) r].data(), per_round);
            }
        }
    }
#endif

    std::printf("  [PASS] test_metal_stage_ring_plan_and_lifecycle\n");
}

#if defined(STRATA_GPU_METAL)
class MetalCoverBudgetTestEngine final : public Engine {
public:
    std::optional<uint64_t> mock_host = uint64_t(16) << 30;
    std::optional<uint64_t> mock_small_host;
    uint64_t mock_total_ram = uint64_t(16) << 30;
    size_t mock_non_cache_metal = 0;
    size_t mock_host_extra = 0;
    MetalVmStats mock_vm{0, 0, 0, 0, true, 1, 0};
    uint64_t mock_now_ms = 100000;
    unsigned resizes = 0;
    size_t last_resize_limit = 0;
    std::function<void(size_t)> on_resize;

    MetalCoverBudgetTestEngine() {
        opt_.metal_balanced = true;
        opt_.kv_grow = true;
        opt_.max_context = 16384;
        opt_.gpu_experts = false;
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("cudaStreamCreateWithFlags failed");
        st_ = s;
        layers_.resize(1);
        alloc_caches();
        cover(1);
    }

    void attach_mock_exp(size_t cache_bytes) {
        opt_.gpu_experts = true;
        n_moe_ = 1;
        n_expert_ = 2;
        cached_ = 1;
        if (!exp_) exp_ = static_cast<uint8_t*>(dmalloc(256, "test mock expert allocation"));
        metal_cache_bytes_ = cache_bytes;
        freeze_experts_ = false;
    }

    void grow(int64_t rows) { cover(rows); }
    int64_t covered() const { return kv_rows_; }
    size_t cache_bytes() const { return metal_cache_bytes_; }
    size_t test_small_ram_cap() const { return metal_small_ram_cap(); }
    std::optional<uint64_t> test_host_avail_for_budget(size_t small_cap) const {
        return metal_host_avail_for_budget(small_cap);
    }
    size_t test_host_headroom() { return metal_host_headroom(); }
    size_t test_compute_target(bool for_runtime_mind) {
        return metal_compute_target_cache_bytes(for_runtime_mind);
    }
    void set_pending_free(const strata::poly::MetalPendingFreeSnapshot& snap) { metal_pending_free_ = snap; }
    size_t pending_freed_bytes() const { return metal_pending_free_.freed_bytes; }

protected:
    MetalVmStats metal_vm_stats() const override { return mock_vm; }
    uint64_t metal_now_ms() const override { return mock_now_ms; }
    std::optional<uint64_t> metal_host_available() const override { return mock_host; }
    std::optional<uint64_t> metal_small_ram_host_avail() const override {
        return mock_small_host ? mock_small_host : mock_host;
    }
    uint64_t metal_host_total_bytes() const override { return mock_total_ram; }
    size_t metal_current_allocated_bytes() const override { return mock_non_cache_metal + metal_cache_bytes_; }
    size_t host_extra_bytes() const override { return mock_host_extra; }
    void metal_resize_cache(size_t limit) override {
        ++resizes;
        last_resize_limit = limit;
        if (limit != SIZE_MAX) metal_cache_bytes_ = limit;
        if (on_resize) on_resize(limit);
    }
    void alloc_caches() override { (void) kv_alloc(8, 1); }
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};
#endif

void test_metal_cover_budget_shrink() {
    constexpr size_t KiB = size_t(1) << 10;
    constexpr size_t MiB = size_t(1) << 20;

    // 1. Engine::compute_metal_cover_shrink_target() unit invariants (all platforms)
    // (a) room == 0 with existing overage (budget_target < held_bytes): clears overage + peak instead of only min_cut.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 200 * MiB, 256 * MiB, 3506 * MiB) == 3306 * MiB,
            "room==0 with overage must shrink to budget_target - peak (3306 MiB), not held - min_cut (3894 MiB)");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 200 * MiB, 512 * MiB, 3506 * MiB) == 3306 * MiB,
            "room==0 with overage must shrink to 3306 MiB even with 512 MiB min_cut");

    // (b) Normal case without overage (budget_target >= held_bytes): respects min_cut hysteresis.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 100 * MiB, 200 * MiB, 512 * MiB, 4150 * MiB) ==
                3638 * MiB,
            "normal case without overage must respect min_cut hysteresis");
    require(Engine::compute_metal_cover_shrink_target(400 * MiB, 16 * KiB, 80 * KiB, 0, 400 * MiB + 16 * KiB) ==
                (400 * MiB - 64 * KiB),
            "small cache with min_cut==0 cuts exact peak - room");

    // (c) peak >= budget_target (or delta_cut >= held_bytes) clamps cleanly to 0 without underflow.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 300 * MiB, 256 * MiB, 300 * MiB) == 0,
            "budget_target == peak must clamp cleanly to 0");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 300 * MiB, 256 * MiB, 150 * MiB) == 0,
            "peak > budget_target must clamp cleanly to 0 without underflow");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 300 * MiB, 256 * MiB, 0) == 0,
            "budget_target == 0 must clamp cleanly to 0");
    require(Engine::compute_metal_cover_shrink_target(128 * MiB, 0, 200 * MiB, 256 * MiB, 4000 * MiB) == 0,
            "delta_cut >= held_bytes must clamp cleanly to 0 without underflow");

    // (d) room >= peak returns held_bytes unchanged even if budget_target < held_bytes.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 200 * MiB, 200 * MiB, 512 * MiB, 1000 * MiB) ==
                4150 * MiB,
            "room == peak must return held_bytes unchanged");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 500 * MiB, 200 * MiB, 512 * MiB, 0) == 4150 * MiB,
            "room > peak must return held_bytes unchanged");

#if defined(STRATA_GPU_METAL)
    // 2. Engine::metal_host_avail_for_budget() pending-free credit in both headroom and target budget.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t small_cap = eng.test_small_ram_cap();
        require(small_cap != SIZE_MAX, "16 GiB must have finite small_cap");

        // Without pending free: small_cap != SIZE_MAX uses metal_small_ram_host_avail(), SIZE_MAX uses metal_host_available().
        eng.mock_host = 1200 * MiB;
        eng.mock_small_host = 2000 * MiB;
        eng.set_pending_free({});
        const auto no_pf_small = eng.test_host_avail_for_budget(small_cap);
        const auto no_pf_large = eng.test_host_avail_for_budget(SIZE_MAX);
        require(no_pf_small && *no_pf_small == 2000 * MiB, "small_cap without pending free uses small_ram_host_avail");
        require(no_pf_large && *no_pf_large == 1200 * MiB, "SIZE_MAX without pending free uses host_available");

        // With pending free (1024 MiB just freed, XNU host_statistics64 completely lagging):
        eng.mock_small_host.reset();
        const strata::poly::MetalVmSample stale_vm{7500 * MiB, 3500 * MiB, 1200 * MiB, 2000 * MiB, true, 2, 0};
        eng.mock_vm = stale_vm;
        eng.mock_host = 1200 * MiB; // below 1536 MiB 16 GiB host reserve
        eng.attach_mock_exp(2000 * MiB);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;

        // Before crediting pending free: headroom is 0 and target_cache_bytes is clamped below held (1664 MiB < 2000 MiB).
        require(eng.test_host_headroom() == 0, "stale 1200 MiB host without pending free must yield 0 headroom");
        require(eng.test_compute_target(/*for_runtime_mind=*/false) == (1200 + 2000 - 1536) * MiB,
                "stale 1200 MiB host without pending free clamps target to 1664 MiB");

        // After crediting 1024 MiB pending free: avail rises to 2224 MiB, headroom rises to 688 MiB,
        // and metal_compute_target_cache_bytes() credits the pending free instead of suppressing refill.
        const strata::poly::MetalPendingFreeSnapshot snap{1024 * MiB, 1200 * MiB, stale_vm};
        eng.set_pending_free(snap);
        const auto pf_avail = eng.test_host_avail_for_budget(small_cap);
        require(pf_avail && *pf_avail == 2224 * MiB,
                "pending free must credit full unreclaimed 1024 MiB against lagging XNU counters");
        require(eng.test_host_headroom() == (2224 - 1536) * MiB,
                "metal_host_headroom() must reflect pending-free credit");
        require(eng.test_compute_target(/*for_runtime_mind=*/false) ==
                    (2224 + 2000 - 1536) * MiB - strata::poly::kMetalRefillCushionBytes,
                "metal_compute_target_cache_bytes() must reflect pending-free credit");

        // Partial XNU reclaim (400 MiB reclaimed via wired drop + reclaimable rise): only remaining 624 MiB credited.
        eng.mock_vm.wired_bytes = 7100 * MiB;
        eng.mock_vm.reclaimable_bytes = 1600 * MiB;
        eng.mock_host = 1500 * MiB;
        const auto partial_avail = eng.test_host_avail_for_budget(small_cap);
        require(partial_avail && *partial_avail == 2224 * MiB,
                "partial XNU reclaim must not double-count reclaimed bytes");

        // Full XNU reclaim (>= 1024 MiB reclaimed): 0 extra credited.
        eng.mock_vm.wired_bytes = 6400 * MiB;
        eng.mock_vm.reclaimable_bytes = 2400 * MiB;
        eng.mock_host = 2300 * MiB;
        const auto full_avail = eng.test_host_avail_for_budget(small_cap);
        require(full_avail && *full_avail == 2400 * MiB,
                "full XNU reclaim must add 0 pending-free credit");
        eng.set_pending_free({});
    }

    // 3. Engine::metal_cover() end-to-end 16 GiB overage + complete XNU lag (no false KvFull).
    {
        MetalCoverBudgetTestEngine cov;
        cov.mock_total_ram = uint64_t(16) << 30;
        cov.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        cov.mock_host = 1500 * MiB; // < 1536 MiB reserve and deliberately stays stale across shrink (XNU lag)
        const size_t cap16 = cov.test_small_ram_cap();
        cov.attach_mock_exp(4150 * MiB);
        cov.mock_non_cache_metal = 3200 * MiB;
        // Set host_extra so non-cache total leaves budget_target = 3506 MiB (644 MiB overage above eff_small_cap).
        cov.mock_host_extra = cap16 - (3200 * MiB + 3506 * MiB);

        cov.grow(4097); // grows 4096 -> 8192 rows (peak = 64 KiB)
        require(cov.covered() == 8192, "16 GiB overage + XNU lag metal_cover() must grow KV without false KvFull");
        require(cov.resizes == 1 && cov.cache_bytes() == (3506 * MiB - 64 * KiB),
                "metal_cover() must shrink directly to budget_target - peak in 1 resize");
        require(cov.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_");
    }

    // 4. Engine::metal_cover() bounded retry loop handles residual deficit when 1st shrink leaves room < peak.
    {
        MetalCoverBudgetTestEngine retry;
        retry.mock_total_ram = uint64_t(16) << 30;
        retry.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        retry.mock_host = 1500 * MiB;
        const size_t cap16 = retry.test_small_ram_cap();
        retry.attach_mock_exp(4150 * MiB);
        retry.mock_non_cache_metal = 3200 * MiB;
        retry.mock_host_extra = cap16 - (3200 * MiB + 3506 * MiB);
        retry.on_resize = [&](size_t) {
            if (retry.resizes == 1) {
                // Concurrent +40 KiB pressure during 1st shrink leaves room = 24 KiB < peak = 64 KiB.
                retry.mock_host_extra += 40 * KiB;
            }
        };

        retry.grow(4097);
        require(retry.covered() == 8192, "metal_cover() retry loop must recover from residual deficit");
        require(retry.resizes == 2 && retry.cache_bytes() == (3506 * MiB - 104 * KiB),
                "metal_cover() retry loop must shrink by exact residual need_more (40 KiB) on 2nd pass");
        require(retry.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_ after retry");
    }

    // 5. Unrecoverable memory exhaustion still throws KvFull cleanly and restores metal_pending_free_.
    {
        MetalCoverBudgetTestEngine oom;
        oom.mock_total_ram = uint64_t(16) << 30;
        oom.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        oom.mock_host = 1500 * MiB;
        const size_t cap16 = oom.test_small_ram_cap();
        oom.attach_mock_exp(512 * MiB);
        oom.mock_non_cache_metal = cap16 + 100 * MiB; // non-cache alone exceeds eff_small_cap even after shrinking to 0
        oom.mock_host_extra = 0;

        bool threw_kvfull = false;
        try {
            oom.grow(4097);
        } catch (const strata::poly::KvFull&) {
            threw_kvfull = true;
        }
        require(threw_kvfull, "unrecoverable exhaustion must still throw KvFull");
        require(oom.covered() == 4096, "failed metal_cover() must preserve existing kv_rows_");
        require(oom.cache_bytes() == 0, "failed metal_cover() must have exhausted evictable expert cache first");
        require(oom.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_ on KvFull");
    }
#endif

    std::printf("  [PASS] test_metal_cover_budget_shrink\n");
}

}  // namespace

int main() {
    PrefillTestEngine eng;

    // 1. prefill_bias_active & --prefill-cache-bias-max 0 (unlimited)
    eng.set_opts(0.f, 256, 0.f, -1.f, false);
    eng.set_prefill_request_tokens(64);
    require(!eng.test_pbias_active(64), "pbias off by default");

    eng.set_opts(1.0f, 256, 0.f, -1.f, false);
    require(eng.test_pbias_active(64), "pbias active for 64 <= 256");
    require(!eng.test_pbias_active(1), "pbias inactive for n=1");
    require(!eng.test_pbias_active(16), "pbias inactive for n=16");
#if defined(STRATA_GPU_METAL)
    require(eng.test_pbias_active(17), "Metal pbias active at n=17");
    require(eng.test_pbias_active(26), "Metal pbias active at n=26");
    require(eng.test_pbias_active(31), "Metal pbias active at n=31");
#else
    require(!eng.test_pbias_active(31), "non-Metal pbias inactive below kStageRows");
#endif
    require(eng.test_pbias_active(32), "pbias active at kStageRows=32");
    eng.set_prefill_request_tokens(256);
    require(eng.test_pbias_active(256), "pbias active at scope == max");
    eng.set_prefill_request_tokens(257);
    require(!eng.test_pbias_active(256), "pbias inactive at scope == max + 1");
    eng.set_opts(1.0f, 4096, 0.f, -1.f, false);
    eng.set_prefill_request_tokens(4096);
    require(eng.test_pbias_active(256), "pbias active at scope == 4096 with max=4096");
    eng.set_prefill_request_tokens(4097);
    require(!eng.test_pbias_active(256), "pbias inactive at scope == 4097 with max=4096");
    eng.set_prefill_request_tokens(12000);
    require(!eng.test_pbias_active(26), "chunked long prompt (n=26) must deactivate pbias");
    require(!eng.test_pbias_active(32), "chunked long prompt (n=32) must deactivate pbias");
    require(!eng.test_pbias_active(64), "chunked long prompt (n=64) must deactivate pbias");
    eng.set_opts(1.0f, 256, 0.f, -1.f, false);
    eng.set_prefill_request_tokens(300);
    require(!eng.test_pbias_active(64), "pbias inactive for 300 > 256");
    eng.set_opts(1.0f, 0, 0.f, -1.f, false);
    require(eng.test_pbias_active(64), "pbias_max == 0 must allow unlimited unread tokens");
    eng.set_all_cached(true);
    require(!eng.test_pbias_active(64), "pbias inactive when all_cached");
    eng.set_all_cached(false);
    eng.set_block_pass(true);
    require(!eng.test_pbias_active(64), "pbias inactive in block_pass");
    eng.set_block_pass(false);
    eng.set_in_step(true);
    require(!eng.test_pbias_active(64), "pbias inactive in_step");
    eng.set_in_step(false);

    // 2. route_prefill_cached keeps weights unbiased
    {
        const float scores[8] = {1.0f, 1.0f, 2.0f, 1.5f, 0.2f, 0.1f, 0.0f, -0.5f};
        int ids[4] = {};
        float w[4] = {};
        eng.test_route_pbias(scores, 4.0f, ids, w);
        require((ids[0] == 0 && ids[1] == 1) || (ids[0] == 1 && ids[1] == 0),
                "high pbias must pull VRAM experts 0,1 into top picks");
        float sum = 0.f;
        for (int k = 0; k < 4; ++k) sum += w[k];
        require(std::fabs(sum - 1.0f) < 1e-5f, "unbiased weights must sum to 1");
        // Expert 2 has higher raw score (2.0) than expert 0 (1.0), so its unbiased weight must be larger!
        float w0 = 0.f, w2 = 0.f;
        for (int k = 0; k < 4; ++k) {
            if (ids[k] == 0) w0 = w[k];
            if (ids[k] == 2) w2 = w[k];
        }
        require(w2 > w0, "weights must be computed from unbiased scores");
    }

    // 3. effective_prefill_skip_weight + prune_prefill_tail_cold (Top-2 protected, tail_renorm preserves sum)
    eng.set_opts(0.f, 256, 0.10f, -1.f, true);
    require(eng.test_eff_skip(false) == 0.f, "default -1 must not prune when pbias=false");
    require(std::fabs(eng.test_eff_skip(true) - 0.10f) < 1e-6f, "default -1 inherits skip_weight when pbias=true");
    eng.set_opts(0.f, 256, 0.10f, 0.f, true);
    require(eng.test_eff_skip(true) == 0.f, "prefill_skip_weight == 0 disables pruning even with pbias");
    eng.set_opts(0.f, 256, 0.f, 0.15f, true);
    require(std::fabs(eng.test_eff_skip(false) - 0.15f) < 1e-6f, "explicit prefill_skip_weight > 0 applies unconditionally");

    {
        // Token 0: ranks 0,1 are cold (id=2,3) -> Top-2 MUST be protected!
        // rank 2 is VRAM-hot (id=0, w=0.05) -> hot MUST NOT be pruned!
        // rank 3 is cold (id=4, w=0.05 < 0.15) -> MUST be pruned & renormalized!
        int32_t ids[4] = {2, 3, 0, 4};
        float w[4] = {0.50f, 0.40f, 0.05f, 0.05f};
        const int64_t dropped = eng.test_prune(1, ids, w, 0.15f);
        require(dropped == 1, "expected exactly 1 cold tail expert pruned");
        require(ids[0] == 2 && ids[1] == 3 && ids[2] == 0 && ids[3] == -1, "unexpected pruned ids");
        require(w[3] == 0.f, "pruned weight must be 0");
        const float renorm_sum = w[0] + w[1] + w[2];
        require(std::fabs(renorm_sum - 1.0f) < 1e-5f, "tail_renorm must restore weight sum to 1.0");
    }

#if defined(STRATA_GPU_METAL)
    // 4. STRATA_METAL_STAGE_SORT + STRATA_METAL_STAGERS parsing & bit-identical staging
    require(!PrefillTestEngine::test_parse_stage_sort(nullptr), "null stage_sort defaults false");
    require(!PrefillTestEngine::test_parse_stage_sort("0"), "0 stage_sort false");
    require(PrefillTestEngine::test_parse_stage_sort("1"), "1 stage_sort true");
    require(PrefillTestEngine::test_parse_stage_sort("on"), "on stage_sort true");
    bool bad = false;
    try { (void) PrefillTestEngine::test_parse_stage_sort("2"); } catch (const std::runtime_error&) { bad = true; }
    require(bad, "invalid stage_sort must throw");

    require(PrefillTestEngine::test_parse_stagers(nullptr) == 4, "null stagers defaults 4");
    require(PrefillTestEngine::test_parse_stagers("1") == 1, "stagers=1");
    require(PrefillTestEngine::test_parse_stagers("16") == 16, "stagers=16");
    for (const char* bad_s : {"0", "17", "abc", "-1"}) {
        bool threw = false;
        try { (void) PrefillTestEngine::test_parse_stagers(bad_s); } catch (const std::runtime_error&) { threw = true; }
        require(threw, "invalid stagers must throw");
    }
    eng.test_stage_copy_parity();

#if defined(STRATA_HAS_METAL_SME)
    // 5. Cold-only STRATA_METAL_SME_LONG=1 on top of upstream STRATA_POLY_SME_PREFILL
    {
        const auto def = PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, nullptr);
        require(!def.enabled, "SME must stay opt-in (off by default)");
        const auto lng = PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, "1");
        require(lng.enabled && lng.auto_mode && lng.long_prefill, "SME_LONG=1 enables cold-only auto_mode on FEAT_SME");
        require(eng.test_sme_eligible(lng, 64, false, true), "SME_LONG=1 eligible on long ahead=true prefill (n >= 64)");
        require(!eng.test_sme_eligible(lng, 32, false, true), "SME_LONG=1 not eligible for n < 64");
        const auto no_hw = PrefillTestEngine::test_parse_sme(nullptr, false, nullptr, nullptr, nullptr, "1");
        require(!no_hw.enabled, "SME_LONG=1 stays off without FEAT_SME");
        const auto kill = PrefillTestEngine::test_parse_sme("0", true, nullptr, nullptr, nullptr, "1");
        require(!kill.enabled, "STRATA_POLY_SME_PREFILL=0 overrides SME_LONG=1");
        bool bad_lng = false;
        try { (void) PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, "2"); }
        catch (const std::runtime_error&) { bad_lng = true; }
        require(bad_lng, "invalid STRATA_METAL_SME_LONG must throw");
        require(eng.test_select_sme_cold_only() > 0, "cold-only SME_LONG should select cold experts");
    }
#endif
#endif

    test_metal_stage_ring_plan_and_lifecycle();

    // 6. Bias starting at rank zero suppresses stage-ahead and speculative cross-layer prefetch.
    //    Check out-of-range layers and host_pages_dropped_ as well.
    {
        PrefillTestEngine pf_eng;
        pf_eng.set_stage_ahead(256);
        pf_eng.set_opts(1.0f, 2048, 0.f, -1.f, false);
        pf_eng.set_prefill_prefetch(true);

        pf_eng.set_prefill_request_tokens(384);
        pf_eng.set_shared_ahead(false);
        require(pf_eng.test_pbias_active(384), "384-tok scope <= 2048 must activate pbias");
        require(!pf_eng.test_moe_rows_ahead(384), "pbias-active single-pack read must not stage ahead");
        require(!pf_eng.test_read_cross_layer_prefetch(384),
                "pbias-active read must skip speculative cross-layer prefetch");

        pf_eng.set_prefill_request_tokens(1024);
        pf_eng.set_shared_ahead(true);
        require(pf_eng.test_pbias_active(512), "512-tok pack within 1024 scope <= 2048 must activate pbias");
        require(!pf_eng.test_moe_rows_ahead(512),
                "pbias-active multi-pack read must not force ahead via shared_ahead_");
        require(!pf_eng.test_read_cross_layer_prefetch(1024),
                "pbias-active multi-pack read must skip speculative cross-layer prefetch");

        pf_eng.set_prefill_request_tokens(4096);
        pf_eng.set_shared_ahead(true);
        require(!pf_eng.test_pbias_active(512), "scope 4096 > 2048 must deactivate pbias");
        require(pf_eng.test_moe_rows_ahead(512), "long cold read (> max) must enable ahead + shared_ahead_ reuse");
        require(pf_eng.test_read_cross_layer_prefetch(4096),
                "long cold read (> max) with --prefill-prefetch must enable cross-layer prefetch");

        pf_eng.set_opts(0.f, 2048, 0.f, -1.f, false);
        pf_eng.set_prefill_request_tokens(1024);
        require(pf_eng.test_moe_rows_ahead(512), "unbiased multi-pack read must enable ahead");
        require(pf_eng.test_read_cross_layer_prefetch(1024),
                "unbiased read with --prefill-prefetch must enable cross-layer prefetch");
        pf_eng.set_host_pages_dropped(true);
        require(!pf_eng.test_read_cross_layer_prefetch(1024),
                "host_pages_dropped_ must disable cross-layer prefetch");
        pf_eng.set_host_pages_dropped(false);
        pf_eng.set_prefill_prefetch(false);
        require(!pf_eng.test_read_cross_layer_prefetch(1024),
                "--prefill-prefetch off must disable cross-layer prefetch");

        // Bounds & guard checks for prefetch_layer_cold_experts().
        pf_eng.set_prefill_prefetch(true);
        pf_eng.call_prefetch_layer(-1);
        pf_eng.call_prefetch_layer(0);
        pf_eng.call_prefetch_layer(1);
        pf_eng.call_prefetch_layer(999);
        pf_eng.set_host_pages_dropped(true);
        pf_eng.call_prefetch_layer(0);
        pf_eng.set_host_pages_dropped(false);

        // When --cache-bias-from-rank > 0 (e.g. Qwen4 Top-2 unbiased), pbias stays active on warm turns
        // while still keeping moe_rows_ahead() and read_cross_layer_prefetch() enabled.
        pf_eng.set_opts(1.0f, 2048, 0.f, -1.f, false);
        pf_eng.set_prefill_prefetch(true);
        pf_eng.set_cache_bias_from_rank(2);
        pf_eng.set_prefill_request_tokens(384);
        pf_eng.set_shared_ahead(false);
        require(pf_eng.test_pbias_active(384), "cache_bias_from_rank=2 must still activate pbias");
        require(pf_eng.test_moe_rows_ahead(384),
                "cache_bias_from_rank=2 must NOT disable moe_rows_ahead() on warm turns");
        require(pf_eng.test_read_cross_layer_prefetch(384),
                "cache_bias_from_rank=2 must NOT disable read_cross_layer_prefetch() on warm turns");
        pf_eng.set_prefill_request_tokens(1024);
        pf_eng.set_shared_ahead(true);
        require(pf_eng.test_pbias_active(512), "cache_bias_from_rank=2 multi-pack must activate pbias");
        require(pf_eng.test_moe_rows_ahead(512),
                "cache_bias_from_rank=2 multi-pack must keep moe_rows_ahead() enabled");
        require(pf_eng.test_read_cross_layer_prefetch(1024),
                "cache_bias_from_rank=2 multi-pack must keep read_cross_layer_prefetch() enabled");
    }

    // 7. PrefillTestEngine::test_adaptive_swap_trade_cap() opt-in host-RAM swap throttling curve
    {
        constexpr uint64_t MiB = uint64_t(1) << 20;
        require(!strata::poly::Options{}.swap_adaptive, "Options::swap_adaptive must default to false");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(0, 8192 * MiB, 1024 * MiB, 0) == 0, "base_cap=0 must return 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(-4, 8192 * MiB, 1024 * MiB, 0) == 0, "base_cap<0 must return 0");

        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 0) == 8, "nullopt cap with base=64");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(4, std::nullopt, 1024 * MiB, 0) == 4, "nullopt respects smaller base");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 5) == 3, "nullopt subtracts in_flight");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 8) == 0, "nullopt saturated at 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 12) == 0, "nullopt clamps over-cap");

        const uint64_t f1024 = 1024 * MiB;
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, uint64_t(0), f1024, 0) == 0, "avail=0 < floor -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 512 * MiB, f1024, 0) == 0, "avail=512 MiB < floor -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1024 * MiB - 1, f1024, 0) == 0, "avail=floor-1 -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1024 * MiB, f1024, 0) == 2, "avail==floor -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1792 * MiB - 1, f1024, 0) == 2, "avail==soft_mid-1 -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(1, 1500 * MiB, f1024, 0) == 1, "mid respects base_cap=1");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 1) == 1, "mid subtracts in_flight=1");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 2) == 0, "mid saturates at in_flight=2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 10) == 0, "mid clamps in_flight>cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1792 * MiB, f1024, 0) == 6, "avail==soft_mid -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB - 1, f1024, 0) == 6, "avail==soft_hi-1 -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(4, 2048 * MiB, f1024, 0) == 4, "hi respects base_cap=4");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 2) == 4, "hi subtracts in_flight=2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 6) == 0, "hi saturates at in_flight=6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB, f1024, 0) == 64, "avail==soft_hi -> base_cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 0) == 64, "avail=8 GiB -> base_cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 10) == 54, "plentiful subtracts in_flight");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 64) == 0, "plentiful saturates at base_cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, -3) == 64, "negative in_flight treated as 0");

        const uint64_t f2560 = 2560 * MiB;
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB - 1, f2560, 0) == 0, "scaled floor-1 -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB, f2560, 0) == 2, "scaled floor -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 3840 * MiB - 1, f2560, 0) == 2, "scaled soft_mid-1 -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 3840 * MiB, f2560, 0) == 6, "scaled soft_mid -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 5120 * MiB - 1, f2560, 0) == 6, "scaled soft_hi-1 -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 5120 * MiB, f2560, 0) == 64, "scaled soft_hi -> base_cap");

        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1024 * MiB - 1, 0, 0) == 0, "min_free=0 enforces 1024 MiB floor");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1792 * MiB, 0, 0) == 6, "min_free=0 enforces 1792 MiB soft_mid");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB, 0, 0) == 64, "min_free=0 enforces 2560 MiB soft_hi");

        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, UINT64_MAX - 1, UINT64_MAX, 0) == 0, "huge floor saturates cleanly");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, UINT64_MAX, UINT64_MAX, 0) == 64, "huge avail==UINT64_MAX");
    }

    // 8. Universal memory-proportional Metal read_rows cap and cyclic-scan uncached cold-expert staging
    {
        constexpr size_t MiB = size_t(1) << 20;
        constexpr uint64_t GiB = uint64_t(1) << 30;
        constexpr size_t kLegacyRead = size_t(2048) << 20;

        // 8a. compute_metal_read_bytes_cap: auto proportional scaling + floor/ceiling clamp + explicit overrides
        for (const char* auto_v : {static_cast<const char*>(nullptr), "", "auto", "AUTO", "Auto"}) {
            require(Engine::compute_metal_read_bytes_cap(auto_v, 0) == kLegacyRead,
                    "auto with unknown total RAM keeps legacy 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 2 * GiB) == 64 * MiB,
                    "auto clamps tiny RAM to 64 MiB floor");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 8 * GiB) == 128 * MiB,
                    "auto on 8 GiB -> 128 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 16 * GiB) == 256 * MiB,
                    "auto on 16 GiB -> 256 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 24 * GiB) == 384 * MiB,
                    "auto on 24 GiB -> 384 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 32 * GiB) == 512 * MiB,
                    "auto on 32 GiB -> 512 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 64 * GiB) == 1024 * MiB,
                    "auto on 64 GiB -> 1024 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 128 * GiB) == kLegacyRead,
                    "auto on 128 GiB -> 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 256 * GiB) == kLegacyRead,
                    "auto on 256 GiB clamps to 2048 MiB");
        }
        require(Engine::compute_metal_read_bytes_cap("0", 16 * GiB) == kLegacyRead,
                "STRATA_METAL_MAX_READ_MIB=0 rolls back to full 2048 MiB");
        require(Engine::compute_metal_read_bytes_cap("64", 16 * GiB) == 64 * MiB,
                "explicit 64 MiB cap");
        require(Engine::compute_metal_read_bytes_cap("128", 64 * GiB) == 128 * MiB,
                "explicit 128 MiB cap");
        require(Engine::compute_metal_read_bytes_cap("2048", 16 * GiB) == 2048 * MiB,
                "explicit 2048 MiB cap");
        for (const char* bad_cap :
             {"32", "4096", "-1", "abc", "256m", " 128", "+128", "00", "99999999999999999999999"}) {
            bool threw = false;
            try {
                (void) Engine::compute_metal_read_bytes_cap(bad_cap, 16 * GiB);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            require(threw, "invalid STRATA_METAL_MAX_READ_MIB must throw std::runtime_error");
        }

        // 8b. compute_read_rows invariants
        const int r_q4_256 = Engine::compute_read_rows(256, 65536, 32768, 256 * MiB);
        require(r_q4_256 == 8192 && r_q4_256 > 256, "4-stream 32 KiB/tok rows=256 under 256 MiB -> 8192 (co_reads ok)");
        require(Engine::compute_read_rows(1024, 65536, 32768, 256 * MiB) == 8192,
                "4-stream 32 KiB/tok rows=1024 under 256 MiB -> 8192");
        // Single-buffer invariant: when read_rows_ == rows_ (e.g. STRATA_METAL_MAX_READ_MIB=64 with rows=2048),
        // shared_scratch() allocates only one r_ buffer and Engine::read() routes n_marks >= 1 through eval().
        require(Engine::compute_read_rows(2048, 65536, 32768, 64 * MiB) == 2048,
                "STRATA_METAL_MAX_READ_MIB=64 with rows=2048 r_bytes=32768 max_context=65536 -> read_rows == 2048 == rows");
        require(Engine::compute_read_rows(4096, 65536, 32768, 64 * MiB) == 4096,
                "rows=4096 under 64 MiB cap clamps safely to >= rows");
        require(Engine::compute_read_rows(16, 65536, 32768, 256 * MiB) == 16,
                "rows < kStageRows returns rows");
        require(Engine::compute_read_rows(256, 512, 32768, 256 * MiB) == 512,
                "max_context=512 bounds read_rows");
        require(Engine::compute_read_rows(256, 65536, 8192, 256 * MiB) == 32768,
                "1-stream 8 KiB/tok rows=256 under 256 MiB -> 32768");
        require(Engine::compute_read_rows(1024, 65536, 32768, kLegacyRead) == 65536,
                "256 GiB host (2048 MiB cap) preserves 65536 read_rows");
        require(Engine::compute_read_rows(0, 65536, 32768, 256 * MiB) == 1,
                "rows <= 0 returns 1");
        require(Engine::compute_read_rows(256, 0, 32768, 256 * MiB) == 256,
                "max_context <= 0 returns rows");
        require(Engine::compute_read_rows(256, 65536, 0, 256 * MiB) == 256,
                "r_bytes == 0 returns rows");

        // 8c. parse_stage_uncached_env
        require(Engine::parse_stage_uncached_env(nullptr) == -1, "null -> auto (-1)");
        require(Engine::parse_stage_uncached_env("") == -1, "empty -> auto (-1)");
        require(Engine::parse_stage_uncached_env("auto") == -1, "auto -> -1");
        require(Engine::parse_stage_uncached_env("AUTO") == -1, "AUTO -> -1");
        require(Engine::parse_stage_uncached_env("0") == 0, "0 -> 0");
        require(Engine::parse_stage_uncached_env("false") == 0, "false -> 0");
        require(Engine::parse_stage_uncached_env("FALSE") == 0, "FALSE -> 0");
        require(Engine::parse_stage_uncached_env("off") == 0, "off -> 0");
        require(Engine::parse_stage_uncached_env("OFF") == 0, "OFF -> 0");
        require(Engine::parse_stage_uncached_env("1") == 1, "1 -> 1");
        require(Engine::parse_stage_uncached_env("true") == 1, "true -> 1");
        require(Engine::parse_stage_uncached_env("TRUE") == 1, "TRUE -> 1");
        require(Engine::parse_stage_uncached_env("on") == 1, "on -> 1");
        require(Engine::parse_stage_uncached_env("ON") == 1, "ON -> 1");
        for (const char* bad_su : {"2", "-1", "yes", "no", " 1", "auto1"}) {
            bool threw = false;
            try {
                (void) Engine::parse_stage_uncached_env(bad_su);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            require(threw, "invalid STRATA_POLY_STAGE_UNCACHED must throw std::runtime_error");
        }

        // 8d. compute_stage_uncached
        constexpr size_t kHeadroom = size_t(4) << 30;
        constexpr size_t kOutside14G = size_t(14) << 30;
        constexpr size_t kAvail8G = size_t(8) << 30;
        constexpr size_t kAvail32G = size_t(32) << 30;

        // No OS uncached support -> always false even when forced on
        require(!Engine::compute_stage_uncached(1, /*has_nocache=*/false, true, false, false, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "!has_nocache must return false even when forced 1");
        // Explicit disable (0) -> always false
        require(!Engine::compute_stage_uncached(0, true, true, false, false, true, kOutside14G, kAvail8G, kHeadroom),
                "mode=0 must disable uncached staging");
        // Explicit force (1) -> true iff !all_cached && outside_bytes > 0 (works on non-Metal too)
        require(Engine::compute_stage_uncached(1, true, /*is_unified_metal=*/false, false, false, false, kOutside14G,
                                               kAvail32G, kHeadroom),
                "mode=1 enables uncached staging whenever !all_cached && outside_bytes > 0");
        require(!Engine::compute_stage_uncached(1, true, true, /*all_cached=*/true, false, false, kOutside14G,
                                                kAvail8G, kHeadroom),
                "mode=1 returns false when all_cached");
        require(!Engine::compute_stage_uncached(1, true, true, false, false, false, /*outside_bytes=*/0, kAvail8G,
                                                kHeadroom),
                "mode=1 returns false when outside_bytes == 0");
        // Auto (-1) invariants
        require(!Engine::compute_stage_uncached(-1, true, /*is_unified_metal=*/false, false, false, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "auto returns false on non-Metal");
        require(!Engine::compute_stage_uncached(-1, true, true, /*all_cached=*/true, false, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "auto returns false when all_cached");
        require(!Engine::compute_stage_uncached(-1, true, true, false, /*lock_experts=*/true, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "auto returns false when lock_experts");
        require(!Engine::compute_stage_uncached(-1, true, true, false, false, true, /*outside_bytes=*/0, kAvail8G,
                                                kHeadroom),
                "auto returns false when outside_bytes == 0");
        require(!Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, kOutside14G,
                                                kAvail32G, kHeadroom),
                "auto returns false when !has_ram_pool and outside + headroom <= ram_avail");
        require(!Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, kOutside14G,
                                                /*ram_avail=*/0, kHeadroom),
                "auto returns false when !has_ram_pool and ram_avail == 0");
        require(Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/true, kOutside14G,
                                               kAvail32G, kHeadroom),
                "auto returns true on Metal UMA when !all_cached and bounded RAM pool active");
        require(Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, kOutside14G,
                                               kAvail8G, kHeadroom),
                "auto returns true on Metal UMA when !all_cached and outside + headroom > ram_avail");
        require(Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, SIZE_MAX,
                                               kAvail32G, kHeadroom),
                "auto handles outside_bytes == SIZE_MAX without overflow");

        // 8e. read_cross_layer_prefetch gated by stage_uncached_
        PrefillTestEngine su_eng;
        su_eng.set_opts(0.f, 2048, 0.f, -1.f, false);
        su_eng.set_prefill_prefetch(true);
        su_eng.set_host_pages_dropped(false);
        su_eng.set_stage_uncached(false);
        require(su_eng.test_read_cross_layer_prefetch(4096),
                "read_cross_layer_prefetch must be true when stage_uncached_ is false");
        su_eng.set_stage_uncached(true);
        require(!su_eng.test_read_cross_layer_prefetch(4096),
                "read_cross_layer_prefetch must be false when stage_uncached_ is true");
        su_eng.call_prefetch_layer(0);

        // 8f. stage_expert_uncached respects stage_uncached_ and kept_
        su_eng.set_kept({0, 1, 0, 0, 0, 0, 0, 0});
        su_eng.set_stage_uncached(false);
        require(!su_eng.test_stage_expert_uncached(0, 0), "stage_uncached=false -> never uncached");
        require(!su_eng.test_stage_expert_uncached(0, 1), "stage_uncached=false -> kept never uncached");
        su_eng.set_stage_uncached(true);
        require(su_eng.test_stage_expert_uncached(0, 0), "stage_uncached=true -> unkept expert uses uncached I/O");
        require(!su_eng.test_stage_expert_uncached(0, 1), "stage_uncached=true -> kept expert stays cached/mapped");
    }

    test_metal_cover_budget_shrink();

    // 9. Engine::parse_metal_basinkv_qsa_prefill_env (default ON on Metal with explicit =0 rollback)
    {
        for (const char* on_v :
             {static_cast<const char*>(nullptr), "", "1", "on", "ON", "true", "TRUE", "yes", "YES", "auto", "Auto", "AUTO"}) {
            require(Engine::parse_metal_basinkv_qsa_prefill_env(on_v),
                    "STRATA_METAL_BASINKV_QSA_PREFILL unset/empty/truthy/auto must return true");
        }
        for (const char* off_v : {"0", "off", "OFF", "false", "False", "FALSE", "no", "NO"}) {
            require(!Engine::parse_metal_basinkv_qsa_prefill_env(off_v),
                    "STRATA_METAL_BASINKV_QSA_PREFILL 0/off/false/no must return false");
        }
        for (const char* bad_v : {"2", "maybe", "-1", " 1", "auto1", "on1"}) {
            bool threw = false;
            try {
                (void) Engine::parse_metal_basinkv_qsa_prefill_env(bad_v);
            } catch (const std::runtime_error& ex) {
                threw = std::strstr(ex.what(), "STRATA_METAL_BASINKV_QSA_PREFILL") != nullptr;
            }
            require(threw, "invalid STRATA_METAL_BASINKV_QSA_PREFILL must throw std::runtime_error");
        }
    }

    // 10. Metal moe_rows_agg wider rr_cap headroom policy & Apple10 long-prompt defaults
    {
        constexpr uint64_t GiB = uint64_t(1) << 30;
        constexpr size_t MiB = size_t(1) << 20;
        constexpr size_t kRow32K = 32768;

        // 9a. compute_metal_agg_rr_cap
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 16 * GiB, 12 * GiB, true, kRow32K) == 4096,
                "16 GiB Mac stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 24 * GiB, 18 * GiB, true, kRow32K) == 4096,
                "24 GiB Mac stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 32 * GiB - 1, 24 * GiB, true, kRow32K) == 4096,
                "<32 GiB Mac stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 48 * GiB, false, kRow32K) == 4096,
                "!all_cached stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 32 * GiB, 20 * GiB, true, kRow32K) == 16384,
                "32 GiB all-cached Mac widens rr_cap to 16384");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 32768,
                "64 GiB all-cached Mac widens rr_cap to 32768");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 128 * GiB, 80 * GiB, true, kRow32K) == 32768,
                "128 GiB all-cached Mac caps rr_cap at 32768");
        // Headroom throttling with 4 GiB reserve (at 32 KiB/row: 32768 rows = 1 GiB, 16384 = 512 MiB, 8192 = 256 MiB)
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 5 * GiB, true, kRow32K) == 32768,
                "exact 4 GiB reserve + 1 GiB need allows 32768");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 5 * GiB - 1, true, kRow32K) == 16384,
                "just below 5 GiB steps down cleanly from 32768 to 16384");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB + 512 * MiB, true, kRow32K) == 16384,
                "4 GiB + 512 MiB allows 16384");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB + 512 * MiB - 1, true, kRow32K) == 8192,
                "below 4 GiB + 512 MiB steps down to 8192");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB + 256 * MiB - 1, true, kRow32K) == 4096,
                "below 4 GiB + 256 MiB steps down to base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB, true, kRow32K) == 4096,
                "avail == 4 GiB reserve stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 0, true, kRow32K) == 4096,
                "avail == 0 stays at base_rr_cap");
        // Clamp to win_rows * n_used and safe handling of zero/negative/overflow inputs
        require(Engine::compute_metal_agg_rr_cap(4096, 1024, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 8192,
                "win_rows * n_used < target clamps to 8192");
        require(Engine::compute_metal_agg_rr_cap(4096, 256, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "win_rows * n_used <= base_rr_cap returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(0, 16384, 8, 16 * GiB, 12 * GiB, true, kRow32K) == 1,
                "base_rr_cap == 0 clamps to 1");
        require(Engine::compute_metal_agg_rr_cap(-8, 16384, 8, 16 * GiB, 12 * GiB, true, kRow32K) == 1,
                "negative base_rr_cap clamps to 1");
        require(Engine::compute_metal_agg_rr_cap(4096, 0, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "win_rows == 0 returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, -1, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "negative win_rows returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 0, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "n_used == 0 returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 64 * GiB, 40 * GiB, true, 0) == 4096,
                "bytes_per_row == 0 returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 40 * GiB, true, SIZE_MAX) == 4096,
                "huge bytes_per_row avoids overflow and returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, INT_MAX, INT_MAX, 64 * GiB, 40 * GiB, true, kRow32K) == 32768,
                "huge win_rows * n_used avoids overflow and clamps to 32768");

        // 9b. compute_metal_moe_i8_rr_cap
        constexpr size_t kDq64M = size_t(64) << 20;
        {
            const int q4_cap = Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 2048, 512, 1024);
            require(q4_cap > 4096 && q4_cap < 16384, "2048/512 INT8 cap reserves >= half dq_store plus scales");
            require(size_t(q4_cap) * 2048u + size_t(q4_cap) * 4u + 1024u * 2048u + 1024u * 4u <= kDq64M,
                    "2048/512 INT8 cap fits gu x_i8 + w_gu_one in dq_store");

            // n_ff_exp > n_embd (2048 / 4096 / 8192): down activation row (4096 + k256 scales) bounds cap
            const int wide_ff = Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 2048, 4096, 8192);
            require(wide_ff > 4096 && wide_ff <= 8192, "n_ff_exp > n_embd must cap by n_ff_exp, not n_embd");
            const size_t down_x_need = size_t(wide_ff) * 4096u + size_t(wide_ff) * (4096u / 256u) * 4u + 512u;
            const size_t down_w_need = 2048u * 4096u + 2048u * (4096u / 256u) * 4u + 512u;
            require(down_x_need + down_w_need <= kDq64M, "n_ff_exp > n_embd INT8 cap fits down in dq_store");

            // w_one > dq_max / 2 (4096 / 4096 / 8192 -> w_gu_raw = 32 MiB + scales > 32 MiB)
            const int big_w = Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 4096, 4096, 8192);
            require(big_w > 4096 && big_w < 8192, "w_one > dq_max/2 must reserve full w_one before sizing x_i8");
            const size_t gu_x_need = size_t(big_w) * 4096u + size_t(big_w) * 4u + 512u;
            const size_t gu_w_need = 8192u * 4096u + 8192u * 4u + 512u;
            require(gu_x_need + gu_w_need <= kDq64M, "w_one > dq_max/2 INT8 cap fits gu x_i8 + 1 expert in dq_store");

            // Expert weight alone exceeds dq_max -> fallback to base_rr_cap
            require(Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 4096, 8192, 16384) == 4096,
                    "oversized expert falls back to base_rr_cap");
            // Small wide_rr_cap clamp & invalid inputs
            require(Engine::compute_metal_moe_i8_rr_cap(8192, 4096, kDq64M, 2048, 512, 1024) == 8192,
                    "INT8 cap never exceeds wide_rr_cap");
            require(Engine::compute_metal_moe_i8_rr_cap(32768, 4096, 0, 2048, 512, 1024) == 4096,
                    "dq_max == 0 returns base_rr_cap");
            require(Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 0, 512, 1024) == 4096,
                    "n_embd == 0 returns base_rr_cap");
        }

        // 9c. prefer_metal_agg_over_mpp
        require(!Engine::prefer_metal_agg_over_mpp(0, 64 * GiB, true, false, true), "all=0 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(4096, 64 * GiB, true, false, true), "all=4096 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8191, 64 * GiB, true, false, true), "all=8191 -> false");
        require(Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, true, false, true), "all=8192 64 GiB Apple10 -> true");
        require(Engine::prefer_metal_agg_over_mpp(32768, 32 * GiB, true, false, true), "all=32768 32 GiB Apple10 -> true");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 24 * GiB, true, false, true), "24 GiB Apple10 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 32 * GiB - 1, true, false, true), "<32 GiB Apple10 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, false, false, true), "non-Apple10 (M4) -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, true, true, true), "explicit STRATA_METAL_MOE_MPP -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, true, false, false), "autotune=0 disables auto agg switch");

        // 9d. effective_metal_agg_window
        require(Engine::effective_metal_agg_window(8192, true, true, 64 * GiB, true, true) == 8192,
                "explicit env 8192 wins on 64 GiB Apple10");
        require(Engine::effective_metal_agg_window(4096, true, true, 32 * GiB, true, true) == 4096,
                "explicit env 4096 wins on 32 GiB Apple10");
        require(Engine::effective_metal_agg_window(16384, true, false, 16 * GiB, false, false) == 16384,
                "explicit env 16384 wins even when autotune=0");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, true, true) == 32768,
                "64 GiB Apple10 all_cached -> 32768");
        require(Engine::effective_metal_agg_window(8192, false, true, 128 * GiB, true, true) == 32768,
                "128 GiB Apple10 all_cached -> 32768");
        require(Engine::effective_metal_agg_window(8192, false, true, 32 * GiB, true, true) == 16384,
                "32 GiB Apple10 all_cached -> 16384");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB - 1, true, true) == 16384,
                "64 GiB - 1 Apple10 all_cached -> 16384");
        require(Engine::effective_metal_agg_window(8192, false, true, 24 * GiB, true, true) == 8192,
                "24 GiB Apple10 stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 16 * GiB, true, true) == 8192,
                "16 GiB Apple10 stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, false, 64 * GiB, true, true) == 8192,
                "!all_cached stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, false, true) == 8192,
                "non-Apple10 (M4) stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, true, false) == 8192,
                "autotune=0 disables auto window upgrade");

        // 9e. default_metal_moe_dq_min_rows
        require(Engine::default_metal_moe_dq_min_rows(0, true, true, 64 * GiB, true, true, 16384) == 0,
                "explicit STRATA_METAL_MOE_DQ_MIN_ROWS=0 always wins");
        require(Engine::default_metal_moe_dq_min_rows(256, true, true, 16 * GiB, false, false, 16384) == 256,
                "explicit STRATA_METAL_MOE_DQ_MIN_ROWS=256 wins even on 16 GiB / autotune=0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 32 * GiB, true, true, 8192) == 128,
                "32 GiB Apple10 all_cached n=8192 defaults to 128");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, true, true, 32768) == 128,
                "64 GiB Apple10 all_cached n=32768 defaults to 128");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 16 * GiB, true, true, 16384) == 0,
                "16 GiB Apple10 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 24 * GiB, true, true, 16384) == 0,
                "24 GiB Apple10 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 32 * GiB - 1, true, true, 16384) == 0,
                "<32 GiB Apple10 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, true, false, 16384) == 0,
                "autotune=0 disables auto moe_dq_min_rows");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, true, true, 8191) == 0,
                "Apple10 all_cached n=8191 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, false, 64 * GiB, true, true, 16384) == 0,
                "!all_cached stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, false, true, 16384) == 0,
                "non-Apple10 (M4) stays 0");
    }

    std::puts("prefill_ttft_test: ALL PASSED");
    return 0;
}
