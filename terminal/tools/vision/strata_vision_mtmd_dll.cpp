// tools/vision/strata_vision_mtmd_dll.cpp - resident PolyStrata vision sidecar backed by llama.cpp's
// dynamic-backend libmtmd (b13494+), supporting Muse Glimmer 1.5 (PROJECTOR_TYPE_MUSE_GLIMMER_1_5)
// and any other vision projector supported by the paired mtmd.dll.
//
// Protocol (identical to strata_vision.cpp / strata_vision_mtmd.cpp):
//   strata-vision-glimmer --mmproj <mmproj.gguf> --model <model.gguf>
//                         [--gpu] [--threads N] [--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]
//   stdout: READY <n_embd> mtmd
//   stdin:  ENC <image path> <output path>   -> stdout: OK <n_tokens> <nx> <ny> <ms> | ERR <message>
//           QUIT
//   output: SVE1 record(s): int32 {0x31455653, n_tokens, nx, ny, n_embd} + float32[n_tokens * n_embd]
#define LLAMA_SHARED
#define GGML_SHARED

#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <array>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

void quiet_log(enum ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN && text) std::fputs(text, stderr);
}

bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

std::string executable_dir() {
#ifdef _WIN32
    std::wstring buf(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), (DWORD) buf.size());
    if (n == 0 || n >= buf.size()) return {};
    buf.resize(n);
    const size_t cut = buf.find_last_of(L"\\/");
    if (cut == std::wstring::npos) return {};
    buf.resize(cut);
    const int need = WideCharToMultiByte(CP_UTF8, 0, buf.data(), (int) buf.size(), nullptr, 0, nullptr, nullptr);
    if (need <= 0) return {};
    std::string out((size_t) need, '\0');
    WideCharToMultiByte(CP_UTF8, 0, buf.data(), (int) buf.size(), out.data(), need, nullptr, nullptr);
    return out;
#else
    return {};
#endif
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model;
    bool gpu = false;
    int threads = 0, max_tokens = 0, min_tokens = 0;
    enum llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_AUTO;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());
        else if (a == "--tower") (void) next();
        else if (a == "--version") {
            std::printf("strata-vision mtmd\n");
            return 0;
        } else if (a == "--flash-attn") {
            const std::string v = next();
            fa = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                           : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }

    if (mmproj.empty() || model.empty()) {
        std::fprintf(stderr, "usage: strata-vision-glimmer --mmproj <mmproj.gguf> --model <model.gguf> "
                             "[--gpu] [--threads N] [--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]\n");
        return 2;
    }

    // Keep CUDA untouched on CPU runs so we never open a 400-700 MiB GPU context beside the engine.
    if (!gpu) {
#ifdef _WIN32
        _putenv_s("CUDA_VISIBLE_DEVICES", "-1");
        _putenv_s("HIP_VISIBLE_DEVICES", "-1");
#else
        setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
        setenv("HIP_VISIBLE_DEVICES", "-1", 1);
#endif
    }

    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);

    const std::string exe_dir = executable_dir();
    if (!exe_dir.empty()) {
        ggml_backend_load_all_from_path(exe_dir.c_str());
    } else {
        ggml_backend_load_all();
    }
    llama_backend_init();

    const auto load_t0 = std::chrono::steady_clock::now();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    struct llama_model* text = llama_model_load_from_file(model.c_str(), mp);
    if (!text) {
        std::printf("ERR cannot open the text model %s\n", model.c_str());
        std::fflush(stdout);
        return 1;
    }

    struct mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.print_timings = false;
    cp.warmup = false;
    cp.flash_attn_type = fa;
    if (threads <= 0 && !gpu) {
        threads = (int) std::max(1u, std::thread::hardware_concurrency() / 2);
    }
    if (threads > 0) cp.n_threads = threads;
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    if (min_tokens > 0) cp.image_min_tokens = min_tokens;

    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !mtmd_support_vision(ctx)) {
        std::printf("ERR cannot load the vision encoder %s\n", mmproj.c_str());
        std::fflush(stdout);
        if (ctx) mtmd_free(ctx);
        llama_model_free(text);
        llama_backend_free();
        return 1;
    }

    std::fprintf(stderr, "strata-vision: model files loaded in %.1f s (non_causal=%d mrope=%d)\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count(),
                 mtmd_decode_use_non_causal(ctx, nullptr) ? 1 : 0,
                 mtmd_decode_use_mrope(ctx) ? 1 : 0);

    int n_embd = 0;
    {
        struct gguf_init_params gp{true, nullptr};
        struct gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int64_t k = gg ? gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        if (gg) gguf_free(gg);
    }
    if (n_embd <= 0) {
        n_embd = llama_model_n_embd_inp(text);
    }
    if (n_embd <= 0) {
        std::printf("ERR the vision encoder has no projection_dim\n");
        std::fflush(stdout);
        mtmd_free(ctx);
        llama_model_free(text);
        llama_backend_free();
        return 1;
    }

    if (!gpu) {
        std::fprintf(stderr, "strata-vision: on the CPU, %d threads, no warm-up\n", threads);
    } else {
        const auto warm_t0 = std::chrono::steady_clock::now();
        const uint32_t side = 2048;
        std::vector<unsigned char> rgb((size_t) side * side * 3, 128);
        mtmd_bitmap* bm = mtmd_bitmap_init(side, side, rgb.data());
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string marker = mtmd_default_marker();
        mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
        const mtmd_bitmap* bms[1] = {bm};
        int warm_tokens = 0;
        if (bm && mtmd_tokenize(ctx, chunks, &txt, bms, 1) == 0) {
            for (size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c) {
                const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE && mtmd_encode_chunk(ctx, ch) == 0) {
                    warm_tokens = (int) mtmd_input_chunk_get_n_tokens(ch);
                }
            }
        }
        std::fprintf(stderr, "strata-vision: warmed up at %d image tokens in %.1f s\n", warm_tokens,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
        mtmd_input_chunks_free(chunks);
        if (bm) mtmd_bitmap_free(bm);
    }

    std::printf("READY %d mtmd\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out;
        if (!parse_enc(line, img, out)) {
            std::printf("ERR expected: ENC <image> <output>\n");
            std::fflush(stdout);
            continue;
        }

        const auto t0 = std::chrono::steady_clock::now();
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(
            ctx, img.c_str(), false, mtmd_helper_init_opt_default());
        if (!bw.bitmap) {
            std::printf("ERR cannot read the image %s\n", img.c_str());
            std::fflush(stdout);
            continue;
        }

        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string prompt = mtmd_default_marker();
        mtmd_input_text txt{prompt.c_str(), prompt.size(), false, true};
        const mtmd_bitmap* bm[1] = {bw.bitmap};
        std::string err;
        const mtmd_input_chunk* ichunk = nullptr;
        if (mtmd_tokenize(ctx, chunks, &txt, bm, 1) != 0) err = "the image could not be preprocessed";
        for (size_t c = 0; err.empty() && c < mtmd_input_chunks_size(chunks); ++c) {
            const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ichunk = ch;
        }
        if (err.empty() && !ichunk) err = "no image chunk";
        if (err.empty() && mtmd_encode_chunk(ctx, ichunk) != 0) err = "the vision encoder failed";

        if (err.empty()) {
            const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(ichunk);
            const int n_all = (int) mtmd_input_chunk_get_n_tokens(ichunk);
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n_all - 1);
            int nx = (int) last.x + 1, ny = (int) last.y + 1;
            if (n_all > 1 && nx == n_all && ny == n_all) ny = 1;
            if (nx < 1 || ny < 1 || nx * ny != n_all) {
                nx = n_all;
                ny = 1;
            }
            const float* embd = mtmd_get_output_embd(ctx);
            FILE* f = std::fopen(out.c_str(), "wb");
            if (!f) {
                err = "cannot write " + out;
            } else {
                const int32_t hdr[5] = {0x31455653, n_all, nx, ny, n_embd};
                const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                                std::fwrite(embd, sizeof(float), (size_t) n_all * (size_t) n_embd, f) ==
                                    (size_t) n_all * (size_t) n_embd;
                std::fclose(f);
                if (!ok) {
                    err = "short write to " + out;
                } else {
                    const double ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("OK %d %d %d %.0f\n", n_all, nx, ny, ms);
                }
            }
        }
        if (!err.empty()) std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);

        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
        if (bw.video_ctx) mtmd_helper_video_free(bw.video_ctx);
    }

    mtmd_free(ctx);
    llama_model_free(text);
    llama_backend_free();
    return 0;
}
