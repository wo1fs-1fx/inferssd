// SPDX-License-Identifier: Apache-2.0
// An image arrives as an embd ubatch, without token ids. A model with PLE n-gram embeddings (qwen4exp) hashes an
// image's cells as its image token, as it was trained (llama.cpp 6c84c7d5d8, #27742 upstream): the cache gives an
// image's cells that token (ple_image_token_id, else ple_eos_token_id), so the tokens after an image, and the later
// cells of the image itself, find it among their predecessors (llama_kv_cache::get_prev_tokens), where they found
// LLAMA_TOKEN_NULL before, which the hash reads as EOS and which cut their n-grams at the image. A model without PLE
// keeps LLAMA_TOKEN_NULL for them. A small M-RoPE cache (4 positions per token): text A B at positions 0 and 1, a
// 3 x 2 image at temporal position 2 (its n_pos is 3, its token count 6), text C D at positions 5 and 6.
#include "llama-batch.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string & what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

namespace {

constexpr llama_token TOK_A = 10;
constexpr llama_token TOK_B = 11;
constexpr llama_token TOK_C = 12;
constexpr llama_token TOK_D = 13;
constexpr llama_token EOS   = 2;
constexpr llama_token NUL   = LLAMA_TOKEN_NULL;

constexpr int32_t IMG_NX = 3;
constexpr int32_t IMG_NY = 2;

// the predecessors of each token of a ubatch, two of them (a trigram hash's), oldest first
using prev_t = std::vector<std::vector<llama_token>>;

struct fixture {
    llama_model model{llama_model_default_params()};
    std::unique_ptr<llama_kv_cache> kv;
    llama_seq_id seq0 = 0;

    fixture(uint32_t ple_n_heads, uint32_t image_token) {
        auto & hp = model.hparams;
        hp.n_layer = 1;
        hp.n_embd = 4;
        hp.n_ctx_train = 256;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = 4;
        hp.n_embd_head_k_swa  = hp.n_embd_head_v_swa  = 4;
        hp.rope_type = LLAMA_ROPE_TYPE_IMROPE; // 4 positions per token, as qwen4exp
        hp.ple_n_heads = ple_n_heads;
        hp.ple_image_token_id = image_token;
        hp.ple_eos_token_id = EOS;
        require(hp.n_pos_per_embd() == 4, "the fixture must be an M-RoPE model");
        kv = std::make_unique<llama_kv_cache>(model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false,
            /*offload*/ false, /*unified*/ true, /*kv_size*/ 256, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
            LLAMA_SWA_TYPE_NONE, nullptr, nullptr);
    }

    // places the ubatch in the cache as a decode does (find_slot, apply_ubatch) and returns its tokens' predecessors
    prev_t apply(llama_ubatch & ub) {
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            ub.n_seq_id[i] = 1;
            ub.seq_id[i] = &seq0;
            ub.output[i] = 0;
        }
        const auto sinfo = kv->find_slot(ub, false);
        require(!sinfo.empty(), "no cells for the ubatch");
        kv->apply_ubatch(sinfo, ub);
        std::vector<llama_token> flat;
        kv->get_prev_tokens(ub, 2, flat);
        prev_t out(ub.n_tokens);
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            out[i] = { flat[i*2], flat[i*2 + 1] };
        }
        return out;
    }

    // text tokens at positions p0, p0 + 1, ...: every one of the 4 positions is the token's (llama_batch_allocr)
    prev_t text(const std::vector<llama_token> & tokens, llama_pos p0) {
        llama_batch_allocr balloc(4);
        llama_ubatch ub = balloc.ubatch_reserve((uint32_t) tokens.size(), 1);
        const uint32_t n = ub.n_tokens;
        for (uint32_t i = 0; i < n; ++i) {
            ub.token[i] = tokens[i];
            for (uint32_t d = 0; d < 4; ++d) {
                ub.pos[i + d*n] = p0 + (llama_pos) i;
            }
        }
        return apply(ub);
    }

    // an image's embeddings at temporal position p0, as mtmd places them (mtmd_image_tokens_get_decoder_pos)
    prev_t image(llama_pos p0) {
        llama_batch_allocr balloc(4);
        llama_ubatch ub = balloc.ubatch_reserve(IMG_NX*IMG_NY, 1);
        const uint32_t n = ub.n_tokens;
        std::vector<float> embd(size_t(n) * 4, 0.5f);
        ub.token = nullptr;
        ub.embd  = embd.data();
        for (uint32_t i = 0; i < n; ++i) {
            ub.pos[i]       = p0;
            ub.pos[i + n]   = p0 + (llama_pos) (i / IMG_NX);
            ub.pos[i + 2*n] = p0 + (llama_pos) (i % IMG_NX);
            ub.pos[i + 3*n] = 0;
        }
        return apply(ub);
    }
};

std::string show(const prev_t & prev) {
    std::string s;
    for (const auto & p : prev) {
        s += "[" + std::to_string(p[0]) + " " + std::to_string(p[1]) + "] ";
    }
    return s;
}

// text, an image, text; `img` is what the image's cells hold for the tokens after them
int check(const char * name, uint32_t ple_n_heads, uint32_t image_token, llama_token img) {
    fixture f(ple_n_heads, image_token);
    const prev_t before = f.text({ TOK_A, TOK_B }, 0);
    const prev_t inside = f.image(2);
    const llama_pos after_image = 2 + std::max(IMG_NX, IMG_NY); // the image's n_pos
    const prev_t after = f.text({ TOK_C, TOK_D }, after_image);

    const prev_t want_before = { { NUL, NUL }, { NUL, TOK_A } };
    prev_t want_inside = { { TOK_A, TOK_B }, { TOK_B, img } };
    want_inside.resize(IMG_NX*IMG_NY, { img, img });
    const prev_t want_after = { { img, img }, { img, TOK_C } };

    const bool ok = before == want_before && inside == want_inside && after == want_after;
    printf("%s: %s\n", name, ok ? "OK" : "FAIL");
    if (!ok) {
        printf("  text before: %s(expected %s)\n", show(before).c_str(), show(want_before).c_str());
        printf("  image:       %s(expected %s)\n", show(inside).c_str(), show(want_inside).c_str());
        printf("  text after:  %s(expected %s)\n", show(after).c_str(), show(want_after).c_str());
    }
    return ok ? 0 : 1;
}

} // namespace

int main() {
    int failures = 0;
    try {
        failures += check("PLE model, its image token",           16, 77, 77);
        failures += check("PLE model, no image token in the file", 16,  0, EOS);
        failures += check("model without PLE",                      0, 77, NUL);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
