#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "ggml-backend-impl.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <numeric>

static std::atomic<long> fail_after{-1};
static std::atomic<size_t> allocations{0};
void * operator new(size_t bytes) {
    ++allocations;
    const auto remaining = fail_after.load();
    if (remaining == 0) { throw std::bad_alloc(); }
    if (remaining > 0) { --fail_after; }
    if (auto * result = std::malloc(bytes ? bytes : 1)) { return result; }
    throw std::bad_alloc();
}
void operator delete(void * value) noexcept { std::free(value); }
void * operator new[](size_t bytes) { return ::operator new(bytes); }
void operator delete[](void * value) noexcept { ::operator delete(value); }
#if defined(__cpp_sized_deallocation)
void operator delete(void * value, size_t) noexcept { ::operator delete(value); }
void operator delete[](void * value, size_t) noexcept { ::operator delete(value); }
#endif
static void require(bool condition, const char * message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", message); std::abort(); }
}
static llama_ubatch batch(std::vector<llama_pos> positions, llama_seq_id seq = 0) {
    llama_ubatch result{};
    result.data = std::make_shared<llama_ubatch::data_t>();
    auto & data = *result.data;
    data.pos = std::move(positions);
    const auto n = data.pos.size();
    data.n_seq_id.assign(n, 1);
    data.seq_id_data.assign(n, seq);
    data.seq_id.resize(n);
    data.token.resize(n);
    data.seq_id_unq = {seq};
    for (size_t i = 0; i < n; ++i) { data.seq_id[i] = &data.seq_id_data[i]; data.token[i] = 100 + data.pos[i]; }
    result.b_equal_seqs = 1;
    result.n_tokens = result.n_seq_tokens = n;
    result.n_seqs = result.n_seqs_unq = result.n_pos = 1;
    result.pos = data.pos.data(); result.token = data.token.data();
    result.n_seq_id = data.n_seq_id.data(); result.seq_id = data.seq_id.data();
    result.seq_id_unq = data.seq_id_unq.data();
    return result;
}
static llama_kv_cache::slot_info slot(std::vector<uint32_t> indices, int stream = 0) {
    return {uint32_t(stream), uint32_t(stream), {stream}, {std::move(indices)}};
}
static void require_prefix(const llama_kv_cache & kv) {
    require(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 10, "prefix metadata changed");
    auto query = batch({11});
    std::vector<llama_token> previous;
    kv.get_prev_tokens(query, 3, previous);
    require(previous == std::vector<llama_token>({108, 109, 110}), "Engram token metadata changed");
}
static void cells_partial_insert_oom() {
    llama_kv_cells cells;
    cells.resize(4); cells.pos_set(0, 1); cells.seq_add(0, 0); cells.seq_add(0, 1);
    cells.ext_set(0, {2, 3, 42});
    for (bool fail_sequence : {false, true}) {
        auto saved = cells.save_metadata({0, 1, 0});
        cells.rm(0);
        bool refused = false;
        if (fail_sequence) { cells.pos_set(0, 2); }
        fail_after = 0;
        try { if (fail_sequence) { cells.seq_add(0, 0); } else { cells.pos_set(0, 2); } }
        catch (const std::bad_alloc &) { refused = true; }
        const auto before = allocations.load();
        const bool restored = cells.restore_metadata(saved);
        const auto after = allocations.load();
        fail_after = -1;
        require(refused && restored && before == after, "partial insert undo allocated or failed");
        require(cells.get_used() == 1 && cells.seq_pos_max(0) == 1 && cells.seq_pos_max(1) == 1,
                "shared sequence indexes not restored");
        require(cells.seq_pos_tok_le(0, 2) == 42, "cell ext token not restored");
    }
}
static std::vector<llama_pos> span(llama_pos first, llama_pos count) {
    std::vector<llama_pos> result(count);
    std::iota(result.begin(), result.end(), first);
    return result;
}
static std::vector<uint32_t> cells_of(const std::vector<llama_pos> & positions) {
    return std::vector<uint32_t>(positions.begin(), positions.end());
}
static bool same_recurrent(const llama_memory_recurrent & mem, const llama_memory_recurrent::metadata_undo & saved) {
    if (mem.head != saved.head || mem.used != saved.used || mem.n != saved.n || mem.rs_z != saved.rs_z ||
            mem.cells.size() != saved.cells.size() || mem.rs_idx != saved.rs_idx) { return false; }
    for (size_t i = 0; i < mem.cells.size(); ++i) {
        const auto & a = mem.cells[i];
        const auto & b = saved.cells[i];
        if (a.pos != b.pos || a.src != b.src || a.src0 != b.src0 || a.tail != b.tail || a.rs_max != b.rs_max ||
                a.seq_id != b.seq_id) {
            return false;
        }
    }
    return true;
}
static void require_named(bool condition, const char * name, const char * message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s: %s\n", name, message); std::abort(); }
}
// A prompt ubatch whose graph gets no memory is undone and split again (prefill_refit). Each allocation the
// capture and the apply make fails in turn, then none fails: the undo must succeed, allocate nothing, and leave
// the caches as they were.
static void undo_every_failure(const char * name, const std::function<std::unique_ptr<llama_memory_context_i>()> & make,
                               const std::function<bool()> & unchanged) {
    size_t total = 0;
    {
        auto context = make();
        const auto start = allocations.load();
        require_named(context->apply_precompute(), name, "apply failed");
        total = allocations.load() - start;
        require_named(context->cancel_precompute() && unchanged(), name, "undo after a full apply failed");
    }
    for (size_t budget = 0; budget <= total + 1; ++budget) {
        auto context = make();
        fail_after = (long) budget;
        try { (void) context->apply_precompute(); } catch (const std::bad_alloc &) {}
        fail_after = 0;
        const auto a = allocations.load();
        const bool undone = context->cancel_precompute();
        const auto b = allocations.load();
        fail_after = -1;
        require_named(undone && a == b, name, "undo allocated or failed");
        require_named(unchanged(), name, "caches changed after the undo");
    }
}
// Qwen3.6 and the other hybrid models: a prompt from position 0 (nothing reused) and one after a kept prefix.
static void recurrent_and_hybrid_undo(llama_model & model) {
    for (const bool prefix : {false, true}) {
        const auto first  = prefix ? span(0, 11) : std::vector<llama_pos>();
        const auto prompt = prefix ? span(11, 10) : span(0, 10);
        const llama_pos last = prefix ? 10 : -1;

        llama_memory_recurrent recr(model, GGML_TYPE_F32, GGML_TYPE_F32, false, 1, 1, 0, {});
        if (prefix) { require(recr.find_slot(batch(first)), "recurrent prefix"); }
        const auto recr_saved = recr.save_metadata();
        undo_every_failure("recurrent",
            [&] { return std::make_unique<llama_memory_recurrent_context>(&recr, std::vector<llama_ubatch>{batch(prompt)}); },
            [&] { return same_recurrent(recr, *recr_saved) && recr.seq_pos_max(0) == last; });

        llama_memory_hybrid hybrid(model, GGML_TYPE_F32, GGML_TYPE_F32, false, 32, 1, 0, LLAMA_SWA_TYPE_NONE,
                                   GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, false, true);
        if (prefix) {
            hybrid.get_mem_attn()->apply_ubatch(slot(cells_of(first)), batch(first));
            require(hybrid.get_mem_recr()->find_slot(batch(first)), "hybrid recurrent prefix");
        }
        const auto hybrid_saved = hybrid.get_mem_recr()->save_metadata();
        undo_every_failure("hybrid",
            [&] { return std::make_unique<llama_memory_hybrid_context>(&hybrid,
                      llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))}, std::vector<llama_ubatch>{batch(prompt)}); },
            [&] { return same_recurrent(*hybrid.get_mem_recr(), *hybrid_saved) &&
                      hybrid.get_mem_attn()->seq_pos_max(0) == last && hybrid.get_mem_recr()->seq_pos_max(0) == last; });

        llama_memory_hybrid_iswa iswa(model, GGML_TYPE_F32, GGML_TYPE_F32, false, true, 32, 16, 1,
                                      GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, false, true);
        auto * base = iswa.get_mem_attn()->get_base();
        auto * swa  = iswa.get_mem_attn()->get_swa();
        if (prefix) {
            base->apply_ubatch(slot(cells_of(first)), batch(first));
            swa->apply_ubatch(slot(cells_of(first)), batch(first));
            require(iswa.get_mem_recr()->find_slot(batch(first)), "hybrid iswa recurrent prefix");
        }
        const auto iswa_saved = iswa.get_mem_recr()->save_metadata();
        const llama_pos swa_min = swa->seq_pos_min(0);
        undo_every_failure("hybrid iswa",
            [&] { return std::make_unique<llama_memory_hybrid_iswa_context>(&iswa,
                      llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))},
                      llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))}, std::vector<llama_ubatch>{batch(prompt)}); },
            [&] { return same_recurrent(*iswa.get_mem_recr(), *iswa_saved) && base->seq_pos_max(0) == last &&
                      swa->seq_pos_max(0) == last && swa->seq_pos_min(0) == swa_min; });

        // qwen4exp: the indexer cache and the pool layout too
        model.hparams.indexer_kpool = 2;
        llama_memory_hybrid_idx idx(model, GGML_TYPE_F32, GGML_TYPE_F32, false, 32, 1, 0, LLAMA_SWA_TYPE_NONE,
                                    GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, false, true, nullptr, nullptr,
                                    [](int32_t) { return true; });
        model.hparams.indexer_kpool = 0;
        require(idx.get_mem_idx() != nullptr && idx.get_kpool() == 2, "indexer cache setup");
        if (prefix) {
            idx.get_mem_attn()->apply_ubatch(slot(cells_of(first)), batch(first));
            idx.get_mem_idx()->apply_ubatch(slot(cells_of(first)), batch(first));
            require(idx.get_mem_recr()->find_slot(batch(first)), "hybrid idx recurrent prefix");
            (void) idx.kpool_layout_update();
        }
        const auto idx_saved = idx.get_mem_recr()->save_metadata();
        const auto make_idx = [&] { return std::make_unique<llama_memory_hybrid_idx_context>(&idx,
            llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))},
            llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))}, std::vector<llama_ubatch>{batch(prompt)}); };
        undo_every_failure("hybrid idx", make_idx,
            [&] { return same_recurrent(*idx.get_mem_recr(), *idx_saved) && idx.get_mem_attn()->seq_pos_max(0) == last &&
                      idx.get_mem_idx()->seq_pos_max(0) == last; });
        // the dropped layout is rebuilt from the restored cells when the prompt is applied again
        auto applied = make_idx();
        require(applied->apply_precompute(), "hybrid idx apply after an undo");
        applied->submit_precompute();
        require(idx.get_mem_idx()->seq_pos_max(0) == prompt.back(), "hybrid idx apply after an undo did not publish");
    }
}

// The refit's ubatch search, whatever probe it ends on: the graph left reserved is the one of the size it returns.
// Under live non-monotonic OS/device memory, if re-reserving the discovered ceiling fails, search falls back downward
// to the largest size that still fits (or 0 if nothing fits) instead of failing immediately.
static void refit_search_holds_selected() {
    struct search_case { uint32_t target, fits; bool again; uint32_t expect; const char * name; };
    for (const auto & c : {search_case{48040, 25856, true, 25856, "ends refused"},
                           search_case{35418, 18432, true, 18432, "ends accepted"},
                           search_case{48040, 25856, false, 25600, "second reserve refused falls back"}}) {
        uint32_t held = 0, last = 0;
        bool reserved_fits = false;
        const uint32_t got = llama_prefill_ubatch_search(c.target, 1, [&](uint32_t n) {
            bool ok = n <= c.fits && !(n == c.fits && reserved_fits && !c.again);
            reserved_fits = reserved_fits || (ok && n == c.fits);
            held = ok ? n : 0;
            last = n;
            return ok;
        });
        require_named(got == c.expect, c.name, "search selected another size");
        require_named(got == 0 || (held == got && last == got), c.name, "the graph held is not the selected size's");
    }

    // Non-monotonic headroom drop mid-search: ceiling drops from 25856 to 12000 once 25856 is probed.
    {
        uint32_t limit = 25856, held = 0, last = 0;
        bool dropped = false;
        const uint32_t got = llama_prefill_ubatch_search(48040, 1, [&](uint32_t n) {
            const bool ok = n <= limit;
            if (ok && n == 25856 && !dropped) {
                limit = 12000;
                dropped = true;
            }
            held = ok ? n : 0;
            last = n;
            return ok;
        });
        require_named(got == 11776, "mid-search drop", "search did not converge to dropped ceiling");
        require_named(held == got && last == got, "mid-search drop", "held reservation mismatch");
    }

    // Non-monotonic total exhaustion: after initial ceiling succeeds, even ubatch=1 refuses.
    {
        uint32_t limit = 25856, held = 0;
        bool dropped = false;
        const uint32_t got = llama_prefill_ubatch_search(48040, 1, [&](uint32_t n) {
            const bool ok = n <= limit;
            if (ok && n == 25856 && !dropped) {
                limit = 0;
                dropped = true;
            }
            held = ok ? n : 0;
            return ok;
        });
        require_named(got == 0 && held == 0, "total exhaustion", "expected 0 when all smaller sizes fail");
    }

    // Non-monotonic drop down to 1-token fallback.
    {
        uint32_t limit = 25856, held = 0, last = 0;
        bool dropped = false;
        const uint32_t got = llama_prefill_ubatch_search(48040, 1, [&](uint32_t n) {
            const bool ok = n <= limit;
            if (ok && n == 25856 && !dropped) {
                limit = 1;
                dropped = true;
            }
            held = ok ? n : 0;
            last = n;
            return ok;
        });
        require_named(got == 1 && held == 1 && last == 1, "drop to 1-token", "failed to fall back to 1 token");
    }

    // Continuous adversarial headroom drain on every probe: must terminate in O(log target) probes
    // and hold the returned size.
    {
        uint32_t limit = 30000, held = 0, last = 0, probes = 0;
        const uint32_t got = llama_prefill_ubatch_search(65536, 1, [&](uint32_t n) {
            ++probes;
            const bool ok = n <= limit;
            limit = limit > 800 ? limit - 800 : 1024;
            held = ok ? n : 0;
            last = n;
            return ok;
        });
        require_named(got > 0 && held == got && last == got, "continuous drain", "did not hold returned size");
        require_named(probes <= 48, "continuous drain", "probe count was not O(log target)");
    }
}

static void resident_prefill_ubatch_and_homes_protection() {
    // Unheld-aware ubatch target: cap causal prompts at 2048 when zero routed layers are unheld,
    // keep the full configured ubatch whenever any routed layer is unheld or attention is non-causal.
    require(llama_prefill_target_ubatch(16384, 32768, 1, /*causal=*/true, /*unheld=*/0) == 2048,
            "fully resident causal long prompt should cap at 2048");
    require(llama_prefill_target_ubatch(0, 32768, 1, true, 0) == 2048,
            "unspecified token count with zero unheld layers should cap at 2048");
    require(llama_prefill_target_ubatch(1024, 32768, 1, true, 0) == 1024,
            "short resident prompt should keep its exact token count");
    require(llama_prefill_target_ubatch(16384, 512, 1, true, 0) == 512,
            "resident cap must not raise a smaller configured ubatch");
    require(llama_prefill_target_ubatch(16384, 32768, 256, true, 0) == 2048,
            "resident cap must align with dividing granularity");
    require(llama_prefill_target_ubatch(16384, 32768, 300, true, 0) == 1800,
            "resident cap must round down to a granularity multiple");
    require(llama_prefill_target_ubatch(16384, 32768, 4096, true, 0) == 4096,
            "resident cap must respect granularity larger than 2048");
    require(llama_prefill_target_ubatch(16384, 32768, 1, /*causal=*/false, 0) == 16384,
            "non-causal prompt must never split below requested tokens");
    require(llama_prefill_target_ubatch(16384, 32768, 1, true, /*unheld=*/1) == 16384,
            "any unheld routed layer must preserve one-pass ubatch amortization");
    require(llama_prefill_target_ubatch(16384, 32768, 1, true, /*unheld=*/40) == 16384,
            "spilled model must preserve full configured ubatch");

    // Refit-before-evict predicate: protect GPU-homed expert layers while a refittable causal prompt
    // exceeds the 512-token floor, and allow elastic eviction once ubatch <= 512 or outside refit.
    require(llama_prefill_refit_protects_homes(true, true, true, true, 16384, 1ULL << 30),
            "16K refittable prompt with homed experts must protect homes");
    require(llama_prefill_refit_protects_homes(true, true, true, true, 513, 1),
            "513-token refittable prompt must protect homes");
    require(!llama_prefill_refit_protects_homes(true, true, true, true, 512, 1ULL << 30),
            "512-token floor must allow evicting homed experts if needed");
    require(!llama_prefill_refit_protects_homes(true, true, true, true, 256, 1ULL << 30),
            "below-floor prompt must allow eviction");
    require(!llama_prefill_refit_protects_homes(true, true, true, true, 16384, 0),
            "no held expert bytes needs no homes protection");
    require(!llama_prefill_refit_protects_homes(false, true, true, true, 16384, 1ULL << 30),
            "decode step must allow eviction");
    require(!llama_prefill_refit_protects_homes(true, false, true, true, 16384, 1ULL << 30),
            "non-actual-shape reserve must allow eviction");
    require(!llama_prefill_refit_protects_homes(true, true, false, true, 16384, 1ULL << 30),
            "already-reserved prompt pass must allow eviction");
    require(!llama_prefill_refit_protects_homes(true, true, true, false, 16384, 1ULL << 30),
            "non-causal prompt cannot refit smaller ubatch and must allow eviction");

    // End-to-end refit search simulation:
    // Case A: GPU has room for ubatch <= 2048 alongside 4 homed layers -> shrinks to 2048 with 0 evictions.
    {
        size_t held_layers = 4;
        size_t evictions = 0;
        const size_t layer_bytes = 512ULL << 20;
        const size_t base_free = 1024ULL << 20; // fits 2048 tokens (512 KiB/token = 1024 MiB)
        const uint32_t got = llama_prefill_ubatch_search(16384, 1, [&](uint32_t n) {
            const size_t need = size_t(n) * (512ULL << 10);
            const size_t avail = base_free + (4 - held_layers) * layer_bytes;
            if (need <= avail) {
                return true;
            }
            if (!llama_prefill_refit_protects_homes(true, true, true, true, n, held_layers * layer_bytes) &&
                    held_layers > 0) {
                --held_layers;
                ++evictions;
                return need <= base_free + (4 - held_layers) * layer_bytes;
            }
            return false;
        });
        require(got == 2048 && held_layers == 4 && evictions == 0,
                "refit-first search should shrink oversized prompt to 2048 with zero expert evictions");
    }

    // Case B: Tight KV cache leaves room for only 128 MiB -> probes > 512 refuse with 0 evictions,
    // and probe 512 evicts one tail layer to succeed rather than collapsing to ubatch=1.
    {
        size_t held_layers = 4;
        size_t evictions = 0;
        const size_t layer_bytes = 512ULL << 20;
        const size_t base_free = 128ULL << 20; // 512 tokens needs 256 MiB -> requires evicting 1 layer
        const uint32_t got = llama_prefill_ubatch_search(16384, 1, [&](uint32_t n) {
            const size_t need = size_t(n) * (512ULL << 10);
            const size_t avail = base_free + (4 - held_layers) * layer_bytes;
            if (need <= avail) {
                return true;
            }
            if (!llama_prefill_refit_protects_homes(true, true, true, true, n, held_layers * layer_bytes) &&
                    held_layers > 0) {
                --held_layers;
                ++evictions;
                return need <= base_free + (4 - held_layers) * layer_bytes;
            }
            return false;
        });
        require(got >= 512 && held_layers == 3 && evictions == 1,
                "tight KV search should refuse >512 probes without eviction and evict one tail layer at floor");
    }

    // One-shot estimator & chunk-boundary snapping (e.g. 2669 tokens @ 0.263 MiB/tok):
    // 2048 fails (needed ~538.6 MiB); with 255 MiB available, raw = floor(0.95*2048*255/538.6) = 921
    // -> snaps to 896 (3 balanced chunks: ceil(2669/896)=3) and reserves in 1 single probe!
    {
        const uint64_t needed = uint64_t(2048.0 * 0.263 * 1048576.0);
        const uint64_t avail  = uint64_t(255.0 * 1048576.0);
        const uint32_t est = llama_prefill_estimate_ubatch(2048, 2669, 1, avail, needed, 128);
        require(est == 896, "2669-token 255 MiB estimate should pick 896 (3 chunks, not 768 = 4 chunks)");
        uint32_t probes = 0;
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 2669;
        hint.initial_probe         = est;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        const uint32_t got = llama_prefill_ubatch_search(2048, 1, [&](uint32_t n) {
            ++probes;
            return n <= 960;
        }, hint);
        require(got == 896 && probes == 1, "guided search lands on 896 in 1 probe");
    }

    // A repeat failure can give no useful estimate or suggest a needlessly tiny pass.
    for (uint32_t initial : {0u, 106u, 16128u}) {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens = 23520;
        hint.initial_probe = initial;
        hint.min_step = 128;
        hint.target_already_failed = hint.repeated_refit = true;
        uint32_t probes = 0;
        const uint32_t got = llama_prefill_ubatch_search(16256, 1, [&](uint32_t) { ++probes; return true; }, hint);
        require(got == 8064 && probes == 1, "repeated real-graph refusal must back off geometrically");
    }

    const uint64_t bytes_per_row = 512ULL << 10;
    // Synthetic 4 GiB UMA heap. The Q3_K pass holds 8,192,000 bytes at 256 rows
    // and 4,915,200 at 128. Releasing it is temporary, trimming other caches is not.
    const auto pass_bytes = [](uint32_t rows) { return rows > 1 ? 1638400u + rows * 25600u : 0u; };
    struct refit_case { uint32_t target, room_mib, trim_mib, expected; };
    for (const auto c : {refit_case{256, 68, 0, 114}, refit_case{128, 34, 0, 55}, refit_case{256, 68, 8, 128}}) {
        const size_t headroom = size_t(256) << 20;
        const size_t capacity = headroom + (size_t(c.room_mib) << 20);
        size_t available = capacity - pass_bytes(c.target);
        ggml_backend_device device{};
        device.context = &available;
        device.iface.get_memory = [](ggml_backend_dev_t dev, size_t * free, size_t * total) {
            *total = size_t(4) << 30;
            *free = *static_cast<size_t *>(dev->context);
        };
        uint64_t keep = headroom;
        llama_prefill_rollback_pass(&device, keep, [&]() { available += pass_bytes(c.target); });
        require(available == capacity, "refit must release the entire failed pass");
        available += size_t(c.trim_mib) << 20;
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens = c.target;
        hint.min_step = 128;
        hint.target_already_failed = true;
        hint.initial_probe = llama_prefill_estimate_ubatch(c.target, c.target, 1,
                available - keep, c.target * bytes_per_row, hint.min_step);
        uint32_t probes = 0;
        const uint32_t got = llama_prefill_ubatch_search(c.target, 1, [&](uint32_t n) {
            ++probes;
            return n * bytes_per_row + pass_bytes(n) <= available - headroom;
        }, hint);
        require(got == c.expected && probes == 1, "refit must credit real cache gains but reserve space for the pass");
    }
    {
        uint64_t keep = 0;
        bool released = false;
        llama_prefill_rollback_pass(nullptr, keep, [&]() { released = true; });
        require(released && keep == 0, "host refusals must roll back even without device telemetry");
    }

    // The geometric probe can fail even though the measured estimate below one search step fits.
    for (uint32_t target : {256u, 16256u}) {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens = target == 256 ? 3840 : 23520;
        hint.min_step = 128;
        hint.target_already_failed = hint.repeated_refit = true;
        hint.initial_probe = llama_prefill_estimate_ubatch(target, hint.requested_tokens, 1,
                56ULL << 20, target * bytes_per_row, hint.min_step);
        std::vector<uint32_t> probes;
        const uint32_t got = llama_prefill_ubatch_search(target, 1, [&](uint32_t n) {
            probes.push_back(n);
            return n <= 112;
        }, hint);
        require(got == 106 && probes == std::vector<uint32_t>{target / 256 * 128, 106},
                "a rejected half-size probe must preserve a usable sub-step estimate");
        require(llama_prefill_ubatch_search(target, 1, [](uint32_t) { return false; }, hint) == 0,
                "report failure when even one row is refused");
    }

    // Admitting a refitted batch clears only that probe, even when the next graph is the same size.
    {
        llama_prefill_refit_state state;
        state.trimmed = true;
        state.probed_ubatch = 16256;
        require(state.repeated(16256) && !state.repeated(8192), "only a refused stand-in is a repeat");
        state.admitted();
        require(state.trimmed, "successful admission must keep the per-request trim history");
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens = 23520;
        hint.min_step = 128;
        hint.target_already_failed = true;
        hint.repeated_refit = state.repeated(16256);
        hint.initial_probe = llama_prefill_estimate_ubatch(16256, hint.requested_tokens, 1,
                16000 * bytes_per_row, 16256 * bytes_per_row, hint.min_step);
        uint32_t probes = 0;
        const uint32_t got = llama_prefill_ubatch_search(16256, 1, [&](uint32_t n) {
            ++probes;
            return n <= 16000;
        }, hint);
        require(got == 11776 && probes == 1, "a fresh refusal after admission must use current telemetry");
    }

    // Chunk boundary beats step=128 when it cuts chunk count (2669 tokens: ceil(2669/2)=1335 -> 1344).
    {
        const uint32_t est = llama_prefill_estimate_ubatch(2048, 2669, 1, 700, 1000, 128);
        require(est == 1344, "estimator should pick 1344 (2 chunks) over 1280 (3 chunks)");
    }

    // Slight linear overestimate (1344 fails when limit=1000) steps down directly to 896 (3 chunks) in 2 probes.
    {
        uint32_t probes = 0;
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 2669;
        hint.initial_probe         = 1344;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        const uint32_t got = llama_prefill_ubatch_search(2048, 1, [&](uint32_t n) {
            ++probes;
            return n <= 1000;
        }, hint);
        require(got == 896 && probes == 2, "slight overestimate steps down to 3-chunk boundary 896 in 2 probes");
    }

    // Must not drop across LLAMA_PREFILL_REFIT_HOMES_FLOOR (512) solely to shrink same-chunk balance.
    {
        // raw = floor(0.95 * 2048 * 340 / 1000) = 661 -> snapped = 640 (> 512, 4 chunks for 2000),
        // whereas ceil(2000/4) = 500 -> aligned 512 (<= 512). Keep 640 to protect GPU-homed experts.
        const uint32_t est = llama_prefill_estimate_ubatch(2048, 2000, 1, 340, 1000, 128);
        require(est == 640, "estimator must keep 640 rather than crossing 512 homes-protection floor");
    }

    // Non-power-of-two granularity respected by estimator.
    {
        const uint32_t est = llama_prefill_estimate_ubatch(2400, 5000, 300, 550, 1000, 128);
        require(est > 0 && est % 300 == 0 && est < 2400, "estimator preserves exact granularity alignment");
    }
}

// The passes of a prompt whose graphs take from the experts' RAM cache.
static void prompt_passes_beside_ram_cache() {
    constexpr uint64_t GiB = 1ULL << 30;
    constexpr uint32_t rows = 131072;
    // 256 KiB a token, 2 GiB for the least a pass may have; a drive that reads the graph bytes of 18 tokens while a pass
    // computes one: half of that, less the one its own graph displaces, leaves 8 for the experts
    constexpr double token_bytes = 256 << 10, token_us = 1000, fast = 18 * token_bytes / token_us;
    const auto pass = [&](uint64_t cache, uint64_t read, double drive, double us, uint32_t granularity) {
        return llama_prefill_pass_beside_cache({ cache, read, drive, token_bytes, us }, rows, 0, granularity);
    };
    require(pass(40 * GiB, 0, fast, token_us, 1) == rows / 4,
            "a pass's graph must keep to a quarter of the cache, the passes equal"); // 40960 tokens' graph, less a twentieth
    require(pass(88 * GiB, 0, fast, token_us, 1) == rows, "half as many tokens more than a pass may have must go in one");
    require(pass(8 * GiB, 120 * GiB, fast, token_us, 1) == 43712, // 61440 tokens, less a twentieth, in equal passes
            "a pass must last twice as long as the drive takes for its reads");
    require(pass(4 * GiB, 8 * GiB, fast, token_us, 1) == 7744, "beside a small cache a pass must keep the least length's tokens");
    require(pass(4 * GiB, 8 * GiB, fast, token_us, 96) % 96 == 0, "passes must keep to the model's granularity");
    require(pass(8 * GiB, 120 * GiB, fast / 4, token_us, 1) == rows && pass(8 * GiB, 120 * GiB, fast / 10, token_us, 1) == rows,
            "a drive too slow for shorter passes must leave the prompt whole");
    require(pass(8 * GiB, 120 * GiB, 0, token_us, 1) == rows, "a drive nobody has measured must leave the prompt whole");
    require(pass(8 * GiB, 120 * GiB, fast, 0, 1) ==
                pass(8 * GiB, 120 * GiB, fast, token_bytes / LLAMA_PREFILL_GRAPH_BYTES_PER_US, 1),
            "before a long pass its time must come from its graph");
    require(pass(0, 60 * GiB, fast, token_us, 1) == rows, "without a RAM cache there is nothing to leave");
    require(llama_prefill_pass_beside_cache({ 40 * GiB, 0, fast, 0, token_us }, rows, 0, 1) == rows,
            "a graph nobody has priced must leave the prompt whole");
    const auto next = [&](uint32_t left, uint32_t previous) { // passes of at most 40960 tokens
        return llama_prefill_pass_beside_cache({ 40 * GiB, 0, fast, token_bytes, token_us }, left, previous, 1);
    };
    require(next(98304, 32768) == 32768 && next(50000, 32768) == 32768 && next(20000, 32768) == 20000,
            "equal passes must go on to the end, though the rest would go in one by itself");
    require(next(50000, 45000) == 45000 && next(30000, 45000) == 30000,
            "passes that became a little too long must stay, or the rest would go in much shorter ones");
    require(next(100000, 65536) == 33344 && next(50000, 65536) == 50000, "much too long ones must give way to shorter equal ones");

    // First long prompts on an M3 Ultra as its log gave them, and the passes that read each within a tenth of its fastest.
    const struct { const char * what; uint32_t tokens; double graph_kib, cache_mib, read_mib, drive_gbps; uint32_t least, most; }
    measured[] = {
        { "Qwen3.8 Flash Next, 48 GiB", 104173, 317.9, 43028.2,  19371.8,  9.8,  8192, 65536 },
        { "Qwen3.8 Flash Next, 24 GiB",  64735, 317.9, 18358.6,  44041.4, 10.6,  8192, 16384 },
        { "Qwen4 35B-A3B, 28 GiB",      104171, 287.5, 20714.6,   8661.4,  6.7,  8192, 32768 },
        { "Qwen4 35B-A3B, 12 GiB",      104171, 254.3,  7546.6,  25093.4,  6.9,  8192, 65536 },
        { "DeepSeek V4.1 Flash, 64 GiB", 65161, 723.0, 63679.7, 211720.3, 12.8,  8192, 32768 },
        { "DeepSeek V4.1 Flash, 32 GiB", 65161, 723.0, 30915.3, 244484.7, 11.9, 14336, 18432 },
    };
    for (const auto & m : measured) {
        const auto bytes = [](double mib) { return uint64_t(mib * 1048576.0); };
        const uint32_t ubatch = llama_prefill_pass_beside_cache({ bytes(m.cache_mib), bytes(m.read_mib), m.drive_gbps * 1e3,
            m.graph_kib * 1024.0, 0 }, m.tokens, 0, 1);
        require(ubatch >= m.least && ubatch <= m.most, m.what);
    }
}

int main() {
    cells_partial_insert_oom();
    refit_search_holds_selected();
    resident_prefill_ubatch_and_homes_protection();
    prompt_passes_beside_ram_cache();
    llama_model model(llama_model_default_params());
    model.hparams = {};
    model.arch = LLM_ARCH_LLAMA;
    model.hparams.n_swa = 4;
    model.hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    model.hparams.n_embd_head_k_full = 8;
    model.hparams.n_embd_head_v_full = 8;
    model.hparams.indexer_head_size = 4;
    llama_kv_cache kv(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true, 32, 2, 1,
                      4, LLAMA_SWA_TYPE_STANDARD, {}, {});
    auto prefix = batch({0,1,2,3,4,5,6,7,8,9,10});
    kv.apply_ubatch(slot({0,1,2,3,4,5,6,7,8,9,10}), prefix);
    kv.seq_cp(0, 1, 0, 4); // shared rows outside the overwritten slot
    auto overwrite = batch({11});
    const auto overwrite_slot = slot({6});
    auto saved = kv.save_ubatch_metadata(overwrite_slot);
    require(saved->streams.size() == 1 && saved->streams[0].second.rows.size() == 7,
            "purge outside written slot was not captured");
    kv.apply_ubatch(overwrite_slot, overwrite);
    require(kv.seq_pos_min(0) == 7 && kv.seq_pos_max(0) == 11, "actual overwrite did not purge");
    fail_after = 0;
    const auto before = allocations.load();
    const bool restored = kv.restore_ubatch_metadata(*saved);
    const auto after = allocations.load();
    fail_after = -1;
    require(restored && before == after, "real KV undo allocated");
    require_prefix(kv);
    require(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3, "shared purged sequence changed");

    // Exercise every capture allocation plus the first two actual index insert
    // failures. The failing batch overwrites an existing prefix position.
    llama_kv_cache_context measure(&kv, {overwrite_slot}, {overwrite});
    const auto start = allocations.load();
    require(measure.save_precompute(), "capture unavailable");
    const auto capture_allocations = allocations.load() - start;
    measure.discard_precompute();
    for (size_t budget = 0; budget <= capture_allocations + 3; ++budget) {
        llama_kv_cache_context context(&kv, {overwrite_slot}, {overwrite});
        fail_after = budget;
        try { (void) context.apply_precompute(); } catch (const std::bad_alloc &) {}
        fail_after = 0;
        const auto a = allocations.load();
        const bool undone = context.cancel_precompute();
        const auto b = allocations.load();
        fail_after = -1;
        require(undone && a == b, "capture/apply OOM cancellation was not allocation-free");
        require_prefix(kv);
    }
    // A two-stream write may purge different ranges in each stream.
    llama_kv_cache split(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, false, 32, 2, 1,
                         4, LLAMA_SWA_TYPE_STANDARD, {}, {});
    split.apply_ubatch(slot({0,1,2,3,4,5,6,7,8,9,10}, 0), prefix);
    split.apply_ubatch(slot({0,1,2,3,4,5,6,7,8,9,10}, 1), batch({0,1,2,3,4,5,6,7,8,9,10}, 1));
    auto dual = batch({11,11});
    dual.data->seq_id_data[1] = 1;
    const llama_kv_cache::slot_info dual_slot{0, 1, {0,1}, {{6},{4}}};
    auto dual_saved = split.save_ubatch_metadata(dual_slot);
    split.apply_ubatch(dual_slot, dual);
    fail_after = 0;
    const auto dual_before = allocations.load();
    const bool dual_restored = split.restore_ubatch_metadata(*dual_saved);
    const auto dual_after = allocations.load();
    fail_after = -1;
    require(dual_restored && dual_before == dual_after && split.seq_pos_min(0) == 0 &&
            split.seq_pos_max(0) == 10 && split.seq_pos_min(1) == 0 && split.seq_pos_max(1) == 10,
            "multi-stream purge restoration failed");

    // Force prepare's own speculative write to overwrite a non-oldest SWA
    // cell, purging other cells outside its selected slot. Every allocation
    // failure must restore both the original slot and all purged positions.
    llama_kv_cache planning(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true, 32, 2, 1,
                            4, LLAMA_SWA_TYPE_STANDARD, {}, {});
    std::vector<llama_pos> reordered{7,0,1,2,3,4,5,6};
    std::vector<uint32_t> all_indices;
    for (int i = 8; i < 32; ++i) { reordered.push_back(i); }
    for (uint32_t i = 0; i < 32; ++i) { all_indices.push_back(i); }
    planning.apply_ubatch(slot(all_indices), batch(reordered));
    const std::vector<llama_ubatch> wrap_plan{batch({32}), batch({33})};
    const auto plan_start = allocations.load();
    require(planning.prepare(wrap_plan).size() == 2, "wrap prepare failed");
    const auto plan_allocations = allocations.load() - plan_start;
    for (size_t budget = 0; budget <= plan_allocations; ++budget) {
        fail_after = budget;
        try { (void) planning.prepare(wrap_plan); } catch (const std::bad_alloc &) {}
        fail_after = -1;
        require(planning.seq_pos_min(0) == 0 && planning.seq_pos_max(0) == 31,
                "prepare purge/exception changed prefix");
        std::vector<llama_token> tokens;
        planning.get_prev_tokens(wrap_plan[0], 32, tokens);
        for (int i = 0; i < 32; ++i) { require(tokens[i] == 100+i, "prepare purge lost token metadata"); }
    }
    // A submitted ubatch has no metadata-only restore path.
    llama_kv_cache_context submitted(&kv, {slot({11})}, {overwrite});
    require(submitted.apply_precompute(), "submit setup");
    submitted.submit_precompute();
    require(!submitted.cancel_precompute() && kv.seq_pos_max(0) == 11, "submitted work was metadata-rolled back");

    // Real compound DSV4 raw context: base and direct SWA publish together;
    // even a late snapshot OOM must leave both prefixes unchanged.
    llama_kv_cache_iswa raw(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true,
                            false, 32, 2, 4, 1, {}, {});
    for (auto * cache : {raw.get_base(), raw.get_swa()}) {
        cache->apply_ubatch(slot({0,1}), batch({0,1}));
    }
    const auto append = batch({2});
    const auto append_slot = slot({2});
    for (size_t budget = 0; budget < 28; ++budget) {
        llama_kv_cache_dsv4_raw_context context(&raw, {append_slot}, {append_slot}, {append_slot}, {append}, {append});
        fail_after = budget;
        try { (void) context.apply_precompute(); } catch (const std::bad_alloc &) {}
        fail_after = 0;
        const auto a = allocations.load();
        const bool undone = context.cancel_precompute();
        const auto b = allocations.load();
        fail_after = -1;
        require(undone && a == b, "compound raw undo allocated or failed");
        require(raw.get_base()->seq_pos_max(0) == 1 && raw.get_swa()->seq_pos_max(0) == 1,
                "compound raw snapshot/apply OOM changed prefix");
    }
    // prepare's speculative apply also restores overwritten/purged metadata
    // on exceptions, rather than leaving its simulation published.
    const std::vector<llama_ubatch> planned = {append, batch({3})};
    for (size_t budget = 0; budget < 65; ++budget) {
        fail_after = budget;
        try { (void) raw.get_swa()->prepare(planned); } catch (const std::bad_alloc &) {}
        fail_after = -1;
        require(raw.get_swa()->seq_pos_max(0) == 1, "prepare exception leaked simulated metadata");
    }
    recurrent_and_hybrid_undo(model);
    std::puts("PRECOMPUTE_METADATA_PASS: purge/ext/shared indexes, OOM capture/partial inserts, compound raw, prepare exception, submit boundary, recurrent and hybrid, refit search");
}
