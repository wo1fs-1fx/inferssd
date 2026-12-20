#pragma once

#include "ggml-cpu/ssd/cpu-sink.h"
#include "cpu-prefill.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/settings/settings.h"
#include "ggml-ssd/telemetry/telemetry.h"
#include "ggml-ssd/store/expert-layout.h"
#include "../../ggml/src/ggml-impl.h"

#include <cerrno>
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>


// Only metadata is retained here. Expert tensors are deliberately absent from
// the custom op's graph sources, so the scheduler cannot copy their payloads.
struct llama_ssd_cpu_sink_runtime;

struct llama_ssd_cpu_sink_node {
    ggml_backend_reg_t cpu_reg;
    llama_ssd_cpu_sink_runtime * runtime;
    float situ_beta;
    float situ_linear_beta;
    // SITU nodes keep the K3 entries (run, grouped prefill).
    // Other activations are decode-only through ssd_cpu_sink_run_activation; a decode step of several rows runs any
    // activation through ssd_cpu_sink_run_rows.
    ssd_cpu_sink_activation activation = {};
    int layer; // a routed layer of the runtime's expert layout
    int slots = 0; // routes a token
    bool post_exp_norm = false;
    float post_exp_norm_eps = 0.0f;
    bool up_bias = false;
    bool gate_bias = false;
    bool down_bias = false;
    bool up_scale = false;
    bool gate_scale = false;
    bool down_scale = false;
    bool merged_gate_up_scale = false;
    bool prefill = false;
};

// What a prompt graph's sink nodes on one executor ask of its CPU workspace: the most routes a token takes, and
// whether a layer keeps SWIGLU's u row or the post-expert norm's output.
struct llama_ssd_prefill_pass {
    bool layers = false;
    int slots = 0;
    bool swiglu = false;
    bool post_exp_norm = false;
};

struct llama_ssd_cpu_sink_runtime {
    const ssd::settings::snapshot & settings;
    const ssd::runtime_services & services;
    // The routed experts, described once from the model's expert tensors and the source index; the sink and its GPU
    // tier borrow it for the runtime's lifetime.
    const ssd::store::expert_layout layout;
    std::mutex mutex;
    ssd_cpu_sink * sink = nullptr;
    llama_ssd_cpu_prefill_runtime prefill;
    decltype(&ssd_cpu_sink_run) run = nullptr;
    decltype(&ssd_cpu_sink_run_activation) run_activation = nullptr;
    decltype(&ssd_cpu_sink_destroy) destroy = nullptr;
    decltype(&ssd_cpu_sink_cache_configure) cache_configure = nullptr;
    decltype(&ssd_cpu_sink_cache_begin) cache_begin = nullptr;
    decltype(&ssd_cpu_sink_request_begin) request_begin = nullptr;
    decltype(&ssd_cpu_sink_vram_phase_complete) vram_phase_complete = nullptr;
    decltype(&ssd_cpu_sink_cache_get_stats) cache_get_stats = nullptr;
    decltype(&ssd::cpu::cache_make_room_configured) cache_make_room = nullptr; // optional
    decltype(&ssd::cpu::cache_prefill_room_configured) cache_prefill_room = nullptr; // optional
    ggml_backend_reg_t cpu_reg = nullptr;
    const ssd::cpu::api_v2 * cpu_api = nullptr;
    uint64_t calls = 0;
    uint64_t read_requests = 0;
    uint64_t read_bytes = 0;
    uint64_t read_errors = 0;
    uint64_t fallback_count = 0;
    double total_us = 0.0;
    double wait_us = 0.0;
    const uint64_t epoch;
    uint64_t cache_budget = 0;
    uint64_t vram_budget = 0;
    int cache_max_per_layer = 8;
    std::vector<int32_t> layer_priority;
    std::vector<int32_t> homed_layers;
    decltype(&ssd_cpu_sink_prefetch_hint) prefetch_hint = nullptr; // optional
    decltype(&ssd_cpu_sink_run_rows) run_rows = nullptr;
    decltype(&ssd_cpu_sink_prefill_hint) prefill_hint = nullptr;
    bool sequence_known = false;
    llama_seq_id sequence = 0;
    bool cache_decode_active = false;
    // A prefill phase is open from a prefill begin() until phase_complete(true) or a decode begin(); the graph
    // reserves inside it repeat the request-boundary transition and are skipped. begin_request() opens a new one.
    bool prefill_open = false;
    bool cache_keep_across_requests = false;
    // The file pages the weight rows of the last prefill graph reserved gather (prefill_room): the load step leaves
    // them uncommitted for the first prefill.
    uint64_t prefill_pages = 0;
    // The CPU workspace the last prompt graph reserved (reserve_workspace).
    uint64_t prefill_workspace = 0;

    // routed: the model's routed layers in model order, each with its up, gate and down expert tensors.
    llama_ssd_cpu_sink_runtime(uint64_t context_epoch,
            const std::vector<ssd::store::expert_layout::routed_layer> & routed,
            const ssd::settings::snapshot & configured, const ssd::runtime_services & runtime_services,
            const ssd::store::source_view & source, bool probe_mode = false)
        : settings(configured), services(runtime_services), layout(ssd::store::expert_layout::build(routed, source)),
          epoch(context_epoch) {
        // Supported v0.1 profile: resource-sized RAM cache, model-order priority,
        // fixed eight-expert read ring.
        cache_budget = std::numeric_limits<uint64_t>::max();
        cache_keep_across_requests = true;
        vram_budget = probe_mode ? 0 : settings.vram_budget()->tier_bytes(services.gpu != nullptr);
        const ssd_expert_layout & experts = *layout.abi();
        cache_max_per_layer = int(std::min<int64_t>(experts.experts, 896));
        for (int i = 0; i < experts.n_layers; ++i) { layer_priority.push_back(experts.layers[i].id); }
    }

    ~llama_ssd_cpu_sink_runtime() {
        prefill.reset();
        if (sink) {
            GGML_LOG_INFO(
                "[ssd_cpu_sink_total] calls=%" PRIu64 " read_requests=%" PRIu64
                " read_bytes=%" PRIu64 " total_us=%.0f read_errors=%" PRIu64
                " fallback_count=%" PRIu64 "\n",
                calls, read_requests, read_bytes, total_us, read_errors, fallback_count);
            print_cache_stats("before_destroy", cache_decode_active, 0);
            destroy(sink);
        }
    }

    void bind_provider(ggml_backend_reg_t registry) {
        if (!registry) { throw std::runtime_error("CPU sink requires a loaded CPU backend"); }
        if (cpu_api) {
            if (registry != cpu_reg) { throw std::runtime_error("CPU sink backend changed while borrowed"); }
            return;
        }
        const auto get = reinterpret_cast<ssd::cpu::get_api_v2>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_cpu_ssd_api_v2"));
        const auto * api = get ? get() : nullptr;
        if (!ssd::cpu::valid(api)) {
            throw std::runtime_error("CPU sink executor ABI mismatch; rebuild the CPU backend and model together");
        }
        cpu_api = api;
        cpu_reg = registry;
        cache_make_room = api->cache_make_room;
        cache_prefill_room = api->cache_prefill_room;
    }

    void bind_provider_before_create() {
        if (cpu_api) { return; }
        const auto registry = ggml_backend_reg_by_name("CPU");
        if (!registry) {
            throw std::runtime_error("CPU sink requires a loaded CPU backend for host memory admission");
        }
        bind_provider(registry);
    }

    void initialize(ggml_backend_reg_t registry) {
        if (sink) {
            GGML_ASSERT(registry == cpu_reg);
            return;
        }
        bind_provider(registry);
        const auto create = cpu_api->create;
        run = cpu_api->run;
        run_activation = cpu_api->run_activation;
        destroy = cpu_api->destroy;
        cache_configure = cpu_api->cache_configure;
        cache_begin = cpu_api->cache_begin;
        request_begin = cpu_api->request_begin;
        vram_phase_complete = cpu_api->vram_phase_complete;
        cache_get_stats = cpu_api->cache_get_stats;
        prefetch_hint = cpu_api->prefetch_hint;
        run_rows = cpu_api->run_rows;
        prefill_hint = cpu_api->prefill_hint;
        constexpr int ring_experts = 8;
        char error[512] = {};
        sink = create(&settings, &services, layout.abi(), error, sizeof(error));
        if (!sink) {
            throw std::runtime_error(std::string("CPU sink initialization failed: ") + error + "; no fallback");
        }
        if (!cache_configure(sink, cache_budget, layer_priority.data(),
                static_cast<int>(layer_priority.size()), cache_max_per_layer, error, sizeof(error))) {
            throw std::runtime_error(std::string("CPU sink cache configuration failed: ") + error + "; no fallback");
        }
        if (!homed_layers.empty()) {
            if (!cache_configure(sink, 0, homed_layers.data(),
                    static_cast<int>(homed_layers.size()), std::numeric_limits<int>::min(), error, sizeof(error))) {
                throw std::runtime_error(std::string("CPU sink homed-layer configuration failed: ") + error + "; no fallback");
            }
        }
        GGML_LOG_INFO(
            "[ssd_cpu_sink] enabled ring_experts=%d n_tokens=1 expert_h2d_bytes=0"
            " cache_budget=%" PRIu64 " cache_max_experts_per_layer=%d epoch=%" PRIu64
            " cache_admission=direct_read fixed_scope=ring_only\n",
            ring_experts, cache_budget, cache_max_per_layer, epoch);
    }

    // Before a graph with sink nodes runs: its CPU threads join this executor's calls
    // (llama_ssd_cpu_sink_compute), so it exists before the first of them.
    void prepare_graph(ggml_backend_reg_t registry) {
        std::lock_guard<std::mutex> lock(mutex);
        initialize(registry);
    }

    bool has_active_sink() {
        std::lock_guard<std::mutex> lock(mutex);
        return sink != nullptr;
    }

    uint64_t cache_committed_bytes() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cache_get_stats) { return 0; }
        ssd_cpu_sink_cache_stats stats = {};
        cache_get_stats(sink, &stats);
        return stats.committed_bytes;
    }

    double drive_bytes_per_us() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cache_get_stats) { return 0; }
        ssd_cpu_sink_cache_stats stats = {};
        cache_get_stats(sink, &stats);
        return stats.drive_bytes_per_us;
    }

    uint64_t tier_device_bytes() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cpu_api || !cpu_api->vram_device_bytes) { return 0; }
        return cpu_api->vram_device_bytes(sink);
    }

    bool release_tier() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cpu_api || !cpu_api->vram_release) { return true; }
        char error[512] = {};
        if (!cpu_api->vram_release(sink, error, sizeof(error))) {
            GGML_LOG_INFO("[ssd_vram_tier] event=release_tier status=skip reason=%s\n", error);
            return false;
        }
        return true;
    }

    // Reorder cache layer priority before the sink initializes (for example, to prioritize
    // unheld tail layers ahead of layers already homed natively on the GPU).
    void set_layer_priority(const std::vector<int32_t> & preferred) {
        std::lock_guard<std::mutex> lock(mutex);
        if (sink || preferred.empty()) { return; }
        std::vector<int32_t> ordered;
        ordered.reserve(layer_priority.size());
        for (int32_t id : preferred) {
            if (std::find(layer_priority.begin(), layer_priority.end(), id) != layer_priority.end() &&
                    std::find(ordered.begin(), ordered.end(), id) == ordered.end()) {
                ordered.push_back(id);
            }
        }
        for (int32_t id : layer_priority) {
            if (std::find(ordered.begin(), ordered.end(), id) == ordered.end()) {
                ordered.push_back(id);
            }
        }
        layer_priority = std::move(ordered);
    }

    // Synchronize the set of GPU-homed layers excluded from RAM cache capacity so 100% of remaining
    // cache budget concentrates on unheld layers, and re-enables layers evicted back to the SSD sink.
    void set_homed_layers(const std::vector<int32_t> & homed) {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<int32_t> local;
        local.reserve(homed.size());
        const ssd_expert_layout & experts = *layout.abi();
        for (int32_t id : homed) {
            for (int i = 0; i < experts.n_layers; ++i) {
                if (experts.layers[i].id == id) {
                    if (std::find(local.begin(), local.end(), id) == local.end()) {
                        local.push_back(id);
                    }
                    break;
                }
            }
        }
        std::sort(local.begin(), local.end());
        if (local == homed_layers) { return; }
        homed_layers = std::move(local);
        if (sink && cache_configure) {
            char error[512] = {};
            if (!cache_configure(sink, 0, homed_layers.empty() ? nullptr : homed_layers.data(),
                    static_cast<int>(homed_layers.size()), std::numeric_limits<int>::min(), error, sizeof(error))) {
                GGML_LOG_INFO("[ssd_cpu_sink_cache] homed_layers update failed: %s\n", error);
            }
        }
    }

    // Explicitly release idle RAM-cache host imports during prefill_refit() or device working-set
    // refusal, reclaiming GPU working-set footprint without evicting RAM cache slots.
    void release_host_imports() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cpu_api || !cpu_api->vram_reserve_pass) { return; }
        char error[512] = {};
        (void) cpu_api->vram_reserve_pass(sink, 0, error, sizeof(error));
    }

    // The threads of the decode pool (`pool`) a decode graph with sink nodes runs on, after prepare_graph: the pool
    // less the CPUs the machine's other work takes (ssd_cpu_sink_decode_threads).
    int decode_threads(int pool) {
        std::lock_guard<std::mutex> lock(mutex);
        return cpu_api->decode_threads(sink, pool);
    }

    void print_cache_stats(const char * reason, bool decode, uint64_t token) {
        if (!sink || !cache_budget) { return; }
        ssd_cpu_sink_cache_stats stats = {};
        cache_get_stats(sink, &stats);
        GGML_LOG_INFO(
            "[ssd_cpu_sink_cache] reason=%s epoch=%" PRIu64 " token=%" PRIu64 " decode=%d"
            " budget_bytes=%" PRIu64 " capacity_bytes=%" PRIu64 " mapped_bytes=%" PRIu64
            " committed_bytes=%" PRIu64 " enabled_bytes=%" PRIu64 " valid_bytes=%" PRIu64 " peak_bytes=%" PRIu64
            " hits=%" PRIu64 " misses=%" PRIu64 " admitted_bytes=%" PRIu64 " evictions=%" PRIu64
            " admission_skips=%" PRIu64 " clears=%" PRIu64 " pressure_stops=%" PRIu64 " copy_us=%.0f"
            " page_table_estimate_bytes=%" PRIu64 " last_guard_extra_bytes=%" PRIu64
            " peak_guard_extra_bytes=%" PRIu64
            " shrink_ops=%" PRIu64 " phase_grows=%" PRIu64
            " released_bytes=%" PRIu64 " refaulted_bytes=%" PRIu64
            " guard_reclaims=%" PRIu64 " shrink_us=%" PRIu64
            " prefill_hits=%" PRIu64 " prefill_misses=%" PRIu64
            " prefill_hit_bytes=%" PRIu64 " prefill_leases=%" PRIu64 "\n",
            reason, epoch, token, decode ? 1 : 0, stats.budget_bytes, stats.capacity_bytes,
            stats.mapped_bytes, stats.committed_bytes, stats.enabled_bytes, stats.valid_bytes, stats.peak_bytes,
            stats.hits, stats.misses, stats.admitted_bytes, stats.evictions,
            stats.admission_skips, stats.clears, stats.pressure_stops, stats.copy_us,
            stats.page_table_bytes, stats.last_guard_extra_bytes, stats.peak_guard_extra_bytes,
            stats.shrink_ops, stats.phase_grows, stats.released_bytes,
            stats.refaulted_bytes, stats.guard_reclaims, stats.shrink_us,
            stats.prefill_hits, stats.prefill_misses, stats.prefill_hit_bytes, stats.prefill_leases);
    }

    void begin(ggml_backend_reg_t registry, uint64_t token, bool decode, llama_seq_id seq = 0) {
        std::lock_guard<std::mutex> lock(mutex);
        transition(registry, token, decode, seq, false);
    }
    // A request's prefill boundary (llama_ssd_prefill_phase): a new prefill phase, also when one is open. A prompt
    // evaluated outside any request leaves its phase open, since no decode token follows it: the server evaluates two
    // tokens at load to probe sequence removal, and its first request would otherwise run inside that phase.
    void begin_request() {
        std::lock_guard<std::mutex> lock(mutex);
        transition(nullptr, 0, false, 0, true);
    }
    // Requires mutex.
    void transition(ggml_backend_reg_t registry, uint64_t token, bool decode, llama_seq_id seq, bool request) {
        const bool observe = services.debug && (services.debug->trace || services.debug->profile);
        if (!cache_budget && !vram_budget && !observe) { return; }
        if (decode) { initialize(registry); }
        if (!sink || (!decode && prefill_open && !request)) { return; }
        char error[512] = {};
        if (decode && sequence_known && sequence != seq) {
            if (!cache_begin(sink, epoch, token, false, error, sizeof(error))) {
                GGML_ABORT("CPU sink cache sequence reset failed: %s; no fallback", error);
            }
        }
        const bool begun = request ? request_begin(sink, epoch, error, sizeof(error)) :
            cache_begin(sink, epoch, token, decode, error, sizeof(error));
        if (!begun) {
            GGML_ABORT("CPU sink cache phase/token transition failed: %s; no fallback", error);
        }
        sequence_known = decode;
        sequence = seq;
        cache_decode_active = decode;
        prefill_open = !decode;
        if (!decode) {
            ssd_cpu_sink_cache_stats stats = {};
            cache_get_stats(sink, &stats);
            if (!cache_keep_across_requests && (stats.mapped_bytes || stats.committed_bytes || stats.valid_bytes)) {
                GGML_ABORT("CPU sink cache retained payload at prefill/unsupported batch boundary");
            }
            print_cache_stats(stats.mapped_bytes ? "retain" : "release", false, token);
        } else {
            if (services.debug && services.debug->trace) { print_cache_stats("token_begin", true, token); }
        }
    }

    // At load, after the context reserved its worst-case graph: the sink, and on unified memory the GPU tier's
    // storage for these routed experts, so that no request waits for its page population (the tier decides; a
    // discrete GPU keeps its arena after the first prefill). Off unified memory the RAM cache takes its pages here
    // instead, with a GPU tier or without one, when it can give room back to the first prefill's ledger requests
    // (CACHE_PARTIAL_RECLAIM or CACHE_ELASTIC; the sink decides). The sink exists from here on, so the first request's
    // prefill goes through cache_begin and make_room as every later one does; a cache that cannot give room back is
    // still sized at the first decode token. A failure leaves both to the first decode.
    void reserve_tier(ggml_backend_reg_t registry, int experts_used) {
        std::lock_guard<std::mutex> lock(mutex);
        if ((!vram_budget && !cache_budget) || !registry) { return; }
        initialize(registry);
        const auto reserve = cpu_api->vram_reserve;
        // the load-time graph's pages, held from here to the first decode token: the load step leaves their room
        if (prefill_pages && cache_prefill_room) { cache_prefill_room(sink, &settings, &services, prefill_pages, 0, 0); }
        char error[512] = {};
        if (reserve && !reserve(sink, experts_used, error, sizeof(error))) {
            GGML_LOG_INFO("[ssd_vram_elastic] event=reserve status=fail error=%s\n", error);
        }
    }

    // At load, after the load's passes and before any request: the expert caches filled from the drive by the sink
    // (ssd_cpu_sink_preload). Nothing to do before the sink exists (no reserve made it).
    bool preload(std::string & error) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cpu_api) { return true; }
        char message[512] = {};
        if (cpu_api->preload(sink, message, sizeof(message))) { return true; }
        error = message;
        return false;
    }

    // Room for `host_bytes` of host memory and `device_bytes` of GPU memory the caller is about to allocate, from
    // the CPU backend's host-memory ledger, which counts device memory only where the GPU shares the DRAM: the
    // expert caches give back what it needs (on unified memory the GPU tier first). Before the first graph creates
    // the sink the ledger alone decides.
    bool make_room(uint64_t host_bytes, uint64_t device_bytes = 0) {
        std::lock_guard<std::mutex> lock(mutex);
        bind_provider_before_create();
        return cache_make_room(sink, &settings, &services, host_bytes, device_bytes);
    }

    ssd::result<ssd::host::allocation_ticket> take_room(uint64_t host_bytes,
            uint64_t device_bytes = 0, uint64_t pages = UINT64_MAX) {
        std::lock_guard<std::mutex> lock(mutex);
        bind_provider_before_create();
        if (pages != UINT64_MAX) { prefill_pages = pages; }
        return cpu_api->take_room(sink, &settings, &services, host_bytes, device_bytes, pages);
    }

    // Room for a prefill graph about to be allocated (ssd_cpu_sink_cache_prefill_room): its compute buffers and the
    // file pages of the weight rows it gathers, which the ledger holds until the first decode token.
    bool prefill_room(uint64_t pages, uint64_t host_bytes, uint64_t device_bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        prefill_pages = pages;
        bind_provider_before_create();
        return cache_prefill_room(sink, &settings, &services, pages, host_bytes, device_bytes);
    }

    // A prompt graph of `tokens` tokens being reserved: the GPU tier's working memory a pass of that many tokens cannot
    // run without, held at that size before the graph takes its room (ssd_cpu_sink_vram_reserve_pass). False refuses
    // the graph.
    bool reserve_pass(uint32_t tokens) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !vram_budget) { return true; }
        char error[512] = {};
        if (!cpu_api->vram_reserve_pass(sink, int(std::min<uint32_t>(tokens, uint32_t(std::numeric_limits<int>::max()))), error, sizeof(error))) {
            GGML_LOG_INFO("[ssd_vram_elastic] a pass of %u tokens cannot have its GPU working memory: %s\n",
                tokens, error);
            return false;
        }
        return true;
    }

    // Release any GPU working memory held for a prompt pass (for example between prefill_refit probes or on failure).
    void release_pass() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !vram_budget) { return; }
        char error[512] = {};
        if (!cpu_api->vram_release_pass(sink, error, sizeof(error))) {
            GGML_LOG_ERROR("[ssd_vram_elastic] failed to release GPU pass working memory: %s\n", error);
        }
    }

    // A prompt graph of `tokens` tokens that has its memory: the CPU workspace its routed layers need, held at that
    // size (ssd_cpu_prefill_reserve), as the pass's first layer would take it. False refuses the graph.
    bool reserve_workspace(uint32_t tokens, const llama_ssd_prefill_pass & pass) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !pass.layers) { return true; }
        prefill.initialize(cpu_reg, sink);
        char error[512] = {};
        uint64_t held = 0;
        if (!prefill.reserve(prefill.context, int(std::min<uint32_t>(tokens, uint32_t(std::numeric_limits<int>::max()))),
                pass.slots, pass.swiglu, pass.post_exp_norm, &held, error, sizeof(error))) {
            prefill_workspace = 0;
            GGML_LOG_INFO("[ssd_cpu_prefill] a pass of %u tokens cannot have its workspace: %s\n", tokens, error);
            return false;
        }
        if (held != prefill_workspace) {
            GGML_LOG_INFO("[ssd_cpu_prefill] event=workspace tokens=%u slots=%d bytes=%" PRIu64 "\n",
                tokens, pass.slots, held);
            prefill_workspace = held;
        }
        return true;
    }

    // Release any CPU prefill workspace held for a prompt pass back to the OS immediately.
    void release_workspace() {
        std::lock_guard<std::mutex> lock(mutex);
        if (prefill.context && prefill.release) {
            prefill.release(prefill.context);
        }
        if (prefill_workspace != 0) {
            GGML_LOG_INFO("[ssd_cpu_prefill] event=workspace_release bytes=%" PRIu64 "\n", prefill_workspace);
            prefill_workspace = 0;
        }
    }

    bool phase_complete(bool decode) {
        std::lock_guard<std::mutex> lock(mutex);
        if (decode) { prefill_open = false; }
        if (!sink) { return true; }
        char error[512] = {};
        if (!vram_phase_complete(sink, decode, error, sizeof(error))) {
            GGML_LOG_INFO("[ssd_vram_elastic] phase completion failed: %s\n", error);
            return false;
        }
        return true;
    }
};

// Each executor owns the expert layout and caches for the layers placed on its device.
// Host allocations are admitted once, through the shared process arbiter.
struct llama_ssd_executor_group {
    using routed_layer = ssd::store::expert_layout::routed_layer;
    std::vector<std::unique_ptr<llama_ssd_cpu_sink_runtime>> executors;
    std::vector<llama_ssd_cpu_sink_runtime *> by_layer;
    // Primary tensor pointer (gate_up or up) registered per physical layer to guard against secondary MoE tables.
    std::vector<const ggml_tensor *> by_layer_primary;
    // Optional virtual-to-physical routed layer mapping for architectures with aliased looped layers.
    std::vector<int> layer_map;

    int physical_layer(int layer) const noexcept {
        return layer >= 0 && size_t(layer) < layer_map.size() ? layer_map[size_t(layer)] : layer;
    }

    bool matches_layer_tensor(int layer, const ggml_tensor * primary_exps) const noexcept {
        return primary_exps != nullptr && layer >= 0 &&
            size_t(layer) < by_layer_primary.size() &&
            by_layer_primary[size_t(layer)] == primary_exps;
    }

    void add(uint64_t epoch, const std::vector<routed_layer> & routed, const ssd::settings::snapshot & settings,
            const ssd::runtime_services & services, const ssd::store::source_view & sources, bool probe_mode = false) {
        auto executor = std::make_unique<llama_ssd_cpu_sink_runtime>(epoch, routed, settings, services, sources, probe_mode);
        if (!executors.empty()) {
            const auto & first = *primary().layout.abi();
            const auto & next = *executor->layout.abi();
            if (first.latent != next.latent || first.hidden != next.hidden || first.experts != next.experts) {
                throw std::runtime_error("routed expert dimensions differ across devices");
            }
        }
        if (size_t(routed.back().id) >= by_layer.size()) {
            by_layer.resize(size_t(routed.back().id) + 1);
            by_layer_primary.resize(size_t(routed.back().id) + 1);
        }
        for (const auto & layer : routed) {
            by_layer[layer.id] = executor.get();
            by_layer_primary[layer.id] = layer.gate_up ? layer.gate_up : layer.role[SSD_EXPERT_UP];
        }
        executors.emplace_back(std::move(executor));
    }

    llama_ssd_cpu_sink_runtime & primary() const { return *executors.front(); }

    bool can_prefetch_after(int layer) const {
        return executors.size() == 1 ||
            (layer >= 0 && size_t(layer + 1) < by_layer.size() && by_layer[layer] == by_layer[layer + 1]);
    }

    bool has_cache() const { return primary().cache_budget || primary().vram_budget; }

    bool has_gpu_residency_provider() const {
        for (const auto & executor : executors) {
            if (executor && executor->services.gpu && executor->services.gpu->residency) {
                return true;
            }
        }
        return false;
    }

    bool uses_gpu_residency_tier() const {
        for (const auto & executor : executors) {
            if (executor && executor->vram_budget && executor->services.gpu && executor->services.gpu->residency) {
                return true;
            }
        }
        return false;
    }

    // the wall time the executors' calls took, in microseconds, as each sums its calls' rows
    double total_us() const {
        double us = 0.0;
        for (const auto & executor : executors) {
            std::lock_guard<std::mutex> lock(executor->mutex);
            us += executor->total_us;
        }
        return us;
    }

    // what of it they waited for the drive
    double wait_us() const {
        double us = 0.0;
        for (const auto & executor : executors) {
            std::lock_guard<std::mutex> lock(executor->mutex);
            us += executor->wait_us;
        }
        return us;
    }

    void begin(ggml_backend_reg_t registry, uint64_t token, bool decode, llama_seq_id seq = 0) {
        for (auto & executor : executors) { executor->begin(registry, token, decode, seq); }
    }

    void begin_request() {
        for (auto & executor : executors) { executor->begin_request(); }
    }

    bool phase_complete(bool decode) {
        for (auto & executor : executors) { if (!executor->phase_complete(decode)) { return false; } }
        return true;
    }

    bool preload(std::string & error) {
        for (auto & executor : executors) { if (!executor->preload(error)) { return false; } }
        return true;
    }

    bool reserve_pass(uint32_t tokens) {
        for (auto & executor : executors) {
            if (!executor->reserve_pass(tokens)) {
                release_pass();
                return false;
            }
        }
        return true;
    }

    void release_pass() {
        for (auto & executor : executors) { executor->release_pass(); }
    }

    // A prompt graph's CPU workspace (llama_ssd_cpu_sink_runtime::reserve_workspace): each executor's, for the sink
    // nodes it runs.
    bool reserve_workspace(uint32_t tokens, const std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> & nodes) {
        for (auto & executor : executors) {
            llama_ssd_prefill_pass pass;
            for (const auto & node : nodes) {
                if (!node->prefill || node->runtime != executor.get()) { continue; }
                pass.layers = true;
                pass.slots = std::max(pass.slots, node->slots);
                pass.swiglu = pass.swiglu ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_GEGLU ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_REGLU ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_POST_CLAMP ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_MOE;
                pass.post_exp_norm = pass.post_exp_norm || node->post_exp_norm;
            }
            if (!executor->reserve_workspace(tokens, pass)) {
                release_workspace();
                return false;
            }
        }
        return true;
    }

    void release_workspace() {
        for (auto & executor : executors) { executor->release_workspace(); }
    }

    void reserve_tier(ggml_backend_reg_t registry, int experts_used) {
        for (auto & executor : executors) { executor->reserve_tier(registry, experts_used); }
    }

    bool has_active_sink() const {
        for (const auto & executor : executors) {
            if (executor && executor->has_active_sink()) { return true; }
        }
        return false;
    }

    uint64_t cache_committed_bytes() const {
        uint64_t total = 0;
        for (const auto & executor : executors) {
            if (executor) { total += executor->cache_committed_bytes(); }
        }
        return total;
    }

    // the routed experts' bytes, of the layers `of` holds for
    uint64_t expert_bytes(const std::function<bool(int)> & of) const {
        uint64_t total = 0;
        for (const auto & executor : executors) {
            const ssd_expert_layout & experts = *executor->layout.abi();
            for (int i = 0; i < experts.n_layers; ++i) {
                if (!of(experts.layers[i].id)) { continue; }
                for (const auto & role : experts.formats[experts.layers[i].format].role) {
                    total += role.bytes * uint64_t(experts.experts);
                }
            }
        }
        return total;
    }

    // the rate of the drive the model is on, as the executors measured it; 0 when none has
    double drive_bytes_per_us() const {
        double rate = 0;
        for (const auto & executor : executors) {
            if (executor) { rate = std::max(rate, executor->drive_bytes_per_us()); }
        }
        return rate;
    }

    uint64_t tier_device_bytes_for(const ssd::runtime_services * target) const {
        uint64_t total = 0;
        for (const auto & executor : executors) {
            if (executor && (!target || &executor->services == target)) {
                const uint64_t b = executor->tier_device_bytes();
                total = b > UINT64_MAX - total ? UINT64_MAX : total + b;
            }
        }
        return total;
    }

    bool release_tier(const ssd::runtime_services * target = nullptr) {
        bool ok = true;
        for (auto & executor : executors) {
            if (executor && (!target || &executor->services == target)) {
                if (!executor->release_tier()) { ok = false; }
            }
        }
        return ok;
    }

    void set_layer_priority(const std::vector<int32_t> & preferred) {
        for (auto & executor : executors) {
            if (executor) { executor->set_layer_priority(preferred); }
        }
    }

    void set_homed_layers(const std::vector<int32_t> & homed) {
        for (auto & executor : executors) {
            if (executor) { executor->set_homed_layers(homed); }
        }
    }

    void release_host_imports() {
        for (auto & executor : executors) {
            if (executor) { executor->release_host_imports(); }
        }
    }

    void prepare_graph(ggml_backend_reg_t registry) {
        for (auto & executor : executors) { executor->prepare_graph(registry); }
    }
};

// One call of the executor per node: the CPU backend's ggml threads are its
// compute participants. ith 0 opens it and runs the layer; the call closes on
// every exit, after all nth - 1 others joined.
struct llama_ssd_cpu_sink_call {
    const llama_ssd_cpu_sink_runtime & runtime;
    llama_ssd_cpu_sink_call(const llama_ssd_cpu_sink_runtime & owner, int nth) : runtime(owner) {
        char error[256] = {};
        if (!runtime.cpu_api->call_open(runtime.sink, nth, error, sizeof(error))) {
            GGML_ABORT("CPU sink call failed to open: %s", error);
        }
    }
    ~llama_ssd_cpu_sink_call() { runtime.cpu_api->call_close(runtime.sink); }
    llama_ssd_cpu_sink_call(const llama_ssd_cpu_sink_call &) = delete;
    llama_ssd_cpu_sink_call & operator=(const llama_ssd_cpu_sink_call &) = delete;
};

// A decode ubatch's measures: the sum of its runs (pending_reads, zero after every run, the last one's).
inline void llama_ssd_add_row_stats(ssd_cpu_sink_stats & sum, const ssd_cpu_sink_stats & row) {
    sum.experts += row.experts;
    sum.read_requests += row.read_requests;
    sum.read_bytes += row.read_bytes;
    sum.read_errors += row.read_errors;
    sum.fallback_count += row.fallback_count;
    sum.ring_bytes += row.ring_bytes;
    sum.total_us += row.total_us;
    sum.io_us += row.io_us;
    sum.compute_us += row.compute_us;
    sum.wait_io_us += row.wait_io_us;
    sum.input_quantize_us += row.input_quantize_us;
    sum.hidden_quantize_us += row.hidden_quantize_us;
    sum.up_gate_us += row.up_gate_us;
    sum.down_reduce_us += row.down_reduce_us;
    sum.demand_bytes += row.demand_bytes;
    sum.cache_hits += row.cache_hits;
    sum.cache_hit_bytes += row.cache_hit_bytes;
    sum.cache_misses += row.cache_misses;
    sum.cache_admitted += row.cache_admitted;
    sum.cache_admitted_bytes += row.cache_admitted_bytes;
    sum.cache_copy_us += row.cache_copy_us;
    sum.cache_fill_read_requests += row.cache_fill_read_requests;
    sum.cache_fill_read_bytes += row.cache_fill_read_bytes;
    sum.ring_read_requests += row.ring_read_requests;
    sum.ring_read_bytes += row.ring_read_bytes;
    sum.fixed_read_requests += row.fixed_read_requests;
    sum.read_completions += row.read_completions;
    sum.pending_reads = row.pending_reads;
    sum.cache_new_slot_bytes += row.cache_new_slot_bytes;
    sum.compute_cpu_us += row.compute_cpu_us;
    sum.caller_cpu_us += row.caller_cpu_us;
    sum.io_cpu_us += row.io_cpu_us;
    sum.io_wait_us += row.io_wait_us;
    sum.io_credit_wait_us += row.io_credit_wait_us;
    sum.other_us += row.other_us;
    sum.ready_scratch_bytes = std::max(sum.ready_scratch_bytes, row.ready_scratch_bytes);
    sum.ready_out_of_order_experts += row.ready_out_of_order_experts;
    sum.ordered_reduce_us += row.ordered_reduce_us;
}

inline void llama_ssd_cpu_sink_compute(ggml_tensor * dst, int ith, int nth, void * userdata) {
    // Every CPU-backend ggml thread enters (n_tasks = GGML_N_TASKS_MAX). No C++
    // exception may escape this callback.
    GGML_ASSERT(ith >= 0 && ith < nth);
    auto & node = *static_cast<llama_ssd_cpu_sink_node *>(userdata);
    GGML_ASSERT(node.runtime);
    auto & runtime = *node.runtime;
    // The graph prepared the executor before it started (prepare_graph).
    GGML_ASSERT(runtime.sink && runtime.cpu_api);
    if (ith != 0) {
        runtime.cpu_api->call_join(runtime.sink, ith, nth);
        return;
    }
    const llama_ssd_cpu_sink_call call(runtime, nth);
    std::lock_guard<std::mutex> lock(runtime.mutex);
    const int64_t latent = runtime.layout.abi()->latent;

    const ggml_tensor * input = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const ggml_tensor * weights = dst->src[2];
    GGML_ASSERT(input->type == GGML_TYPE_F32 && ggml_is_contiguous(input));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids));
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights));
    GGML_ASSERT(ggml_nelements(ids) == ggml_nelements(weights));
    const int ntokens = static_cast<int>(dst->ne[1]);
    GGML_ASSERT(ntokens >= 1);
    GGML_ASSERT(ggml_nelements(input) == latent * ntokens);
    GGML_ASSERT(ggml_nelements(ids) % ntokens == 0);
    const int nslots = static_cast<int>(ggml_nelements(ids) / ntokens);

    ssd_cpu_sink_stats stats = {};
    ssd_cpu_prefill_stats grouped_stats = {};
    char error[512] = {};
    bool ok;
    ssd_cpu_sink_activation activation = node.activation;
    if (node.post_exp_norm) {
        const ggml_tensor * norm = dst->src[3];
        GGML_ASSERT(norm && norm->type == GGML_TYPE_F32 && ggml_is_contiguous(norm));
        const bool ungated_act = activation.kind == SSD_CPU_SINK_ACTIVATION_RELU_SQR ||
            activation.kind == SSD_CPU_SINK_ACTIVATION_RELU_SQR_CLAMP;
        const int rows = ungated_act ? runtime.layout.abi()->experts : 1;
        GGML_ASSERT(ggml_nelements(norm) == latent * rows);
        activation.post_exp_norm = static_cast<const float *>(norm->data);
        activation.post_exp_norm_eps = node.post_exp_norm_eps;
    }
    const int64_t hidden = runtime.layout.abi()->hidden;
    const int64_t experts = runtime.layout.abi()->experts;
    auto bind_bias = [&](bool enabled, int slot, int64_t rows) -> const float * {
        if (!enabled) { return nullptr; }
        const ggml_tensor * bias = dst->src[slot];
        GGML_ASSERT(bias && bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == rows * experts);
        return static_cast<const float *>(bias->data);
    };
    activation.up_bias = bind_bias(node.up_bias, 5, hidden);
    activation.gate_bias = bind_bias(node.gate_bias, 6, hidden);
    activation.down_bias = bind_bias(node.down_bias, 7, latent);
    const bool has_scales = node.up_scale || node.gate_scale || node.down_scale;
    if (has_scales) {
        const ggml_tensor * scales = dst->src[8];
        const int n_cols = int(node.up_scale) + int(node.gate_scale && !node.merged_gate_up_scale) + int(node.down_scale);
        GGML_ASSERT(scales && scales->type == GGML_TYPE_F32 && ggml_is_contiguous(scales));
        GGML_ASSERT(ggml_nelements(scales) == experts * n_cols);
        const auto * base = static_cast<const float *>(scales->data);
        int col = 0;
        if (node.up_scale) {
            activation.up_scale = base + size_t(col++) * size_t(experts);
        }
        if (node.gate_scale) {
            activation.gate_scale = node.merged_gate_up_scale
                ? activation.up_scale
                : base + size_t(col++) * size_t(experts);
        }
        if (node.down_scale) {
            activation.down_scale = base + size_t(col++) * size_t(experts);
        }
    }
    const bool has_bias = node.up_bias || node.gate_bias || node.down_bias;
    const bool situ = node.activation.kind == SSD_CPU_SINK_ACTIVATION_SITU &&
        !node.activation.weight_before_ffn && !node.post_exp_norm && !has_bias && !has_scales;
    if (node.prefill) {
        // the next layer's predicted experts for every token, for the sink's read-ahead
        if (const ggml_tensor * hint = dst->src[4]; hint && runtime.prefill_hint) {
            GGML_ASSERT(hint->type == GGML_TYPE_I32 && ggml_is_contiguous(hint) && hint->ne[1] == ntokens);
            runtime.prefill_hint(runtime.sink, node.layer + 1, static_cast<const int32_t *>(hint->data), ntokens,
                static_cast<int>(hint->ne[0]));
        }
        runtime.prefill.initialize(node.cpu_reg, runtime.sink);
        ok = runtime.prefill.run_activation(runtime.prefill.context, node.layer,
            static_cast<const float *>(input->data), static_cast<const int32_t *>(ids->data),
            static_cast<const float *>(weights->data), nslots, ntokens,
            &activation, static_cast<float *>(dst->data),
            &grouped_stats, error, sizeof(error));
        stats = grouped_stats.stream;
    } else {
        // A decode ubatch: one token, or a token and the draft rows it verifies, as one run of the layer, which finds or
        // reads each expert its rows select once and computes it for every row that routes to it. A run of rows takes
        // at most 256 routes (ssd_cpu_sink_run_rows): a longer draft runs as consecutive runs of rows.
        const ggml_tensor * hint = situ ? nullptr : dst->src[4];
        GGML_ASSERT(!hint || (hint->type == GGML_TYPE_I32 && ggml_is_contiguous(hint) &&
            ggml_nelements(hint) % ntokens == 0));
        const auto * in = static_cast<const float *>(input->data);
        const auto * id = static_cast<const int32_t *>(ids->data);
        const auto * wt = static_cast<const float *>(weights->data);
        auto * out = static_cast<float *>(dst->data);
        const int per_run = ntokens == 1 ? 1 : std::max(1, 256 / std::max(1, nslots));
        ok = true;
        for (int row = 0; row < ntokens && ok; row += per_run) {
            const int rows = std::min(per_run, ntokens - row);
            // The next layer's predicted experts, for the sink's prefetch, before the last run only: a run drops the
            // prefetches of layers other than its own. Every row's, likeliest first in each row, without repeats.
            if (hint && runtime.prefetch_hint && row + rows == ntokens) {
                const auto * predicted = static_cast<const int32_t *>(hint->data);
                const int per_row = static_cast<int>(ggml_nelements(hint) / ntokens);
                int32_t merged[64];
                int n = 0;
                for (int rank = 0; rank < per_row && n < 64; ++rank) {
                    for (int r = 0; r < ntokens && n < 64; ++r) {
                        const int32_t expert = predicted[size_t(r) * per_row + rank];
                        if (std::find(merged, merged + n, expert) == merged + n) { merged[n++] = expert; }
                    }
                }
                runtime.prefetch_hint(runtime.sink, node.layer + 1, merged, n);
            }
            ssd_cpu_sink_stats row_stats = {};
            const size_t in_offset = size_t(row) * size_t(latent);
            const size_t slot_offset = size_t(row) * size_t(nslots);
            if (rows > 1) {
                // ssd_cpu_sink_run's activation for a SiTU node
                ssd_cpu_sink_activation rows_activation = activation;
                if (situ) {
                    rows_activation = {};
                    rows_activation.kind = SSD_CPU_SINK_ACTIVATION_SITU;
                    rows_activation.situ_beta = node.situ_beta;
                    rows_activation.situ_linear_beta = node.situ_linear_beta;
                }
                ok = runtime.run_rows(runtime.sink, node.layer, in + in_offset, id + slot_offset, wt + slot_offset, nslots,
                    rows, &rows_activation, out + in_offset, &row_stats, error, sizeof(error));
            } else {
                ok = situ ?
                    runtime.run(runtime.sink, node.layer, in + in_offset, id + slot_offset, wt + slot_offset, nslots,
                        node.situ_beta, node.situ_linear_beta, out + in_offset, &row_stats, error, sizeof(error)) :
                    runtime.run_activation(runtime.sink, node.layer, in + in_offset, id + slot_offset, wt + slot_offset,
                        nslots, &activation, out + in_offset, &row_stats, error, sizeof(error));
            }
            llama_ssd_add_row_stats(stats, row_stats);
        }
    }
    if (!ok) {
        GGML_ABORT("CPU sink layer=%d failed: %s read_errors=%" PRIu64
            " fallback_count=%" PRIu64 "; output discarded", node.layer, error,
            stats.read_errors, stats.fallback_count);
    }
    runtime.calls++;
    runtime.read_requests += stats.read_requests;
    runtime.read_bytes += stats.read_bytes;
    runtime.read_errors += stats.read_errors;
    runtime.fallback_count += stats.fallback_count;
    runtime.total_us += stats.total_us;
    runtime.wait_us += stats.wait_io_us;
    if (node.prefill && runtime.services.events) {
        const auto published = runtime.services.events->event("ssd.prefill.layer",
            "{\"layer\":" + std::to_string(node.layer) + ",\"n_tokens\":" + std::to_string(ntokens) +
            ",\"gpu_device\":" + std::to_string(runtime.services.gpu ? runtime.services.gpu_device : -1) +
            ",\"gpu_routes\":" + std::to_string(grouped_stats.gpu_routes + grouped_stats.gpu_transient_routes +
                grouped_stats.gpu_ssd_transient_routes) +
            ",\"read_bytes\":" + std::to_string(grouped_stats.ssd_bytes) + "}");
        if (!published) { GGML_ABORT("prefill telemetry failed after layer drain: %s", published.error.c_str()); }
    }
    if (runtime.calls == 1 || (runtime.services.debug && runtime.services.debug->trace)) {
        if (node.prefill) {
            GGML_LOG_INFO(
                "[ssd_cpu_prefill_layer] layer=%d n_tokens=%d slots=%d unique_experts=%" PRIu64
                " routed_slots=%" PRIu64 " expert_token_pairs=%" PRIu64 " max_group_tokens=%" PRIu64
                " workspace_bytes=%" PRIu64 " gpu_experts=%" PRIu64 " gpu_routes=%" PRIu64
                " gpu_transient_experts=%" PRIu64 " gpu_transient_routes=%" PRIu64
                " gpu_transient_upload_bytes=%" PRIu64 " gpu_transient_upload_us=%.3f gpu_worker_us=%.3f"
                " gpu_ssd_transient_candidates=%" PRIu64 " gpu_ssd_transient_experts=%" PRIu64
                " gpu_ssd_transient_routes=%" PRIu64 " gpu_ssd_transient_upload_bytes=%" PRIu64
                " gpu_ssd_transient_upload_us=%.3f"
                " ram_experts=%" PRIu64 " ram_routes=%" PRIu64 " ram_bytes=%" PRIu64
                " ssd_experts=%" PRIu64 " ssd_routes=%" PRIu64 " ssd_bytes=%" PRIu64 "\n",
                node.layer, ntokens, nslots, stats.experts, grouped_stats.routed_slots,
                grouped_stats.expert_token_pairs, grouped_stats.max_group_tokens, grouped_stats.workspace_bytes,
                grouped_stats.gpu_experts, grouped_stats.gpu_routes,
                grouped_stats.gpu_transient_experts, grouped_stats.gpu_transient_routes,
                grouped_stats.gpu_transient_upload_bytes, grouped_stats.gpu_transient_upload_us,
                grouped_stats.gpu_worker_us,
                grouped_stats.gpu_ssd_transient_candidates, grouped_stats.gpu_ssd_transient_experts,
                grouped_stats.gpu_ssd_transient_routes, grouped_stats.gpu_ssd_transient_upload_bytes,
                grouped_stats.gpu_ssd_transient_upload_us,
                grouped_stats.ram_experts, grouped_stats.ram_routes, grouped_stats.ram_bytes,
                grouped_stats.ssd_experts, grouped_stats.ssd_routes, grouped_stats.ssd_bytes);
        }
        GGML_LOG_INFO(
            "[ssd_cpu_sink_layer] layer=%d calls=%" PRIu64 " experts=%" PRIu64
            " reads=%" PRIu64 " bytes=%" PRIu64 " ring_bytes=%" PRIu64
            " total_us=%.0f io_us=%.0f compute_us=%.0f wait_io_us=%.0f"
            " input_quantize_us=%.0f hidden_quantize_us=%.0f up_gate_us=%.0f down_reduce_us=%.0f"
            " demand_bytes=%" PRIu64 " cache_hits=%" PRIu64 " cache_misses=%" PRIu64
            " cache_admitted=%" PRIu64 " cache_admitted_bytes=%" PRIu64 " cache_copy_us=%.0f"
            " cache_fill_read_requests=%" PRIu64 " cache_fill_read_bytes=%" PRIu64
            " ring_read_requests=%" PRIu64 " ring_read_bytes=%" PRIu64
            " fixed_read_requests=%" PRIu64 " read_completions=%" PRIu64 " pending_reads=%" PRIu64
            " cache_new_slot_bytes=%" PRIu64
            " read_errors=%" PRIu64 " fallback_count=%" PRIu64 "\n",
            node.layer, runtime.calls, stats.experts, stats.read_requests,
            stats.read_bytes, stats.ring_bytes, stats.total_us, stats.io_us,
            stats.compute_us, stats.wait_io_us, stats.input_quantize_us, stats.hidden_quantize_us,
            stats.up_gate_us, stats.down_reduce_us, stats.demand_bytes, stats.cache_hits, stats.cache_misses,
            stats.cache_admitted, stats.cache_admitted_bytes, stats.cache_copy_us,
            stats.cache_fill_read_requests, stats.cache_fill_read_bytes, stats.ring_read_requests, stats.ring_read_bytes,
            stats.fixed_read_requests, stats.read_completions, stats.pending_reads, stats.cache_new_slot_bytes,
            stats.read_errors, stats.fallback_count);
    }
}

