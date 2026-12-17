#pragma once

#include "ggml-cpu/ssd/cpu-sink.h"
#include "ggml-backend-impl.h" // ggml_ssdtl_add: the SSDTEST timeline's marks in a resolver's steps
#include "cpu-prefill.h"
#include "ggml-ssd/settings/settings.h"
#include "ggml-ssd/telemetry/telemetry.h"
#include "ggml-ssd/store/expert-layout.h"
#include "ggml-ssd-gate.h"

#include <cerrno>
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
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
    ssd_cpu_sink_activation activation = { SSD_CPU_SINK_ACTIVATION_SITU, 0.0f, 0.0f, 0.0f };
    int layer; // a routed layer of the runtime's expert layout
    bool post_exp_norm = false;
    float post_exp_norm_eps = 0.0f;
    bool prefill = false;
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
    const uint64_t epoch;
    uint64_t cache_budget = 0;
    uint64_t vram_budget = 0;
    int cache_max_per_layer = 8;
    std::vector<int32_t> layer_priority;
    decltype(&ssd_cpu_sink_prefetch_hint) prefetch_hint = nullptr; // optional
    decltype(&ssd_cpu_sink_run_rows) run_rows = nullptr;
    decltype(&ssd_cpu_sink_prefill_hint) prefill_hint = nullptr;
    decltype(&ssd_cpu_sink_resolve_rows) resolve_rows = nullptr;
    decltype(&ssd_cpu_sink_arena_layer) arena_layer = nullptr;
    decltype(&ssd_cpu_sink_device_report) device_report = nullptr;
    decltype(&ssd_cpu_sink_device_table) device_table = nullptr;
    decltype(&ssd_cpu_sink_device_touch) device_touch = nullptr;
    decltype(&ssd_cpu_sink_device_preload_begin) device_preload_begin = nullptr;
    decltype(&ssd_cpu_sink_device_preload_end) device_preload_end = nullptr;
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

    // routed: the model's routed layers in model order, each with its up, gate and down expert tensors.
    llama_ssd_cpu_sink_runtime(uint64_t context_epoch,
            const std::vector<ssd::store::expert_layout::routed_layer> & routed,
            const ssd::settings::snapshot & configured, const ssd::runtime_services & runtime_services,
            const ssd::store::source_view & source)
        : settings(configured), services(runtime_services), layout(ssd::store::expert_layout::build(routed, source)),
          epoch(context_epoch) {
        // Supported v0.1 profile: resource-sized RAM cache, model-order priority,
        // fixed eight-expert read ring.
        cache_budget = std::numeric_limits<uint64_t>::max();
        cache_keep_across_requests = true;
        vram_budget = settings.vram_budget()->tier_bytes(services.gpu != nullptr);
        const ssd_expert_layout & experts = *layout.abi();
        cache_max_per_layer = int(std::min<int64_t>(experts.experts, 896));
        for (int i = 0; i < experts.n_layers; ++i) { layer_priority.push_back(experts.layers[i].id); }
    }

    ~llama_ssd_cpu_sink_runtime() {
        prefill.reset();
        if (sink) {
            std::fprintf(stderr,
                "[ssd_cpu_sink_total] calls=%" PRIu64 " read_requests=%" PRIu64
                " read_bytes=%" PRIu64 " total_us=%.0f read_errors=%" PRIu64
                " fallback_count=%" PRIu64 "\n",
                calls, read_requests, read_bytes, total_us, read_errors, fallback_count);
            print_cache_stats("before_destroy", cache_decode_active, 0);
            if (device_report) { device_report(sink); }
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
        resolve_rows = cpu_api->resolve_rows;
        arena_layer = cpu_api->arena_layer;
        device_report = cpu_api->device_report;
        device_table = cpu_api->device_table;
        device_touch = cpu_api->device_touch;
        device_preload_begin = cpu_api->device_preload_begin;
        device_preload_end = cpu_api->device_preload_end;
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
        std::fprintf(stderr,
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
        std::fprintf(stderr,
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
            std::fprintf(stderr, "[ssd_vram_elastic] event=reserve status=fail error=%s\n", error);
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
            std::fprintf(stderr, "[ssd_vram_elastic] a pass of %u tokens cannot have its GPU working memory: %s\n",
                tokens, error);
            return false;
        }
        return true;
    }

    bool phase_complete(bool decode) {
        std::lock_guard<std::mutex> lock(mutex);
        if (decode) { prefill_open = false; }
        if (!sink) { return true; }
        char error[512] = {};
        if (!vram_phase_complete(sink, decode, error, sizeof(error))) {
            std::fprintf(stderr, "[ssd_vram_elastic] phase completion failed: %s\n", error);
            return false;
        }
        return true;
    }
};

// ---- Routed experts on a GPU that reads the RAM cache's arena in place (a local test build) -----------------------
// SSDTEST_METAL_EXPERTS=1: a decode ubatch's routed layer goes to the sink as a resolver (ssd_cpu_sink_resolve_rows),
// which finds each expert in the arena, or reads it into its slot there, and gives the GPU their payloads as offsets;
// the GPU computes them with MUL_MAT_ID over the layer's import of the arena, viewed as [columns, rows, bytes / 32]
// with a third stride of 32 bytes, so that an id is an offset / 32. The experts the sink cannot give the GPU (a read
// into the ring, a slot past the import) come back computed (cpu_part), their routes at zero weight on the GPU.
inline bool llama_ssd_metal_experts_wanted() {
    static const bool on = [] {
        const char * v = std::getenv("SSDTEST_METAL_EXPERTS");
        return v && std::atoi(v) > 0;
    }();
    return on;
}

// SSDTEST_METAL_GATE=1 (with the GPU path): the GPU looks a decode layer's experts up itself in a table of the RAM
// cache and stops a decode step only at a layer with an expert not there, where the resolver runs (ggml-ssd-gate.h).
inline bool llama_ssd_metal_gate_wanted() {
    return llama_ssd_metal_experts_wanted() && ggml_ssd_gate_wanted();
}
// With the lookup, a stop also reads the next layer's predicted experts beside its own and puts them in that layer's
// table before the GPU goes on, unless SSDTEST_METAL_GATE_PRELOAD=0.
inline bool llama_ssd_metal_gate_preload_wanted() {
    static const bool off = [] {
        const char * v = getenv("SSDTEST_METAL_GATE_PRELOAD");
        return v && atoi(v) == 0 && v[0] == '0';
    }();
    return llama_ssd_metal_gate_wanted() && !off;
}

struct llama_ssd_metal_layer {
    const char * base = nullptr;   // the import: the layer's slots in the arena (ssd_cpu_sink_arena_layer)
    uint64_t bytes = 0, generation = 0;
    int64_t spare[3] = { -1, -1, -1 };
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * view[3] = {};       // up, gate, down: the arena as [columns, rows, bytes / 32]
    ggml_tensor * weights = nullptr;  // F32 [1, nslots, max_rows]: each route's weight on the GPU (the resolver's)
    ggml_tensor * cpu_part = nullptr; // F32 [latent, max_rows]: what the CPU computed (zeros when the GPU has all)
    uint64_t table_version = 0;       // the GPU lookup's table of this layer: the state it was made from
};

struct llama_ssd_metal_experts;
struct llama_ssd_metal_resolve_node {
    ggml_ssd_gate_info gate = {};     // first: a gate's userdata starts with it (ggml-ssd-gate.h)
    bool gated = false;               // a gate: its sources after the routes' weights are the GPU lookup's
    llama_ssd_metal_experts * metal = nullptr; // a gate's: the tables its preload makes again (src[7], the next layer's hint)
    llama_ssd_cpu_sink_runtime * runtime = nullptr;
    llama_ssd_metal_layer * state = nullptr;
    int layer = -1;
    ssd_cpu_sink_activation activation = {};
};

// The resolver node's function (below): a gate's too, which the GPU lookup's backend calls at a stop.
inline void llama_ssd_metal_resolve_compute(ggml_tensor * dst, int ith, int nth, void * userdata);

struct llama_ssd_metal_experts {
    static constexpr int max_rows = 8;       // a decode ubatch: a token and the draft rows it verifies
    static constexpr uint32_t align = 32;    // every payload starts at a multiple of it (GGUF alignment)
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_buffer_t (*map)(ggml_backend_dev_t, void *, size_t, size_t) = nullptr;
    std::vector<ggml_context *> contexts;    // the views and the persistent tensors (no data of their own)
    ggml_context * ctx = nullptr;
    size_t ctx_left = 0;
    void * io_memory = nullptr;              // the persistent tensors' host memory, mapped for the GPU
    size_t io_bytes = 0, io_used = 0;
    ggml_backend_buffer_t io_buffer = nullptr;
    std::vector<std::unique_ptr<llama_ssd_metal_layer>> layers; // by model layer
    std::vector<std::unique_ptr<llama_ssd_metal_resolve_node>> nodes;
    // the GPU expert lookup (llama_ssd_metal_gate_wanted): each layer's table of the RAM cache, I32 [3, experts, layers],
    // and the gates' usage log, I32 [usage_stride, layers] (a layer's routes logged, then their experts)
    ggml_tensor * table = nullptr;
    ggml_tensor * usage = nullptr;
    int32_t table_experts = 0, table_layers = 0, usage_stride = 0;
    uint64_t tables_made = 0, touches = 0;
    uint64_t imports = 0;                    // changes with every import: a graph built before it is not reused
    uint64_t made = 0, reimports = 0;        // layers imported, and imports dropped for a changed range
    uint64_t released = 0, prompts = 0;      // imports dropped before a prompt pass, and the prompt passes that dropped some
    bool failed = false;

    ~llama_ssd_metal_experts() {
        if (dev) {
            std::fprintf(stderr, "[ssd_metal_experts] layers imported=%llu dropped for a changed range=%llu "
                "released before a prompt=%llu (prompts %llu)\n", (unsigned long long) made, (unsigned long long) reimports,
                (unsigned long long) released, (unsigned long long) prompts);
        }
        if (table) {
            std::fprintf(stderr, "[ssd_metal_gate] tables made=%llu usage replayed=%llu\n",
                (unsigned long long) tables_made, (unsigned long long) touches);
            ggml_ssd_gate_set_fun(nullptr);
        }
        for (auto & l : layers) { if (l && l->buffer) { ggml_backend_buffer_free(l->buffer); } }
        if (io_buffer) { ggml_backend_buffer_free(io_buffer); }
        if (io_memory) { std::free(io_memory); }
        for (auto * c : contexts) { ggml_free(c); }
    }

    bool init() {
        if (dev || failed) { return dev != nullptr; }
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * d = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(d);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) { dev = d; break; }
        }
        if (dev) {
            auto * reg = ggml_backend_dev_backend_reg(dev);
            map = reinterpret_cast<ggml_backend_buffer_t (*)(ggml_backend_dev_t, void *, size_t, size_t)>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_buffer_from_host_ptr"));
        }
        if (!dev || !map) {
            std::fprintf(stderr, "[ssd_metal_experts] no GPU that maps host memory; the experts stay on the CPU\n");
            dev = nullptr; failed = true;
            return false;
        }
        // the persistent tensors of every layer: a route's weight a slot a row, and the CPU's part, a latent a row;
        // with the GPU lookup, its table and usage log too
        io_bytes = size_t(1) << 24;
        io_memory = nullptr;
        if (posix_memalign(&io_memory, 16384, io_bytes) != 0) { io_memory = nullptr; }
        if (io_memory) { std::memset(io_memory, 0, io_bytes); }
        io_buffer = io_memory ? ggml_backend_dev_buffer_from_host_ptr(dev, io_memory, io_bytes, io_bytes) : nullptr;
        if (!io_buffer) {
            std::fprintf(stderr, "[ssd_metal_experts] the GPU cannot map its host buffers; the experts stay on the CPU\n");
            dev = nullptr; failed = true;
            return false;
        }
        std::fprintf(stderr, "[ssd_metal_experts] on: %s reads the RAM cache in place (decode ubatches up to %d rows)\n",
            ggml_backend_dev_name(dev), max_rows);
        return true;
    }

    // The GPU lookup's table and usage log, once: for every layer of the model, its experts.
    bool gate_tensors(int32_t experts, int32_t n_layers, int nslots) {
        if (table) { return table_experts == experts && table_layers >= n_layers && usage_stride >= 1 + nslots * max_rows; }
        if (!init()) { return false; }
        table_experts = experts;
        table_layers = n_layers;
        usage_stride = 1 + std::max(nslots, 64) * max_rows;
        const size_t t_bytes = GGML_PAD(sizeof(int32_t) * 3 * size_t(experts) * size_t(n_layers), 256);
        const size_t u_bytes = GGML_PAD(sizeof(int32_t) * size_t(usage_stride) * size_t(n_layers), 256);
        if (io_used + t_bytes + u_bytes > io_bytes) { return false; }
        table = new_tensor(GGML_TYPE_I32, 3, experts, n_layers);
        usage = new_tensor(GGML_TYPE_I32, usage_stride, n_layers, 1);
        char * io_base = static_cast<char *>(ggml_backend_buffer_get_base(io_buffer));
        if (ggml_backend_tensor_alloc(io_buffer, table, io_base + io_used) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(io_buffer, usage, io_base + io_used + t_bytes) != GGML_STATUS_SUCCESS) {
            table = usage = nullptr;
            return false;
        }
        io_used += t_bytes + u_bytes;
        // nothing is there until a table is made: every expert -1
        std::fill(static_cast<int32_t *>(table->data), static_cast<int32_t *>(table->data) + 3 * size_t(experts) * size_t(n_layers), -1);
        std::fill(static_cast<int32_t *>(usage->data), static_cast<int32_t *>(usage->data) + size_t(usage_stride) * size_t(n_layers), 0);
        ggml_ssd_gate_set_fun(&llama_ssd_metal_resolve_compute);
        std::fprintf(stderr, "[ssd_metal_gate] on: the GPU looks the experts up in a table of the RAM cache (%d experts, "
            "%d layers) and stops a decode step at a layer with one not there\n", experts, n_layers);
        return true;
    }

    // Before a decode step (the GPU idle): each imported layer's table, where its import or its slots changed.
    void refresh_tables(llama_ssd_cpu_sink_runtime & runtime) {
        if (!table || !runtime.sink || !runtime.device_table) { return; }
        for (size_t id = 0; id < layers.size() && int32_t(id) < table_layers; ++id) { refresh_table(runtime, int32_t(id)); }
    }
    // One layer's (the GPU idle: before a step, or at a stop after a preload into that layer's slots).
    void refresh_table(llama_ssd_cpu_sink_runtime & runtime, int32_t id) {
        if (!table || !runtime.sink || !runtime.device_table || id < 0 || size_t(id) >= layers.size() || id >= table_layers) {
            return;
        }
        auto & l = layers[size_t(id)];
        int32_t * rows = static_cast<int32_t *>(table->data) + size_t(id) * size_t(table_experts) * 3;
        if (!l || !l->buffer) {
            if (l && l->table_version) { std::fill(rows, rows + size_t(table_experts) * 3, -1); l->table_version = 0; }
            return;
        }
        ssd_cpu_sink_device device = {};
        device.base = l->base;
        device.bytes = l->bytes;
        device.generation = l->generation;
        device.align = align;
        for (int r = 0; r < 3; ++r) { device.spare[r] = l->spare[r]; }
        if (runtime.device_table(runtime.sink, id, &device, rows, table_experts, &l->table_version)) {
            ++tables_made;
        }
    }

    // Before a decode token begins in the cache: the experts the gates found there since, counted as its hits.
    void replay_usage(llama_ssd_cpu_sink_runtime & runtime) {
        if (!usage || !runtime.sink || !runtime.device_touch) { return; }
        int32_t * log = static_cast<int32_t *>(usage->data);
        for (int32_t id = 0; id < table_layers; ++id) {
            int32_t * row = log + size_t(id) * size_t(usage_stride);
            const int32_t n = row[0];
            if (n <= 0) { continue; }
            runtime.device_touch(runtime.sink, id, row + 1, std::min(n, usage_stride - 1));
            row[0] = 0;
            ++touches;
        }
    }

    ggml_tensor * new_tensor(ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
        if (!ctx || !ctx_left) {
            ggml_init_params params = { ggml_tensor_overhead() * 256, nullptr, true };
            ctx = ggml_init(params);
            contexts.push_back(ctx);
            ctx_left = 256;
        }
        --ctx_left;
        return ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
    }

    // A layer's import whose range changed (its slots' pages discarded, the layers' ranges or the arena remapped: the
    // layer's generation is not the import's; or slots enabled past it: the range is longer) goes, and the next graph
    // imports that layer again; the other layers keep theirs. Between graphs only (the GPU has finished the last one).
    uint64_t refresh(llama_ssd_cpu_sink_runtime & runtime) {
        if (!dev || !runtime.sink || !runtime.arena_layer) { return imports; }
        bool dropped = false;
        for (size_t id = 0; id < layers.size(); ++id) {
            auto & l = layers[id];
            if (!l || !l->buffer) { continue; }
            const char * base = nullptr; uint64_t bytes = 0, now = 0; int64_t spare[3];
            const bool ok = runtime.arena_layer(runtime.sink, int32_t(id), &base, &bytes, &now, spare);
            if (ok && now == l->generation && base == l->base && bytes == l->bytes) { continue; }
            ggml_backend_buffer_free(l->buffer); l->buffer = nullptr;
            for (auto & v : l->view) { v = nullptr; }
            dropped = true; ++reimports;
        }
        if (dropped) { ++imports; }
        return imports;
    }

    bool holds() const {
        for (const auto & l : layers) { if (l && l->buffer) { return true; } }
        return false;
    }
    // Before a prompt pass, which computes no expert on the GPU: every import goes, and the next decode graph imports
    // again what it reads. A live import keeps the pages of a slot the cache discards (the slot's old memory stays until
    // the import goes), so while the imports lived the slots the cache gives back for a prompt's room would free nothing,
    // and its guard, seeing no room come back, would go on giving back slots until the cache was empty. Between graphs
    // only (the GPU has finished the last one).
    uint64_t release() {
        bool dropped = false;
        for (auto & l : layers) {
            if (!l || !l->buffer) { continue; }
            ggml_backend_buffer_free(l->buffer); l->buffer = nullptr;
            for (auto & v : l->view) { v = nullptr; }
            dropped = true; ++released;
        }
        if (dropped) { ++imports; ++prompts; }
        return imports;
    }

    // Layer `id`'s import and its tensors, made when missing; nullptr when the arena has no range for it.
    llama_ssd_metal_layer * layer(llama_ssd_cpu_sink_runtime & runtime, int32_t id, int nslots) {
        if (!init() || !runtime.sink || !runtime.arena_layer) { return nullptr; }
        if (size_t(id) >= layers.size()) { layers.resize(size_t(id) + 1); }
        auto & slot = layers[size_t(id)];
        if (!slot) { slot = std::make_unique<llama_ssd_metal_layer>(); }
        llama_ssd_metal_layer & l = *slot;
        const ssd_expert_layout & layout = *runtime.layout.abi();
        const int index = ssd::store::expert_layer_index(layout, id);
        if (index < 0) { return nullptr; }
        const ssd_expert_format & f = layout.formats[layout.layers[index].format];
        if (!l.weights) {
            const size_t w_bytes = GGML_PAD(sizeof(float) * size_t(nslots) * max_rows, 256);
            const size_t c_bytes = GGML_PAD(sizeof(float) * size_t(layout.latent) * max_rows, 256);
            if (io_used + w_bytes + c_bytes > io_bytes) { return nullptr; }
            l.weights = new_tensor(GGML_TYPE_F32, 1, nslots, max_rows);
            l.cpu_part = new_tensor(GGML_TYPE_F32, layout.latent, max_rows, 1);
            char * io_base = static_cast<char *>(ggml_backend_buffer_get_base(io_buffer));
            if (ggml_backend_tensor_alloc(io_buffer, l.weights, io_base + io_used) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(io_buffer, l.cpu_part, io_base + io_used + w_bytes) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            io_used += w_bytes + c_bytes;
        }
        if (!l.buffer) {
            const char * base = nullptr; uint64_t bytes = 0, gen = 0; int64_t spare[3];
            if (!runtime.arena_layer(runtime.sink, id, &base, &bytes, &gen, spare)) { return nullptr; }
            uint64_t largest = 0;
            for (int r = 0; r < 3; ++r) { largest = std::max<uint64_t>(largest, f.role[r].bytes); }
            if (bytes < largest || (uintptr_t(base) % 16384) || (bytes % 16384)) { return nullptr; }
            ggml_backend_buffer_t buffer = map(dev, const_cast<char *>(base), size_t(bytes), size_t(bytes));
            if (!buffer) {
                std::fprintf(stderr, "[ssd_metal_experts] layer %d: the GPU cannot map its %.1f MiB of slots\n", id,
                    bytes / 1048576.0);
                return nullptr;
            }
            ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            char * buf_base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
            for (int r = 0; r < 3; ++r) {
                const ggml_type type = ggml_type(f.role[r].type);
                const int64_t columns = f.role[r].columns, rows = f.role[r].rows;
                const int64_t span = int64_t((bytes - f.role[r].bytes) / align) + 1;
                ggml_tensor * v = new_tensor(type, columns, rows, span);
                v->nb[2] = align;
                v->nb[3] = uint64_t(align) * uint64_t(span);
                if (ggml_backend_tensor_alloc(buffer, v, buf_base) != GGML_STATUS_SUCCESS) {
                    ggml_backend_buffer_free(buffer);
                    return nullptr;
                }
                l.view[r] = v;
            }
            l.base = base; l.bytes = bytes; l.generation = gen; l.buffer = buffer;
            for (int r = 0; r < 3; ++r) { l.spare[r] = spare[r]; }
            ++imports; ++made;
        }
        return &l;
    }
};

// Each executor owns the expert layout and caches for the layers placed on its device.
// Host allocations are admitted once, through the shared process arbiter.
struct llama_ssd_executor_group {
    using routed_layer = ssd::store::expert_layout::routed_layer;
    std::vector<std::unique_ptr<llama_ssd_cpu_sink_runtime>> executors;
    std::vector<llama_ssd_cpu_sink_runtime *> by_layer;
    // the decode experts on a GPU that reads the arena in place (SSDTEST_METAL_EXPERTS=1); one executor only
    std::unique_ptr<llama_ssd_metal_experts> metal;

    llama_ssd_metal_experts * metal_experts() {
        if (!llama_ssd_metal_experts_wanted() || executors.size() != 1) { return nullptr; }
        if (!metal) { metal = std::make_unique<llama_ssd_metal_experts>(); }
        return metal->failed ? nullptr : metal.get();
    }
    // Whether the GPU holds imports of the RAM cache (without creating the GPU path's state).
    bool metal_holds() {
        if (!metal || metal->failed || executors.empty()) { return false; }
        std::lock_guard<std::mutex> lock(primary().mutex);
        return metal->holds();
    }
    // Before a prompt pass, once the last graph has finished: every import released (llama_ssd_metal_experts::release),
    // the lookup's preload reads in first.
    void metal_release() {
        if (!metal || metal->failed || executors.empty()) { return; }
        std::lock_guard<std::mutex> lock(primary().mutex);
        metal_preload_finish(primary());
        metal->release();
    }
    // The lookup's preload reads still running from the last step's stops, waited for and published (the tables made
    // next see them).
    static void metal_preload_finish(llama_ssd_cpu_sink_runtime & runtime) {
        if (!runtime.sink || !runtime.device_preload_end) { return; }
        int32_t layers[64];
        int n_layers = 0, published = 0;
        char perror[512] = {};
        if (!runtime.device_preload_end(runtime.sink, 1, layers, 64, &n_layers, &published, perror, sizeof(perror))) {
            GGML_ABORT("CPU sink could not finish the preload: %s", perror);
        }
    }
    // Before a graph is built or reused: the imports, at the sink's current generation (0 without the GPU path).
    uint64_t metal_refresh() {
        auto * m = metal_experts();
        if (!m || executors.empty()) { return 0; }
        std::lock_guard<std::mutex> lock(primary().mutex);
        if (llama_ssd_metal_gate_preload_wanted()) { metal_preload_finish(primary()); }
        const uint64_t imports = m->refresh(primary());
        if (llama_ssd_metal_gate_wanted()) { m->refresh_tables(primary()); }
        return imports;
    }

    void add(uint64_t epoch, const std::vector<routed_layer> & routed, const ssd::settings::snapshot & settings,
            const ssd::runtime_services & services, const ssd::store::source_view & sources) {
        auto executor = std::make_unique<llama_ssd_cpu_sink_runtime>(epoch, routed, settings, services, sources);
        if (!executors.empty()) {
            const auto & first = *primary().layout.abi();
            const auto & next = *executor->layout.abi();
            if (first.latent != next.latent || first.hidden != next.hidden || first.experts != next.experts) {
                throw std::runtime_error("routed expert dimensions differ across devices");
            }
        }
        if (size_t(routed.back().id) >= by_layer.size()) { by_layer.resize(size_t(routed.back().id) + 1); }
        for (const auto & layer : routed) { by_layer[layer.id] = executor.get(); }
        executors.emplace_back(std::move(executor));
    }

    llama_ssd_cpu_sink_runtime & primary() const { return *executors.front(); }

    bool can_prefetch_after(int layer) const {
        return executors.size() == 1 ||
            (layer >= 0 && size_t(layer + 1) < by_layer.size() && by_layer[layer] == by_layer[layer + 1]);
    }

    bool has_cache() const { return primary().cache_budget || primary().vram_budget; }

    // the wall time the executors' calls took, in microseconds, as each sums its calls' rows
    double total_us() const {
        double us = 0.0;
        for (const auto & executor : executors) {
            std::lock_guard<std::mutex> lock(executor->mutex);
            us += executor->total_us;
        }
        return us;
    }

    void begin(ggml_backend_reg_t registry, uint64_t token, bool decode, llama_seq_id seq = 0) {
        // the GPU lookup's hits since the last token, counted in the cache before the next begins
        if (metal && !metal->failed && metal->usage && !executors.empty() && primary().sink) {
            std::lock_guard<std::mutex> lock(primary().mutex);
            metal->replay_usage(primary());
        }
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
        for (auto & executor : executors) { if (!executor->reserve_pass(tokens)) { return false; } }
        return true;
    }

    void reserve_tier(ggml_backend_reg_t registry, int experts_used) {
        for (auto & executor : executors) { executor->reserve_tier(registry, experts_used); }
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
        GGML_ASSERT(ggml_nelements(norm) == latent);
        activation.post_exp_norm = static_cast<const float *>(norm->data);
        activation.post_exp_norm_eps = node.post_exp_norm_eps;
    }
    const bool situ = node.activation.kind == SSD_CPU_SINK_ACTIVATION_SITU;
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
                const ssd_cpu_sink_activation rows_activation = situ ? ssd_cpu_sink_activation{
                    SSD_CPU_SINK_ACTIVATION_SITU, node.situ_beta, node.situ_linear_beta, 0.0f, nullptr, 0.0f } : activation;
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
            std::fprintf(stderr,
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
        std::fprintf(stderr,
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

inline void llama_ssd_metal_resolve_compute(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_ASSERT(ith >= 0 && ith < nth);
    auto & node = *static_cast<llama_ssd_metal_resolve_node *>(userdata);
    auto & runtime = *node.runtime;
    GGML_ASSERT(runtime.sink && runtime.cpu_api && runtime.resolve_rows);
    if (ith != 0) {
        runtime.cpu_api->call_join(runtime.sink, ith, nth);
        return;
    }
    // SSDTEST timeline marks (kind SINK, phases 20-23): the resolver's entry, its call opened, the hint handed over,
    // the sink about to resolve, so a resolver split's time before the sink's own steps can be told apart
    const bool ssdtl = ggml_ssdtl_on() == 1;
    if (ssdtl) { ggml_ssdtl_add(GGML_SSDTL_SINK, node.layer, 20, 0, 0, 0); }
    const llama_ssd_cpu_sink_call call(runtime, nth);
    std::lock_guard<std::mutex> lock(runtime.mutex);
    if (ssdtl) { ggml_ssdtl_add(GGML_SSDTL_SINK, node.layer, 21, 0, 0, 0); }
    const int64_t latent = runtime.layout.abi()->latent;
    const ggml_tensor * input = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const ggml_tensor * weights = dst->src[2];
    GGML_ASSERT(input->type == GGML_TYPE_F32 && ggml_is_contiguous(input));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids));
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights));
    GGML_ASSERT(dst->type == GGML_TYPE_I32 && ggml_is_contiguous(dst));
    const int nslots = static_cast<int>(dst->ne[0]);
    const int ntokens = static_cast<int>(dst->ne[1]);
    GGML_ASSERT(ntokens >= 1 && ntokens <= llama_ssd_metal_experts::max_rows);
    GGML_ASSERT(ggml_nelements(ids) == int64_t(nslots) * ntokens && ggml_nelements(weights) == ggml_nelements(ids));
    GGML_ASSERT(ggml_nelements(input) == latent * ntokens);
    // the next layer's predicted experts, every row's likeliest first, for the sink's prefetch (as the CPU node does);
    // a gate (the GPU lookup) has none, its later sources being the lookup's
    if (const ggml_tensor * hint = node.gated ? nullptr : dst->src[3]; hint && runtime.prefetch_hint) {
        GGML_ASSERT(hint->type == GGML_TYPE_I32 && ggml_is_contiguous(hint) && ggml_nelements(hint) % ntokens == 0);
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
    // A gate's stop (llama_ssd_metal_gate_preload_wanted): first the preload reads earlier stops left running land and
    // go into their layers' tables; then the next layer's predicted experts (src[7], every row's likeliest first) the
    // cache does not hold get slots of that layer and their reads start, to run on beside this layer's own reads and
    // the GPU's next layers. Those in by the time this layer is resolved go into the next layer's table at once, so that
    // its gate finds them instead of stopping the step again; the rest land at the next stop or before the next step's
    // tables. The next layer's table is made again in any case, as its slots' evicted experts must not be in it.
    int preloading = 0;
    const bool preload_on = node.gated && node.metal && dst->src[7] && runtime.device_preload_begin && runtime.device_preload_end;
    auto preload_tables = [&](int wait) {
        int32_t layers[64];
        int n_layers = 0, published = 0;
        char perror[512] = {};
        if (!runtime.device_preload_end(runtime.sink, wait, layers, 64, &n_layers, &published, perror, sizeof(perror))) {
            GGML_ABORT("CPU sink layer=%d could not finish the preload: %s", node.layer, perror);
        }
        for (int i = 0; i < n_layers; ++i) { node.metal->refresh_table(runtime, layers[i]); }
    };
    if (preload_on) { preload_tables(1); }
    if (const ggml_tensor * hint = preload_on ? dst->src[7] : nullptr; hint) {
        GGML_ASSERT((hint->type == GGML_TYPE_I32 || hint->type == GGML_TYPE_F32) && ggml_is_contiguous(hint) &&
            ggml_nelements(hint) % ntokens == 0);
        const int per_row = static_cast<int>(ggml_nelements(hint) / ntokens);
        // the router's logits (F32): each row's nslots likeliest, the same order the gating function gives; else the
        // ranked experts (I32) as the prefetch hint has them
        const int width = hint->type == GGML_TYPE_F32 ? std::min(nslots, per_row) : per_row;
        std::vector<int32_t> ranked(size_t(ntokens) * size_t(width));
        if (hint->type == GGML_TYPE_F32) {
            const auto * logits = static_cast<const float *>(hint->data);
            std::vector<int32_t> order(static_cast<size_t>(per_row));
            for (int r = 0; r < ntokens; ++r) {
                const float * row = logits + size_t(r) * per_row;
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + width, order.end(),
                    [row](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
                std::copy(order.begin(), order.begin() + width, ranked.begin() + size_t(r) * width);
            }
        } else {
            const auto * predicted = static_cast<const int32_t *>(hint->data);
            std::copy(predicted, predicted + ranked.size(), ranked.begin());
        }
        int32_t merged[64];
        int n = 0;
        for (int rank = 0; rank < width && n < 64; ++rank) {
            for (int r = 0; r < ntokens && n < 64; ++r) {
                const int32_t expert = ranked[size_t(r) * width + rank];
                if (std::find(merged, merged + n, expert) == merged + n) { merged[n++] = expert; }
            }
        }
        char perror[512] = {};
        if (!runtime.device_preload_begin(runtime.sink, node.layer + 1, merged, n, &preloading, perror, sizeof(perror))) {
            GGML_ABORT("CPU sink layer=%d could not preload the next layer's experts: %s", node.layer, perror);
        }
    }
    if (ssdtl) { ggml_ssdtl_add(GGML_SSDTL_SINK, node.layer, 22, 0, 0, 0); }
    llama_ssd_metal_layer & l = *node.state;
    ssd_cpu_sink_device device = {};
    device.base = l.base;
    device.bytes = l.bytes;
    device.generation = l.generation;
    device.align = llama_ssd_metal_experts::align;
    for (int r = 0; r < 3; ++r) { device.spare[r] = l.spare[r]; }
    device.offsets = static_cast<int32_t *>(dst->data);
    device.weights = static_cast<float *>(l.weights->data);
    ssd_cpu_sink_stats stats = {};
    char error[512] = {};
    if (ssdtl) { ggml_ssdtl_add(GGML_SSDTL_SINK, node.layer, 23, 0, 0, 0); }
    const bool ok = runtime.resolve_rows(runtime.sink, node.layer, static_cast<const float *>(input->data),
        static_cast<const int32_t *>(ids->data), static_cast<const float *>(weights->data), nslots, ntokens,
        &node.activation, &device, static_cast<float *>(l.cpu_part->data), &stats, error, sizeof(error));
    if (!ok) {
        GGML_ABORT("CPU sink layer=%d failed to resolve for the GPU: %s read_errors=%" PRIu64 "; output discarded",
            node.layer, error, stats.read_errors);
    }
    if (preloading) {
        preload_tables(0);
        node.metal->refresh_table(runtime, node.layer + 1);
    }
    runtime.calls++;
    runtime.read_requests += stats.read_requests;
    runtime.read_bytes += stats.read_bytes;
    runtime.read_errors += stats.read_errors;
    runtime.fallback_count += stats.fallback_count;
    runtime.total_us += stats.total_us;
}


