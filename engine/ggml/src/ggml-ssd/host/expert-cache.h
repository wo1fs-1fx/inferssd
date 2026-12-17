// SPDX-License-Identifier: Apache-2.0
#pragma once
// RAM expert-cache owner. Payload arena, budget admission, first touch,
// retention, reclaim and leases live here; executors borrow ranges for compute.
#include "arbiter.h"
#include "cache-stats.h"
#include "expert-request.h"
#include "../gpu/vram-tier-api.h"
#include "../platform/file.h"
#include "../platform/memory.h"
#include "ggml.h"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <tuple>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ssd { namespace host {
struct expert_cache_options {
    context_client * host = nullptr;
    client_config budget;
    bool require_shared = true;
    // A GPU tier keeps experts in this DRAM (a unified-memory GPU with a nonzero vram.budget and a tier that keeps
    // experts across layers): an automatic RAM cache then keeps only the slots the next-layer prefetch lands in.
    bool gpu_tier = false;
    std::string cache_policy = "window", cache_allocation = "priority";
    bool cache_keep = false, cache_prefill_read = false, cache_elastic = false, cache_partial_reclaim = false;
    size_t cache_prefill_slots = 0;
    std::map<int32_t, size_t> cache_layer_quotas;
};
namespace detail {
using cache_clock = std::chrono::steady_clock;
inline double cache_elapsed_us(cache_clock::time_point start) {
    return std::chrono::duration<double, std::micro>(cache_clock::now() - start).count();
}
inline std::runtime_error cache_sys_error(const char * operation) {
    return std::runtime_error(std::string(operation) + ": " + std::strerror(errno));
}
template<class T> inline T cache_host_value(ssd::result<T> result) {
    if (!result) { throw std::runtime_error(result.error); }
    return std::move(result.value);
}
inline void cache_host_value(ssd::result<void> result) {
    if (!result) { throw std::runtime_error(result.error); }
}
} // namespace detail
inline const char * binding_term(const ssd::host::room & r) {
    return r.cgroup_shortage && r.system_shortage ? "both" : r.cgroup_shortage ? "cgroup" : r.system_shortage ? "system" : "none";
}
inline void touch_pages(void * address, size_t bytes, size_t page) {
    if (!bytes) { return; }
    auto * data = static_cast<volatile unsigned char *>(address);
    for (size_t at = 0; at < bytes;) {
        data[at] = 0;
        if (bytes - at <= page) { break; }
        at += page;
    }
    data[bytes - 1] = 0;
}
struct cache_client_view {
    std::shared_ptr<ssd::host::process_arbiter> test_owner;
    std::unique_ptr<ssd::host::context_client> test_client;
    ssd::host::context_client * client = nullptr;
    explicit cache_client_view(context_client * borrowed, const client_config & config, bool require_shared) : client(borrowed) {
        if (!client) {
            if (require_shared) { throw std::runtime_error("missing process host budget client"); }
            test_owner = std::make_shared<ssd::host::process_arbiter>();
            test_client = detail::cache_host_value(test_owner->make_client()); client = test_client.get();
        }
        detail::cache_host_value(client->configure(config));
    }
    ssd::host::snapshot state() const { return detail::cache_host_value(client->state()); }
    ssd::host::room measure(uint64_t extra, bool full = false) const { return detail::cache_host_value(client->measure(extra, full)); }
    ssd::host::room project_decode_capacity(uint64_t extra, bool full = false) const {
        return detail::cache_host_value(client->project_decode_capacity(extra, full));
    }
    uint64_t floor() const { return state().floor; }
    uint64_t dram_bytes(uint64_t host, uint64_t device) const { return detail::cache_host_value(client->dram_bytes(host, device)); }
    void set_prefill_pages(uint64_t pages) { detail::cache_host_value(client->set_prefill_pages(pages)); }
    void set_returning(uint64_t bytes) { detail::cache_host_value(client->set_returning(bytes)); }
    bool update_file_reserve() { return detail::cache_host_value(client->update_file_reserve()); }
    void begin_interval(uint64_t held) { detail::cache_host_value(client->begin_interval(held)); }
    bool end_interval(bool consecutive, uint64_t held, uint64_t & unknown) {
        return detail::cache_host_value(client->end_interval(consecutive, held, unknown));
    }
    ssd::host::room make_room(uint64_t extra) { return detail::cache_host_value(client->make_room(extra)); }
    bool memory_available_at_full_boost(uint64_t & available, uint64_t & headroom) const {
        const auto r = measure(0, true); available = r.available; headroom = r.boost_headroom; return r.system;
    }
};
struct expert_cache {
    struct source_key {
        uint64_t device, inode, size, offset, bytes;
        int64_t mtime_s, mtime_ns, ctime_s, ctime_ns;
        uint64_t inode_hi;
        bool operator==(const source_key & o) const {
            return device == o.device && inode == o.inode && inode_hi == o.inode_hi && size == o.size &&
                offset == o.offset && bytes == o.bytes && mtime_s == o.mtime_s && mtime_ns == o.mtime_ns &&
                ctime_s == o.ctime_s && ctime_ns == o.ctime_ns;
        }
    };
    struct entry {
        source_key source[3] = {};
        int32_t id = -1;
        size_t layer_index = 0;
        uint64_t last_touch = 0;
        bool valid = false, reserved = false, resident = false, enabled = false, was_released = false, protected_now = false;
        bool prefetched = false; // read ahead by the next-layer prefetch and not requested yet
        bool inflight = false;   // a prefetch read writes into the slot; nothing else may take it
        bool lent = false;       // a prefill read-ahead borrowed it for another layer (prefetch_borrow)
        uint32_t leases = 0;
        uint64_t generation = 0; // cache generation at a prefetch reservation
    };
    struct layer {
        int32_t id;
        size_t begin = 0, count = 0;
        uint64_t token = 0;
        bool seen = false;
        std::map<int32_t, uint64_t> frequency;
        std::map<int32_t, double> count_frequency;
        uint64_t count_step = 0;
    };
    std::vector<layer> layers;
    std::vector<entry> entries;
    ssd_cpu_sink_cache_stats stats = {};
    char * arena = nullptr;
    // A slot holds each role's largest read (the expert layout's read_bytes, set by configure), one role after the
    // other; stride is 0 while the cache has no geometry.
    size_t stride = 0, role_bytes[3] = {};
    // A device that reads the arena in place (SSDTEST_METAL_EXPERTS) keeps each layer's first slot as its stand-in:
    // never enabled, so never committed, admitted or discarded, its pages read zero. 0 or 1, set before configure.
    size_t device_spare = 0;
    // Changes when the layers' ranges or the arena change (geometry, release): a device's import of a layer's slots
    // may then no longer be that layer's. Enabling slots leaves an import valid for the slots it covers.
    uint64_t layout_changes = 0;
    size_t read_bytes[3] = {};
    int32_t layer_experts = 0;
    int quota = 8;
    uint64_t epoch = 0, token = 0;
    bool active = false, has_token = false, paused = false, elastic_prefill = false;
    enum policy_type { window, lru, lfu, decay, count_decay2 } policy = window;
    // Room for the cache comes from the host-memory ledger, which every other host allocation asks too. Its cgroup
    // reserve is CACHE_RESERVE_BYTES; opt-in CACHE_RECLAIMABLE_FILE counts file-backed pages as cgroup headroom.
    cache_client_view ledger;
    // The GPU tier keeps the cached experts in this DRAM (expert_cache_options::gpu_tier on unified memory).
    const bool tier_caches;
    // The last answer check_room got and the rejections per short term, for the receipts: on a discrete GPU the
    // cgroup term is meant to bind, so a system-term rejection there points at memory the cgroup does not see.
    mutable ssd::host::room last_room;
    // What this cache's reclaims gave back that a device still maps (reclaim_for_guard), published to the ledger
    // (set_returning) until the next graph's begin; and how often a round left some, the most at once.
    uint64_t returning_bytes = 0, stats_returning_rounds = 0, stats_returning_peak = 0;
    void clear_returning() {
        if (!returning_bytes) { return; }
        returning_bytes = 0;
        ledger.set_returning(0);
    }
    // A cache a device maps (device_spare) pays for every change of its size: each layer whose range changes is imported
    // again, which wires its pages again. So it changes size in steps with a band of room between them: a shortage gives
    // back the room and half the band, and the slots grow back only past the whole band, which stays free. Without it
    // a system term that read near its floor (macOS, while the kernel's file cache minimum leaves out the file cache)
    // had the cache give back and take back a few slots every few tokens, each time importing layers again. A
    // fiftieth of the cache, between 128 MiB and 1 GiB; none where no device maps the slots.
    uint64_t resize_band() const {
        if (!device_spare) { return 0; }
        return std::clamp<uint64_t>(stats.capacity_bytes / 50, 128ull << 20, 1ull << 30);
    }
    // Whether a decode token's regrow (quiet) of `slots` is a step: half the band at least where a device maps the slots,
    // so that room growing a few megabytes at a time does not import a layer again for each few slots.
    bool regrow_step(uint64_t slots, bool quiet) const {
        if (!quiet || !device_spare || !slots) { return slots != 0; }
        return multiply(slots, std::max<uint64_t>(slot_cost_bytes, stride)) >= resize_band() / 2;
    }
    uint64_t cgroup_rejections = 0, system_rejections = 0;
    void count_rejection() {
        cgroup_rejections += last_room.cgroup_shortage != 0;
        system_rejections += last_room.system_shortage != 0;
    }
    using room_state = ssd::host::room_state;
    static constexpr room_state room_ok = ssd::host::room_ok, room_pressure = ssd::host::room_pressure,
        room_unreadable = ssd::host::room_unreadable;
    bool decode_projection = false;
    bool keep_across_requests = false;
    bool adopt = false; // the arena was made at load (reserve_at_load): the first decode keeps it, whatever its epoch
    // An automatic budget's prices off unified memory (geometry): a slot, and the metadata room kept beside the slots.
    uint64_t slot_cost_bytes = 0, metadata_bytes = 0;
    bool prefill_read = false;
    bool elastic = false;
    bool partial_reclaim = false;
    size_t prefill_slots = 0;
    enum allocation_type { priority_order, uniform, global } allocation = priority_order;
    uint64_t clock = 0, age_steps = 0;
    uint64_t prefetch_hits = 0, prefetch_unused = 0;
    // CACHE_BYTES unset: the cache is sized from this machine when the first decode token learns the slot size.
    static constexpr uint64_t auto_budget = UINT64_MAX;
    int staging_per_layer = 1; // slots per layer the next-layer prefetch lands in
    // The slots a prefill read-ahead borrowed (prefetch_borrow), lent out by their own layers until return_borrowed.
    std::vector<size_t> lent;
    // Changes whenever release() drops every entry. A hook lets deferred GPU uploads that borrow entries finish first.
    uint64_t generation = 0;
    void (*before_release)(void *) = nullptr;
    void * before_release_arg = nullptr;
    void (*before_unmap)(void *) = nullptr; // waits for prefetch reads into the arena
    void * before_unmap_arg = nullptr;
    // The GPU tier, through the sink: which of a layer's experts it holds (none without a tier). A RAM copy of an
    // expert the tier holds is a backup: the tier serves the expert's uses, and the copy serves them only after the
    // tier gives the expert up. Nothing drops the copy when the tier takes the expert: where the cache has room, both
    // copies stay, and an expert the tier gives up is still a RAM hit; where it has none, a backup is the first entry
    // an allocation takes after an empty slot (decode's admission, a prefetch, a read-ahead, a borrow), whatever its
    // count, so the cache then holds each expert once. A model whose experts the cache holds, and one whose experts
    // exceed it, take the same rule.
    void (*tier_held)(void *, int32_t layer_id, const int32_t * experts, int count, uint8_t * held) = nullptr;
    void * tier_held_arg = nullptr;
    // backup_slots[k]: slot l.begin + k of the layer find_backups last looked at holds a backup.
    std::vector<uint8_t> backup_slots, backup_held;
    std::vector<int32_t> backup_ids;
    std::vector<size_t> backup_at;
    void find_backups(const layer & l, size_t layer_index) {
        backup_slots.assign(l.count, 0);
        if (!tier_held) { return; }
        backup_ids.clear(); backup_at.clear();
        for (size_t i = l.begin; i < l.begin + l.count; ++i) {
            const auto & e = entries[i];
            if (e.enabled && e.valid && e.id >= 0 && e.layer_index == layer_index) {
                backup_ids.push_back(e.id); backup_at.push_back(i - l.begin);
            }
        }
        if (backup_ids.empty()) { return; }
        backup_held.assign(backup_ids.size(), 0);
        tier_held(tier_held_arg, l.id, backup_ids.data(), int(backup_ids.size()), backup_held.data());
        for (size_t k = 0; k < backup_ids.size(); ++k) { backup_slots[backup_at[k]] = backup_held[k] != 0; }
    }
    // Before slots' pages are discarded or the arena released: entries [first, first + count). The decode
    // registrar's page-locks must go first, or the device would keep the old pages.
    void (*before_discard)(void *, size_t first, size_t count) = nullptr;
    void * before_discard_arg = nullptr;
    // Optional fixed geometry learned from earlier requests. This only assigns
    // physical RAM slots; source identity, admission and leases stay unchanged.
    std::map<int32_t, size_t> layer_quotas;
    const uint64_t page_size = uint64_t(ssd::platform::page_size());

    static uint64_t add(uint64_t a, uint64_t b) {
        if (b > UINT64_MAX - a) { throw std::runtime_error("CPU sink cache size addition overflow"); }
        return a + b;
    }
    static uint64_t multiply(uint64_t a, uint64_t b) {
        if (a && b > UINT64_MAX / a) { throw std::runtime_error("CPU sink cache size multiplication overflow"); }
        return a * b;
    }
    static uint64_t ceil_div(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }
    uint64_t page_tables(uint64_t bytes) const {
        if (!bytes) { return 0; }
        // Five levels, with an extra boundary table at each level. Summing
        // this independently for each new slot overcounts shared tables.
        uint64_t pages = ceil_div(bytes, page_size), tables = 1;
        for (int level = 0; level < 4; ++level) {
            pages = add(ceil_div(pages, page_size / sizeof(uint64_t)), 1);
            tables = add(tables, pages);
        }
        return multiply(tables, page_size);
    }
    uint64_t allocation_cost(uint64_t bytes) const {
        if (!bytes) { return 0; }
        // std::vector/map storage belongs to libc. Allow allocator headers,
        // unaligned ends and the heap's largest page (Linux THP) at both boundaries. Payload
        // itself has no huge pages (arena_no_hugepage) and uses the much smaller ordinary-page bound.
        const uint64_t huge = uint64_t(ssd::platform::heap_page_size());
        const uint64_t resident = add(multiply(ceil_div(add(bytes, 64), huge), huge), huge);
        return add(add(resident, page_tables(resident)), 64 * 1024);
    }
    bool guard(uint64_t extra) {
        stats.last_guard_extra_bytes = extra;
        stats.peak_guard_extra_bytes = std::max(stats.peak_guard_extra_bytes, extra);
        return check_room(extra, nullptr) == room_ok;
    }
    // The cache's own growth: the context's reclaimer gives back colder slots for it (requester::ram_cache).
    ssd::result<ssd::host::allocation_ticket> take_guard(uint64_t extra) {
        stats.last_guard_extra_bytes = extra;
        stats.peak_guard_extra_bytes = std::max(stats.peak_guard_extra_bytes, extra);
        auto ticket = ledger.client->take(extra, 0, ssd::host::requester::ram_cache, true, ssd::host::allocation_class::tracked);
        last_room = ticket.value.observation();
        return ticket;
    }
    // term: the ledger term that was short when the pause is a rejection for room ("none" otherwise).
    void pause(std::vector<expert_request> & requests, ssd_cpu_sink_stats & current, const char * reason,
               const char * term = "none") {
        // No I/O job or read_target has been published yet. In particular,
        // hits planned before the pressure check must become ring misses.
        for (auto & r : requests) { r.cache_hit = r.cache_admit = -1; }
        current.cache_hits = current.cache_new_slot_bytes = 0;
        release();
        std::vector<entry>().swap(entries);
        stride = 0; std::fill(role_bytes, role_bytes + 3, 0);
        stats.capacity_bytes = stats.enabled_bytes = 0;
        paused = true; ++stats.pressure_stops;
        std::fprintf(stderr, "[ssd_cpu_sink_cache] paused=1 reason=%s term=%s reserve_bytes=%llu extra_bytes=%llu\n",
                reason, term, (unsigned long long) ledger.state().reserve,
                (unsigned long long) stats.last_guard_extra_bytes);
    }

    const char * policy_name() const {
        switch (policy) {
            case window: return "window";
            case lru:    return "lru";
            case lfu:    return "lfu";
            case decay:  return "decay";
            case count_decay2: return "count_decay2";
        }
        return "unknown";
    }
    const char * allocation_name() const {
        switch (allocation) {
            case priority_order: return "priority";
            case uniform:        return "uniform";
            case global:         return "global";
        }
        return "unknown";
    }

    explicit expert_cache(const expert_cache_options & configuration) : ledger(configuration.host, configuration.budget, configuration.require_shared), tier_caches(configuration.budget.unified && configuration.gpu_tier) {
        if (page_size < 4096 || page_size > 65536 || (page_size & (page_size - 1))) {
            throw std::runtime_error("CPU sink cache requires a supported system page size");
        }
        const auto & p = configuration;
        if (p.cache_policy == "window") { policy = window; }
        else if (p.cache_policy == "lru") { policy = lru; }
        else if (p.cache_policy == "lfu") { policy = lfu; }
        else if (p.cache_policy == "decay") { policy = decay; }
        else if (p.cache_policy == "count_decay2") { policy = count_decay2; }
        else { throw std::runtime_error("invalid explicit test cache policy"); }
        if (p.cache_allocation == "priority") { allocation = priority_order; }
        else if (p.cache_allocation == "uniform") { allocation = uniform; }
        else if (p.cache_allocation == "global") { allocation = global; }
        else { throw std::runtime_error("invalid explicit test cache allocation"); }
        keep_across_requests = p.cache_keep;
        prefill_read = p.cache_prefill_read;
        elastic = p.cache_elastic;
        partial_reclaim = p.cache_partial_reclaim;
        prefill_slots = p.cache_prefill_slots;
        layer_quotas = p.cache_layer_quotas;
        if (keep_across_requests && policy == window) {
            throw std::runtime_error("cache retention requires a persistent policy");
        }
        if (prefill_read && !keep_across_requests) {
            throw std::runtime_error("read-only prefill cache requires retention");
        }
        if (policy == window && allocation == global) {
            throw std::runtime_error("window cache cannot use global allocation");
        }
        if ((elastic || partial_reclaim) && (!keep_across_requests || policy == window || allocation != uniform)) {
            throw std::runtime_error("cache reclaim requires retention, a persistent policy, and uniform allocation");
        }
        if ((elastic || partial_reclaim) && !layer_quotas.empty()) {
            throw std::runtime_error("cache reclaim cannot use explicit layer quotas");
        }
        std::fprintf(stderr, "[ssd_host_ledger] unified=%d reserve=%llu margin=%llu explicit_reserve=%llu reclaimable_file=%d cgroup=%s envelope=%llu default_envelope=%llu\n",
                int(ledger.state().unified), (unsigned long long) ledger.state().reserve, (unsigned long long) ledger.state().margin,
                (unsigned long long) ledger.state().explicit_reserve, int(ledger.state().reclaimable_file),
                ledger.state().cgroup.empty() ? "-" : ledger.state().cgroup.c_str(),
                (unsigned long long) ledger.state().envelope, (unsigned long long) ledger.state().default_envelope);
    }
    ~expert_cache() {
        if (stats_returning_rounds) {
            std::fprintf(stderr, "[ssd_cpu_sink_cache] returning rounds=%llu peak_bytes=%llu\n",
                    (unsigned long long) stats_returning_rounds, (unsigned long long) stats_returning_peak);
        }
        release();
    }
    void release() {
        if (arena && before_release) { before_release(before_release_arg); }
        if (arena && before_unmap) { before_unmap(before_unmap_arg); }
        if (arena && before_discard) { before_discard(before_discard_arg, 0, entries.size()); }
        ++generation;
        if (arena) {
            ssd::platform::arena_release(arena, stats.mapped_bytes);
            arena = nullptr;
            ++stats.clears;
        }
        stats.mapped_bytes = stats.committed_bytes = stats.enabled_bytes = stats.valid_bytes = stats.page_table_bytes = 0;
        elastic_prefill = adopt = false;
        // A room-sized cache comes back at the size it last had (capacity_bytes); every other cache at all its slots.
        const bool sized = room_sized();
        for (auto & e : entries) { e = {}; e.enabled = !sized; }
        ++layout_changes;
        lent.clear();
        for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
            auto & l = layers[layer_index];
            l.seen = false; l.frequency.clear(); l.count_frequency.clear(); l.count_step = 0;
            if (allocation != global) {
                for (size_t index = l.begin; index < l.begin + l.count && index < entries.size(); ++index) {
                    entries[index].layer_index = layer_index;
                }
            }
        }
        if (!entries.empty() && !sized) { stats.enabled_bytes = stats.capacity_bytes; }
        if (!sized) { keep_spares(); }
        if (!entries.empty() && sized && stride) { enable_to(size_t(stats.capacity_bytes / stride)); }
        clock = age_steps = 0;
    }
    // layers: the routed layers in priority order; read: each role's largest read; experts: each layer's.
    void configure(uint64_t budget, const int32_t * priority, int n, int per_layer, const uint64_t * read,
                   int32_t experts) {
        if (budget > std::numeric_limits<size_t>::max() ||
            n < 0 || n > 256 || (n && !priority) ||
            (budget && !n) || per_layer < 1 || per_layer > 896 || !read || experts <= 0 ||
            std::any_of(read, read + 3, [](uint64_t b) { return !b || b > std::numeric_limits<size_t>::max() / 4; })) {
            throw std::runtime_error("invalid CPU sink cache budget, layers, quota or slot geometry");
        }
        std::vector<layer> next;
        next.reserve(size_t(n)); // at most 256 small configuration records
        for (int i = 0; i < n; ++i) {
            if (priority[i] < 0 || priority[i] > 1023 || std::any_of(next.begin(), next.end(),
                    [&](const layer & l) { return l.id == priority[i]; })) {
                throw std::runtime_error("CPU sink cache layers must be distinct integers in [0,1023]");
            }
            layer item; item.id = priority[i]; next.push_back(item);
        }
        if (!layer_quotas.empty()) {
            if (layer_quotas.size() != next.size()) {
                throw std::runtime_error("CACHE_LAYER_QUOTAS must name every configured layer exactly once");
            }
            for (const auto & l : next) {
                const auto item = layer_quotas.find(l.id);
                if (item == layer_quotas.end() || item->second > size_t(per_layer)) {
                    throw std::runtime_error("CACHE_LAYER_QUOTAS contains an unknown layer or exceeds CACHE_MAX_PER_LAYER");
                }
            }
        }
        release();
        layers = std::move(next);
        std::vector<entry>().swap(entries);
        stats = {}; stats.budget_bytes = budget;
        stride = 0; std::fill(role_bytes, role_bytes + 3, 0);
        std::copy(read, read + 3, read_bytes); layer_experts = experts;
        quota = per_layer; active = has_token = paused = elastic_prefill = false;
        if (ledger.state().reclaimable_file) {
            std::fprintf(stderr, "[ssd_cpu_sink_cache] reclaimable_file=1 active_file_counts_as_headroom=1 inactive_file_counts_as_headroom=1\n");
        }
        if (!layer_quotas.empty() || ledger.state().reserve != 2ull * 1024 * 1024 * 1024) {
            std::fprintf(stderr, "[ssd_cpu_sink_cache] fixed_layer_quotas=%zu reserve_bytes=%llu\n",
                    layer_quotas.size(), (unsigned long long) ledger.state().reserve);
        }
        if (elastic) {
            std::fprintf(stderr,
                    "[ssd_cpu_sink_cache] elastic=1 prefill_slots=%zu reserve_bytes=%llu mapping=retained\n",
                    prefill_slots, (unsigned long long) ledger.state().reserve);
        }
        if (partial_reclaim) {
            std::fprintf(stderr,
                    "[ssd_cpu_sink_cache] partial_reclaim=1 reserve_bytes=%llu mapping=retained_on_known_pressure\n",
                    (unsigned long long) ledger.state().reserve);
        }
    }
    void begin(uint64_t next_epoch, uint64_t next_token, bool decode) {
        // The device let go of its mappings before this graph (llama_ssd_metal_experts::refresh, or its release before a
        // prompt pass): what the last graph's reclaims gave back under them has come back.
        clear_returning();
        if (!decode) {
            // No run can be in flight under run_mutex. The optional read-only
            // prefill path may lease retained valid entries, but never trains,
            // admits or evicts here. Recheck headroom before each grouped
            // workspace/stream; an error or explicit configure still unmaps.
            if (elastic && arena) {
                shrink_to(prefill_slots, false, "prefill_phase", true);
                elastic_prefill = true;
                const bool room = partial_reclaim
                        ? reclaim_for_guard(0, "prefill_headroom") : guard(0);
                if (room) {
                    std::fprintf(stderr,
                            "[ssd_cpu_sink_cache] retained_prefill=1 elastic=1 enabled_bytes=%llu resident_bytes=%llu valid_bytes=%llu\n",
                            (unsigned long long) stats.enabled_bytes,
                            (unsigned long long) stats.committed_bytes,
                            (unsigned long long) stats.valid_bytes);
                    for (auto & l : layers) { l.seen = false; }
                } else {
                    ++stats.pressure_stops; count_rejection();
                    std::fprintf(stderr, "[ssd_cpu_sink_cache] paused=1 reason=prefill_headroom term=%s reserve_bytes=%llu\n",
                            binding_term(last_room), (unsigned long long) ledger.state().reserve);
                    release();
                }
            } else if (keep_across_requests && arena &&
                    (partial_reclaim ? reclaim_for_guard(0, "prefill_headroom") : guard(0))) {
                if (active) {
                    std::fprintf(stderr, "[ssd_cpu_sink_cache] retained_prefill=1 valid_bytes=%llu\n",
                            (unsigned long long) stats.valid_bytes);
                }
                for (auto & l : layers) { l.seen = false; }
            } else {
                if (keep_across_requests && arena) {
                    ++stats.pressure_stops; count_rejection();
                    std::fprintf(stderr, "[ssd_cpu_sink_cache] paused=1 reason=prefill_headroom term=%s reserve_bytes=%llu\n",
                            binding_term(last_room), (unsigned long long) ledger.state().reserve);
                }
                release();
            }
            active = has_token = paused = false;
            return;
        }
        return_borrowed(-1); // decode's layers keep their own slots
        // A retained mapping is bound to the model/context epoch even after
        // prefill cleared has_token. Per-entry file identity keys also reject fd reuse.
        if (keep_across_requests && arena && next_epoch != epoch && !adopt) { release(); }
        // The first decode token after a prefill: the ledger no longer holds the prefill's pages, and the slots the
        // prefill gave back come back as far as the room allows now.
        if (!has_token) {
            ledger.set_prefill_pages(0);
            regrow(adopt ? "load" : "prefill");
        } else if (room_sized()) {
            // A later token: the room can grow at times nothing here can know (a GPU driver frees a prompt's buffers
            // after the GPU's next work, another process exits), while the admission's reclaim gives slots back at
            // once when it is short. The cache follows it both ways at the token boundary.
            regrow("decode", true);
        }
        adopt = false;
        // A decode step may move past several positions (a verified draft's rows) or back to an earlier one (the rows
        // it rejected): the experts held do not depend on the position, so only another epoch releases them.
        if (has_token && next_epoch != epoch) { release(); }
        if (elastic) { grow_decode(); }
        epoch = next_epoch; token = next_token; active = has_token = true;
        if (policy == decay || policy == count_decay2) { ++age_steps; }
        if (policy == decay && age_steps % 32 == 0) {
            for (auto & l : layers) {
                for (auto & item : l.frequency) { item.second >>= 1; }
            }
        }
    }
    // Room for the cache's own admission: both terms (room.h), and only under a readable finite envelope. full_boost:
    // the system term at the kernel's full watermark boost, as the arbiter's take and make_room measure it.
    room_state check_room(uint64_t extra, uint64_t * shortage, uint64_t * surplus = nullptr, bool full_boost = false) const {
        if (shortage) { *shortage = 0; }
        if (surplus) { *surplus = 0; }
        const auto r = decode_projection ? ledger.project_decode_capacity(extra, full_boost) : ledger.measure(extra, full_boost);
        last_room = r;
        if (r.cgroup == room_unreadable) { return room_unreadable; }
        if (shortage) { *shortage = r.shortage(); }
        if (surplus) { *surplus = r.surplus(); }
        return r.fits() ? room_ok : room_pressure;
    }
    std::pair<uint64_t, double> score(size_t layer_id, int32_t expert) const {
        if (policy == count_decay2) {
            const auto & item = layers.at(layer_id);
            const auto found = item.count_frequency.find(expert);
            const double value = found == item.count_frequency.end() ? 0.0 : found->second;
            return { 0, value * std::exp2(-double(age_steps - item.count_step) / 2.0) };
        }
        const auto & counts = layers.at(layer_id).frequency;
        const auto found = counts.find(expert);
        return { found == counts.end() ? uint64_t(0) : found->second, 0.0 };
    }
    bool colder(size_t left, size_t right) const {
        const entry & a = entries[left];
        const entry & b = entries[right];
        if (a.valid != b.valid) { return !a.valid; }
        const auto a_score = score(a.layer_index, a.id);
        const auto b_score = score(b.layer_index, b.id);
        if (policy != lru && a_score != b_score) { return a_score < b_score; }
        if (a.last_touch != b.last_touch) { return a.last_touch < b.last_touch; }
        return left < right;
    }
    size_t enabled_slots() const {
        return size_t(std::count_if(entries.begin(), entries.end(), [](const entry & e) { return e.enabled; }));
    }
    size_t shrink_to(size_t target, bool guard_reclaim, const char * reason, bool strict) {
        if ((!elastic && !partial_reclaim) || target > entries.size() || !stride || stride % page_size) {
            throw std::runtime_error("invalid CPU sink cache shrink");
        }
        const size_t before = enabled_slots();
        if (target >= before) { return before; }
        const uint64_t started = ggml_time_us();
        const uint64_t released_before = stats.released_bytes;
        const auto idle = [](const entry & e) { return e.enabled && !e.leases && !e.reserved && !e.protected_now && !e.inflight; };
        // A slot's pages given back (before_discard first: an import of them would keep the old ones), and its expert.
        const auto discard = [&](size_t index) {
            entry & e = entries[index];
            if (!e.resident) { return; }
            if (arena && before_discard) { before_discard(before_discard_arg, index, 1); }
            if (!arena || !ssd::platform::arena_discard(arena + index * stride, stride)) {
                const auto error = detail::cache_sys_error("CPU sink cache slot discard");
                release();
                throw error;
            }
            e.resident = false;
            e.was_released = true;
            stats.committed_bytes -= stride;
            stats.released_bytes = add(stats.released_bytes, stride);
        };
        const auto evict = [&](size_t index) {
            entry & e = entries[index];
            if (!e.valid) { return; }
            e.valid = false;
            stats.valid_bytes -= stride;
            ++stats.evictions;
        };
        const auto give_back = [&](size_t index) {
            discard(index);
            evict(index);
            entries[index].enabled = false;
            stats.enabled_bytes -= stride;
        };
        // A device that reads each layer's enabled slots as one range from its first (device_spare) reaches none past a
        // slot given back. Such a cache gives back each layer's highest slots instead, and a victim below them takes the
        // expert of the one given back (its bytes and its entry): the slots stay one range from the first and the experts
        // evicted are the victims', as without the device. A victim stays where it is, a hole, when the highest slot is
        // busy (not idle, lent or read ahead), or holds an expert while the victim's pages are not committed: a shrink
        // commits no page. An empty highest slot goes instead of its victim, empty too.
        const bool compact = device_spare && arena && !tier_caches;
        size_t moved = 0;
        const auto move = [&](size_t from, size_t to) {
            entry & a = entries[from];
            entry & b = entries[to];
            evict(to);
            std::memcpy(arena + to * stride, arena + from * stride, stride);
            for (int role = 0; role < 3; ++role) { b.source[role] = a.source[role]; }
            b.id = a.id; b.layer_index = a.layer_index; b.last_touch = a.last_touch; b.generation = a.generation;
            b.valid = true; b.prefetched = false;
            a.valid = false; // the expert lives on in `to`: no eviction
            ++moved;
        };
        // `count` of layer `item`'s slots given back, `victims` (coldest first, enabled and idle) the experts evicted.
        const auto give_back_layer = [&](const layer & item, const size_t * victims, size_t count) {
            std::vector<uint8_t> victim(item.count, 0);
            for (size_t k = 0; k < count; ++k) { victim[victims[k] - item.begin] = 1; }
            size_t hi = item.begin + item.count, next = 0;
            for (size_t done = 0; done < count; ++done) {
                while (next < count && !victim[victims[next] - item.begin]) { ++next; }
                if (next == count) { break; }
                while (hi > item.begin && !entries[hi - 1].enabled) { --hi; }
                const size_t v = victims[next], t = hi - 1; // v is enabled: the layer has a highest enabled slot
                if (victim[t - item.begin]) { victim[t - item.begin] = 0; give_back(t); continue; }
                const entry & top = entries[t];
                if (!idle(top) || top.lent || top.prefetched || entries[v].lent || (top.valid && !entries[v].resident)) {
                    victim[v - item.begin] = 0;
                    give_back(v);
                    continue;
                }
                if (top.valid) { move(t, v); } // else empty, and so is v (an empty slot is colder than any expert)
                victim[v - item.begin] = 0;
                give_back(t);
            }
        };
        for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
            const auto & item = layers[layer_index];
            const size_t wanted = target / layers.size() + (layer_index < target % layers.size());
            if (wanted > item.count) { throw std::runtime_error("cache shrink target exceeds a layer's maximum quota"); }
            size_t have = 0;
            std::vector<size_t> candidates;
            candidates.reserve(item.count);
            for (size_t index = item.begin; index < item.begin + item.count; ++index) {
                if (!entries[index].enabled) { continue; }
                ++have;
                if (idle(entries[index])) { candidates.push_back(index); }
            }
            if (have <= wanted) { continue; }
            std::sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) { return colder(a, b); });
            const size_t count = std::min(have - wanted, candidates.size());
            if (compact) { give_back_layer(item, candidates.data(), count); continue; }
            for (size_t offset = 0; offset < count; ++offset) { give_back(candidates[offset]); }
        }
        // For room (a guard's reclaim): what a layer could not give, its slots past its share busy (a run's leases, a
        // read-ahead's reads into the slots other layers lent it), the coldest idle slots of the others give, so that
        // the shrink stops short only where every slot is busy. A request's prefill takes room as it goes, and a
        // shrink that stopped short would leave its guard to drop the whole cache. enable_to evens the layers again.
        size_t left = enabled_slots();
        if (guard_reclaim && left > target) {
            std::vector<size_t> others;
            for (size_t index = 0; index < entries.size(); ++index) { if (idle(entries[index])) { others.push_back(index); } }
            std::sort(others.begin(), others.end(), [&](size_t a, size_t b) { return colder(a, b); });
            for (size_t k = 0; k < others.size() && left > target; ++k) {
                const size_t x = others[k];
                const layer * owner = nullptr;
                if (compact) {
                    if (!entries[x].enabled) { continue; } // given back already, as its layer's highest
                    for (const auto & l : layers) { if (x >= l.begin && x < l.begin + l.count) { owner = &l; break; } }
                }
                if (owner) { give_back_layer(*owner, &x, 1); } else { give_back(x); }
                --left;
            }
        }
        const size_t after = enabled_slots();
        if (strict && after != target) {
            throw std::runtime_error("elastic CPU sink cache shrink found a busy slot at a phase boundary");
        }
        if (after < before) {
            ++stats.shrink_ops;
            if (guard_reclaim) { ++stats.guard_reclaims; }
            stats.shrink_us = add(stats.shrink_us, ggml_time_us() - started);
            char moves[48] = {};
            if (compact) { std::snprintf(moves, sizeof(moves), " moved=%zu", moved); }
            const auto held = ledger.state();
            std::fprintf(stderr,
                    "[ssd_cpu_sink_cache] cache_shrink=1 reason=%s target_slots=%zu before_slots=%zu after_slots=%zu released_bytes=%llu valid_bytes=%llu%s"
                    " available=%llu returning=%llu floor=%llu system_shortage=%llu cgroup_shortage=%llu prefill_pages=%llu all_prefill_pages=%llu\n",
                    reason, target, before, after,
                    (unsigned long long) (stats.released_bytes - released_before),
                    (unsigned long long) stats.valid_bytes, moves,
                    (unsigned long long) last_room.available, (unsigned long long) last_room.returning,
                    (unsigned long long) last_room.floor,
                    (unsigned long long) last_room.system_shortage, (unsigned long long) last_room.cgroup_shortage,
                    (unsigned long long) held.prefill_pages, (unsigned long long) held.all_prefill_pages);
        }
        return after;
    }
    void grow_decode() {
        if (!elastic || !elastic_prefill || entries.empty()) { elastic_prefill = false; return; }
        const size_t before = enabled_slots();
        for (auto & e : entries) { e.enabled = true; }
        stats.enabled_bytes = multiply(entries.size(), stride);
        keep_spares();
        elastic_prefill = false;
        if (before != entries.size()) {
            ++stats.phase_grows;
            std::fprintf(stderr,
                    "[ssd_cpu_sink_cache] elastic_grow=1 before_slots=%zu after_slots=%zu resident_bytes=%llu\n",
                    before, entries.size(), (unsigned long long) stats.committed_bytes);
        }
    }
    // Slots given back until the room for `extra` fits; full_boost for the host arbiter's admissions (the context's
    // reclaimer), which measure at the full watermark boost: stopping at MemAvailable as it is would leave them short by
    // the boost's headroom.
    bool reclaim_for_guard(uint64_t extra, const char * reason, bool full_boost = false) {
        stats.last_guard_extra_bytes = extra;
        stats.peak_guard_extra_bytes = std::max(stats.peak_guard_extra_bytes, extra);
        uint64_t shortage = 0;
        room_state state = check_room(extra, &shortage, nullptr, full_boost);
        if (state == room_ok) { return true; }
        if (state == room_unreadable || !partial_reclaim || !arena || !stride) { return false; }
        size_t before = enabled_slots();
        uint64_t band = resize_band() / 2; // the first round's: see resize_band
        while (state == room_pressure && before) {
            const size_t slots = size_t(std::min<uint64_t>(before, ceil_div(add(shortage, band), stride)));
            band = 0;
            const uint64_t released = stats.released_bytes, short_before = shortage;
            const size_t after = shrink_to(before - std::max<size_t>(slots, 1), true, reason, false);
            if (after >= before) { break; }
            before = after;
            state = check_room(extra, &shortage, nullptr, full_boost);
            // A device that maps the slots (device_spare) keeps the pages of the ones given back until it lets its
            // mapping go (before its next graph). What the discards gave back and the room did not show is on its way:
            // the ledger counts it as available until the next token (returning), so that the admissions after this
            // one, which find the same shortage the discards left, do not give back the same room again. Without it
            // each decode layer's admission gave back another round, and a token could give back gigabytes for room
            // that comes back a graph later. A round whose room still does not show then ends the reclaim, rather than
            // give back the whole cache.
            const uint64_t freed = stats.released_bytes - released;
            uint64_t gained = short_before > shortage ? short_before - shortage : 0;
            if (device_spare && freed > gained) {
                returning_bytes = add(returning_bytes, freed - gained);
                ledger.set_returning(returning_bytes);
                ++stats_returning_rounds;
                stats_returning_peak = std::max(stats_returning_peak, returning_bytes);
                state = check_room(extra, &shortage, nullptr, full_boost);
                gained = short_before > shortage ? short_before - shortage : 0;
            }
            if (device_spare && state == room_pressure && freed && gained < freed / 2) { break; }
        }
        return state == room_ok;
    }
    // A decode run of several rows whose later row the cache refused (a pause, a rejected admission): its earlier rows'
    // hits lost their protection or their slots, so the run reads every expert. Their admissions go back unreserved,
    // as a rejected admission's do.
    void drop_run(std::vector<expert_request> & requests, ssd_cpu_sink_stats & current) {
        for (auto & r : requests) {
            if (r.cache_admit >= 0 && size_t(r.cache_admit) < entries.size()) { entries[size_t(r.cache_admit)].reserved = false; }
            r.cache_hit = r.cache_admit = -1;
        }
        for (auto & e : entries) { e.protected_now = false; }
        current.cache_hits = current.cache_hit_bytes = current.cache_new_slot_bytes = 0;
    }
    void reject_admission(std::vector<expert_request> & requests, ssd_cpu_sink_stats & current, const char * reason) {
        count_rejection();
        if (!partial_reclaim) { pause(requests, current, reason, binding_term(last_room)); return; }
        for (auto & r : requests) {
            if (r.cache_admit >= 0) { entries[size_t(r.cache_admit)].reserved = false; }
            r.cache_hit = r.cache_admit = -1;
        }
        for (auto & e : entries) { e.protected_now = false; }
        current.cache_hits = current.cache_new_slot_bytes = 0;
        ++stats.pressure_stops;
        // with the room it was refused by: the system term's available memory and floor, its shortage, the envelope's,
        // and the prefills' pages held in the terms (this cache's and every client's)
        const auto held = ledger.state();
        std::fprintf(stderr,
                "[ssd_cpu_sink_cache] admission_rejected=1 reason=%s term=%s mapping_retained=1 reserve_bytes=%llu extra_bytes=%llu enabled_slots=%zu"
                " available=%llu returning=%llu floor=%llu system_shortage=%llu cgroup_shortage=%llu prefill_pages=%llu all_prefill_pages=%llu\n",
                reason, binding_term(last_room), (unsigned long long) held.reserve,
                (unsigned long long) stats.last_guard_extra_bytes, enabled_slots(),
                (unsigned long long) last_room.available, (unsigned long long) last_room.returning,
                (unsigned long long) last_room.floor,
                (unsigned long long) last_room.system_shortage, (unsigned long long) last_room.cgroup_shortage,
                (unsigned long long) held.prefill_pages, (unsigned long long) held.all_prefill_pages);
    }
    // A role by its file, its first byte and its bytes (the expert layout's), whatever its read.
    static source_key key(const ssd_cpu_sink_source & s) {
        const auto v = ssd_vram_source_identity(s.file, s.offset + s.data_offset, s.payload_nbytes);
        return { v.device, v.inode, v.size, v.offset, v.bytes, v.mtime_s, v.mtime_ns, v.ctime_s, v.ctime_ns, v.inode_hi };
    }
    static bool matches(const entry & e, const expert_request & r) {
        for (int role = 0; role < 3; ++role) { if (!(e.source[role] == key(r.role[role]))) { return false; } }
        return true;
    }
    // Sizes the cache once (its slots hold any expert of any layer); a cache with a geometry keeps it.
    bool geometry(size_t max_requests) {
        if (stride) { return true; }
        const size_t * bytes = read_bytes;
        uint64_t sum = add(add(bytes[0], bytes[1]), bytes[2]);
        // A slot that gives its own pages back starts on a page. Roles pad to 4 KiB, which is less than the 16 KiB
        // pages of Apple silicon.
        if (gives_room_back() && sum) { sum = multiply(ceil_div(sum, page_size), page_size); }
        if (!sum || sum > std::numeric_limits<size_t>::max()) { throw std::runtime_error("invalid CPU sink cache stride"); }
        const size_t next_stride = size_t(sum);
        uint64_t budget = stats.budget_bytes;
        if (budget == auto_budget) {
            // With a GPU tier on a unified-memory GPU the tier keeps the same experts in the same DRAM and
            // computes them faster, so the RAM cache keeps only the slots the next-layer prefetch lands in.
            // Otherwise, a unified GPU without a tier included, it takes what the cgroup guard would admit now.
            // The receipt names both terms: on a discrete GPU the cgroup term should be the smaller one.
            uint64_t surplus = 0;
            const room_state state = check_room(0, nullptr, &surplus);
            budget = tier_caches
                    ? multiply(multiply(layers.size(), uint64_t(std::max(1, staging_per_layer))), next_stride)
                    : (state == room_ok ? surplus : 0);
            const auto & r = last_room;
            // binding: the term that sizes the cache, or the short one when the room is already taken
            // envelope: the one that leaves the least (macOS, Windows), its limit and the process's memory now, which
            // holds what the run has allocated before the cache (its weights on the GPU, the KV cache so far)
            std::fprintf(stderr, "[ssd_cpu_sink_cache] auto_budget=%llu unified=%d tier=%d slot_bytes=%zu cgroup_surplus=%llu system_surplus=%llu available=%llu floor=%llu binding=%s envelope=%s envelope_limit=%llu in_use=%llu\n",
                    (unsigned long long) budget, int(ledger.state().unified), int(tier_caches), next_stride,
                    (unsigned long long) (r.cgroup == room_unreadable ? 0 : r.cgroup_surplus), (unsigned long long) r.system_surplus,
                    (unsigned long long) r.available, (unsigned long long) r.floor,
                    state == room_unreadable ? "unreadable" : state == room_pressure ? binding_term(r) :
                    !r.system || r.cgroup_surplus <= r.system_surplus ? "cgroup" : "system",
                    r.envelope_source ? r.envelope_source : "-", (unsigned long long) r.envelope_limit,
                    (unsigned long long) r.envelope_used);
        }
        // The slots the cache may ever hold: every expert of every layer up to the per-layer quota. A cache sized
        // from the room (room_sized) keeps that many slots' metadata and address space, holds `fits` of them now and
        // grows into the rest as the room allows at later requests (regrow); every other cache holds all of its slots.
        const size_t limit = static_cast<size_t>(multiply(layers.size(), uint64_t(quota)));
        const bool sized = room_sized();
        size_t count = static_cast<size_t>(std::min<uint64_t>(budget / next_stride, limit)), fits = count;
        if (stats.budget_bytes == auto_budget && !tier_caches) {
            // Price the same page rounding/tables and allocation guards used
            // by admission. Payload-only division can spend their headroom,
            // making an automatically chosen arena pause before it fills.
            const uint64_t pages = add(ceil_div(next_stride, page_size), next_stride % page_size != 0);
            const uint64_t payload = multiply(pages, page_size);
            const uint64_t slot_cost = add(payload, page_tables(payload));
            const bool frequencies = policy == count_decay2 || policy == lfu || policy == decay;
            const uint64_t node = sizeof(std::pair<const int32_t, uint64_t>) + 4 * sizeof(void *);
            const uint64_t node_storage = frequencies
                    ? allocation_cost(multiply(multiply(layers.size(), uint64_t(layer_experts)), node)) : 0;
            const uint64_t node_guard = frequencies ? multiply(max_requests, allocation_cost(node)) : 0;
            // a room-sized cache's metadata covers every slot it may hold, whatever it holds now
            const auto cost = [&](size_t slots) {
                if (!slots) { return uint64_t(0); }
                return add(add(multiply(slots, slot_cost), allocation_cost(multiply(sized ? limit : slots, sizeof(entry)))),
                           add(add(node_storage, node_guard), 64 * 1024));
            };
            size_t low = 0, high = count;
            while (low < high) {
                const size_t middle = low + (high - low + 1) / 2;
                if (cost(middle) <= budget) { low = middle; }
                else { high = middle - 1; }
            }
            fits = count = low;
            if (sized) { count = limit; }
            slot_cost_bytes = slot_cost;
            metadata_bytes = add(add(node_storage, node_guard), 64 * 1024);
            std::fprintf(stderr,
                    "[ssd_cpu_sink_cache] auto_capacity_bytes=%llu capacity_cost_bytes=%llu surplus_bytes=%llu slot_cost_bytes=%llu metadata_node_storage_bytes=%llu metadata_guard_bytes=%llu limit_slots=%zu\n",
                    (unsigned long long) multiply(fits, next_stride), (unsigned long long) cost(fits),
                    (unsigned long long) budget, (unsigned long long) slot_cost,
                    (unsigned long long) node_storage, (unsigned long long) node_guard, sized ? limit : fits);
        }
        const uint64_t capacity = multiply(fits, next_stride);
        if (elastic && prefill_slots > count) {
            throw std::runtime_error("CACHE_PREFILL_SLOTS exceeds the decode cache slot count");
        }
        if (!layer_quotas.empty()) {
            uint64_t total = 0;
            for (const auto & item : layer_quotas) { total = add(total, item.second); }
            if (total != count) {
                throw std::runtime_error("CACHE_LAYER_QUOTAS sum must equal the cache budget's physical slot count");
            }
        }
        if (count > size_t(INT_MAX) || count > entries.max_size() ||
                multiply(count, next_stride) > uint64_t(std::numeric_limits<ptrdiff_t>::max())) {
            throw std::runtime_error("CPU sink cache geometry exceeds addressable storage");
        }
        // Check before vector value-initialization can touch metadata pages.
        // Existing allocations are already included in memory.current.
        auto metadata_ticket = take_guard(allocation_cost(multiply(count, sizeof(entry))));
        if (!metadata_ticket && sized) {
            // The room holds not even the metadata now: no cache until a later request finds room (regrow).
            release();
            std::vector<entry>().swap(entries);
            for (auto & l : layers) { l.begin = l.count = 0; }
            std::copy(bytes, bytes + 3, role_bytes);
            stride = next_stride;
            stats.capacity_bytes = stats.enabled_bytes = 0;
            return true;
        }
        if (!metadata_ticket) { return false; }
        std::vector<entry> next(count);
        metadata_ticket.value.commit();
        release();
        // Geometry is first learned during the first decode token's prepare.
        age_steps = active ? 1 : 0;
        std::copy(bytes, bytes + 3, role_bytes);
        stride = next_stride;
        entries = std::move(next);
        size_t assigned = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto & l = layers[i];
            l.begin = assigned;
            l.count = allocation == uniform ? count / layers.size() + (i < count % layers.size()) :
                std::min(size_t(quota), count - assigned);
            if (!layer_quotas.empty()) { l.count = layer_quotas.at(l.id); }
            if (allocation == global) { l.begin = 0; l.count = count; }
            if (allocation == global) { continue; }
            for (size_t index = l.begin; index < l.begin + l.count; ++index) {
                entries[index].layer_index = i;
            }
            assigned += l.count;
        }
        stats.capacity_bytes = capacity;
        if (sized) {
            for (auto & e : entries) { e.enabled = false; }
            stats.enabled_bytes = 0;
            enable_to(fits);
        } else {
            for (auto & e : entries) { e.enabled = true; }
            stats.enabled_bytes = capacity;
            keep_spares();
        }
        ++layout_changes;
        return true;
    }
    // A cache sized from the room (an automatic budget for the RAM cache itself: no unified GPU tier, uniform
    // allocation, partial reclaim or none): its arena may hold every slot, and how many it holds follows the room.
    bool room_sized() const {
        return stats.budget_bytes == auto_budget && !tier_caches && allocation == uniform && layer_quotas.empty() &&
            !elastic;
    }
    // Enables slots evenly across the layers until `target` are enabled; disables none.
    void enable_to(size_t target) {
        if (layers.empty()) { return; }
        for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
            const auto & item = layers[layer_index];
            const size_t spare = std::min(device_spare, item.count);
            const size_t wanted = std::min(item.count - spare, target / layers.size() + (layer_index < target % layers.size()));
            size_t have = 0;
            for (size_t i = item.begin; i < item.begin + item.count; ++i) { have += entries[i].enabled; }
            for (size_t i = item.begin + spare; i < item.begin + item.count && have < wanted; ++i) {
                if (entries[i].enabled) { continue; }
                entries[i].enabled = true; ++have;
                stats.enabled_bytes = add(stats.enabled_bytes, stride);
            }
        }
    }
    // The device's stand-ins (device_spare): each layer's first slot, never enabled.
    void keep_spares() {
        if (!device_spare || allocation == global) { return; }
        for (const auto & l : layers) {
            if (l.count && l.begin < entries.size() && entries[l.begin].enabled) {
                entries[l.begin].enabled = false;
                if (stats.enabled_bytes >= stride) { stats.enabled_bytes -= stride; }
            }
        }
    }
    // A device that maps a layer's enabled slots (device_spare) wires every page of its range on first use, zero-filling
    // the ones never touched: an enabled slot the cache has not committed (one it enabled for room it means to fill) is
    // committed then, and its pages touched, as an admission touches the slot it fills. macOS charges a page to the
    // process's footprint, which the host budget's envelope measures, at the CPU's first touch and never charges one the
    // device wires first, so an untouched slot only the device used would take memory no budget sees. The slot is fresh
    // pages (never touched, or discarded), which the zeros keep. It counts as committed from the mapping, so that an
    // admission into it asks for no room the device has taken already. A slot a read is reserved for commits on its own.
    void commit_for_device(size_t index) {
        if (index >= entries.size()) { return; }
        entry & e = entries[index];
        if (!e.enabled || e.resident || e.reserved || e.inflight) { return; }
        if (!arena || !commit_slots(index, 1)) { return; }
        touch_pages(arena + index * stride, stride, size_t(page_size));
        if (e.was_released) {
            stats.refaulted_bytes = add(stats.refaulted_bytes, stride);
            e.was_released = false;
        }
        e.resident = true;
        stats.committed_bytes = add(stats.committed_bytes, stride);
        stats.peak_bytes = std::max(stats.peak_bytes, stats.committed_bytes);
    }
    // later: a later row of a decode run of several rows (the sink's prepare_rows_cache), which computes its rows after
    // all of their lookups. What its earlier rows hit stays protected and what they admitted stays reserved, and a
    // reserved entry is a hit, as the rows' own runs found it once the earlier row had admitted it.
    void prepare(std::vector<expert_request> & requests, int32_t id, ssd_cpu_sink_stats & current, bool later = false) {
        if (!active || paused || !stats.budget_bytes) { return; }
        auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == id; });
        if (found == layers.end()) { return; }
        try {
            if (!requests.empty() && !geometry(requests.size())) { reject_admission(requests, current, "cgroup_metadata_headroom"); return; }
        } catch (const std::bad_alloc &) { pause(requests, current, "metadata_allocation_failed"); return; }
        layer & l = *found;
        const size_t layer_index = size_t(found - layers.begin());
        if (!l.count) { return; }
        // A later row of a decode ubatch (a draft's rows) runs the layer again within the token: it takes its hits and
        // admissions as the first row did, but the token is counted, and the window kept, once.
        const bool repeat = l.seen && l.token == token;
        // Entries from a skipped token are not a previous-token window.
        const bool previous = l.seen && l.token != UINT64_MAX && l.token + 1 == token;
        for (size_t i = l.begin; i < l.begin + l.count; ++i) {
            auto & e = entries[i];
            if (e.leases) { throw std::runtime_error("CPU sink prepare with an outstanding cache lease"); }
            if (later && (e.protected_now || e.reserved)) { continue; }
            e.protected_now = false;
            if (!e.enabled) { e.reserved = false; continue; }
            if (!e.valid) { e.reserved = false; continue; }
            if (e.layer_index != layer_index) { continue; }
            auto r = std::find_if(requests.begin(), requests.end(), [&](const expert_request & request) { return request.id == e.id; });
            if ((policy == window && !repeat && (!previous || r == requests.end())) ||
                    (r != requests.end() && !matches(e, *r))) {
                e.valid = e.reserved = false; ++stats.evictions; stats.valid_bytes -= stride;
            }
        }
        l.seen = true; l.token = token;
        if (!repeat && policy == count_decay2) {
            size_t nodes = 0;
            for (const auto & r : requests) { nodes += l.count_frequency.find(r.id) == l.count_frequency.end(); }
            auto frequency_ticket = take_guard(multiply(nodes, allocation_cost(sizeof(std::pair<const int32_t, double>) + 4 * sizeof(void *))));
            if (!frequency_ticket) {
                reject_admission(requests, current, "cgroup_count_frequency_headroom"); return;
            }
            const double factor = std::exp2(-double(age_steps - l.count_step) / 2.0);
            for (auto & item : l.count_frequency) { item.second *= factor; }
            l.count_step = age_steps;
            try {
                // Selection frequency, independent of routing weight. Count a
                // duplicated ID once per layer/token, as the offline set did.
                for (size_t j = 0; j < requests.size(); ++j) {
                    const auto duplicate = std::find_if(requests.begin(), requests.begin() + j,
                        [&](const expert_request & r) { return r.id == requests[j].id; });
                    if (duplicate == requests.begin() + j) { l.count_frequency[requests[j].id] += 1.0; }
                }
            } catch (const std::bad_alloc &) { pause(requests, current, "count_frequency_allocation_failed"); return; }
            frequency_ticket.value.commit();
        }
        if (!repeat && (policy == lfu || policy == decay)) {
            size_t nodes = 0;
            for (const auto & r : requests) { nodes += l.frequency.find(r.id) == l.frequency.end(); }
            // Each map node may fault a different allocator page/THP. Duplicate
            // IDs deliberately overcount; no allocation occurs before this guard.
            auto frequency_ticket = take_guard(multiply(nodes, allocation_cost(sizeof(std::pair<const int32_t, uint64_t>) + 4 * sizeof(void *))));
            if (!frequency_ticket) {
                reject_admission(requests, current, "cgroup_frequency_headroom"); return;
            }
            try {
                for (const auto & r : requests) {
                    auto & frequency = l.frequency[r.id];
                    if (frequency != UINT64_MAX) { ++frequency; }
                }
            } catch (const std::bad_alloc &) { pause(requests, current, "frequency_allocation_failed"); return; }
            frequency_ticket.value.commit();
        }
        // Protect every resident hit before reserving any direct-read target.
        // A miss at the front of the batch must never overwrite a later hit.
        for (auto & r : requests) {
            for (size_t i = l.begin; i < l.begin + l.count; ++i) {
                if (entries[i].enabled && (entries[i].valid || (later && entries[i].reserved)) &&
                        entries[i].layer_index == layer_index && entries[i].id == r.id && matches(entries[i], r)) {
                    r.cache_hit = int(i);
                    entries[i].protected_now = true;
                    if (entries[i].prefetched) { entries[i].prefetched = false; ++prefetch_hits; }
                    entries[i].last_touch = ++clock;
                    break;
                }
            }
            if (r.cache_hit >= 0) {
                ++current.cache_hits;
                current.cache_hit_bytes = add(current.cache_hit_bytes, stride);
            }
        }
        find_backups(l, layer_index);
        for (auto & r : requests) {
            if (r.cache_hit >= 0) { continue; }
            const bool already_reserved = std::any_of(entries.begin() + l.begin, entries.begin() + l.begin + l.count,
                [&](const entry & e) { return e.enabled && e.reserved && e.layer_index == layer_index && e.id == r.id; });
            if (already_reserved) { ++stats.admission_skips; continue; }
            auto free = std::find_if(entries.begin() + l.begin, entries.begin() + l.begin + l.count,
                [](const entry & e) { return e.enabled && !e.valid && !e.reserved && !e.inflight; });
            if (free == entries.begin() + l.begin + l.count && policy != window) {
                auto frequency = [&](const entry & e) { return score(e.layer_index, e.id); };
                bool backup = false; // a backup goes before any other entry, whatever the counts
                for (auto candidate = entries.begin() + l.begin; candidate != entries.begin() + l.begin + l.count; ++candidate) {
                    if (!candidate->enabled || candidate->protected_now || candidate->reserved || candidate->inflight) { continue; }
                    const bool b = backup_slots[size_t(candidate - (entries.begin() + l.begin))] != 0;
                    if (free == entries.begin() + l.begin + l.count || (b && !backup) || (b == backup &&
                            ((policy != lru && frequency(*candidate) < frequency(*free)) ||
                            ((policy == lru || frequency(*candidate) == frequency(*free)) && candidate->last_touch < free->last_touch)))) {
                        free = candidate; backup = b;
                    }
                }
                if (free != entries.begin() + l.begin + l.count && !backup && policy != lru && score(layer_index, r.id) < frequency(*free)) {
                    free = entries.begin() + l.begin + l.count;
                }
                if (free != entries.begin() + l.begin + l.count) {
                    free->valid = false;
                    ++stats.evictions; stats.valid_bytes -= stride;
                    if (free->prefetched) { free->prefetched = false; ++prefetch_unused; }
                }
            }
            if (free == entries.begin() + l.begin + l.count) { ++stats.admission_skips; continue; }
            free->id = r.id; free->layer_index = layer_index; free->reserved = true; free->last_touch = ++clock;
            for (int role = 0; role < 3; ++role) { free->source[role] = key(r.role[role]); }
            r.cache_admit = int(free - entries.begin());
        }
        uint64_t new_slots = 0;
        for (const auto & r : requests) {
            if (r.cache_admit >= 0 && !entries[r.cache_admit].resident) { ++new_slots; }
        }
        // The arena is page aligned; a non-page-aligned stride can straddle one
        // additional page. No unused slot or whole-layer quota is charged here.
        const uint64_t slot_pages = add(ceil_div(stride, page_size), stride % page_size != 0);
        const uint64_t payload_pages = multiply(slot_pages, page_size);
        const uint64_t new_tables = multiply(new_slots, page_tables(payload_pages));
        const uint64_t extra = add(add(multiply(new_slots, payload_pages), new_tables), arena ? 0 : 64 * 1024);
        auto slot_ticket = take_guard(extra);
        if (!slot_ticket) {
            reject_admission(requests, current, "cgroup_headroom"); return;
        }
        if (!arena && stats.capacity_bytes && !requests.empty()) {
            if (const char * failed = map_arena()) { pause(requests, current, failed); return; }
        }
        // A discard may retain upper-level page tables. Keep a lifetime
        // upper bound, while capping refaults so repeated phase churn cannot
        // make the diagnostic grow beyond one per mapped slot.
        const uint64_t maximum_tables = multiply(entries.size(), page_tables(payload_pages));
        stats.page_table_bytes = std::min(stats.page_table_bytes, maximum_tables);
        stats.page_table_bytes += std::min(new_tables, maximum_tables - stats.page_table_bytes);
        for (const auto & r : requests) {
            if (r.cache_admit < 0 || entries[r.cache_admit].resident) { continue; }
            if (entries[r.cache_admit].was_released) {
                stats.refaulted_bytes = add(stats.refaulted_bytes, stride);
                entries[r.cache_admit].was_released = false;
            }
            // Finish the admitted first touch before publishing resident slots
            // or asynchronous read targets. Only this new slot is written.
            if (!commit_slots(size_t(r.cache_admit), 1)) { pause(requests, current, "commit_failed"); return; }
            touch_pages(arena + size_t(r.cache_admit) * stride, stride, size_t(page_size));
            entries[r.cache_admit].resident = true;
            stats.committed_bytes = add(stats.committed_bytes, stride);
            current.cache_new_slot_bytes = add(current.cache_new_slot_bytes, stride);
        }
        stats.peak_bytes = std::max(stats.peak_bytes, stats.committed_bytes);
        slot_ticket.value.commit();
    }
    // The arena, address space only: the guard admits each resident slot against the cgroup, so the kernel's
    // overcommit heuristic must not refuse a mapping larger than RAM plus swap. Ordinary pages: partial reclaim gives
    // single slots back (arena_discard). Every slot's address space: a room-sized cache grows into the slots it does
    // not hold yet. nullptr, or why it failed.
    const char * map_arena() {
        const uint64_t bytes = multiply(entries.size(), stride);
        void * memory = ssd::platform::arena_reserve(size_t(bytes), gives_room_back() ? stride : 0);
        if (!memory) { return "mmap_failed"; }
        arena = static_cast<char *>(memory); stats.mapped_bytes = bytes;
        return ssd::platform::arena_no_hugepage(arena, stats.mapped_bytes) ? nullptr : "nohugepage_failed";
    }
    // Commits the pages of slots [first, first + count) before their first touch, and again after a discard: Windows
    // charges commit here; Linux and macOS charge at the touch. Pages a neighbouring slot shares stay as they are.
    bool commit_slots(size_t first, size_t count) const {
        const uint64_t begin = multiply(first, stride) / page_size * page_size;
        const uint64_t end = ceil_div(multiply(add(first, count), stride), page_size) * page_size;
        return ssd::platform::arena_commit(arena + begin, size_t(end - begin));
    }
    // A cache that can give room back to the ledger: partial reclaim, or elastic (its prefill shrinks to its prefill
    // slots).
    bool gives_room_back() const { return partial_reclaim || elastic; }
    // At load (the sink's load hook, off unified memory): the geometry from the expert tensors' strides (bytes: each
    // role as a decode request reserves it; max_requests: the model's experts a token, as the first decode layer's
    // requests price the frequency nodes its admissions add), the arena, and the slots the guard admits now (all of
    // them when the cache was sized from this room) committed and paged in from `threads` threads, so that no decode
    // token pays their first touch (13.8 ms a token over decode tokens 1-128 on an RTX 5090, 1.77 s a cold start).
    // Only a cache kept across requests keeps them through the first prefill, which may give slots back through the
    // ledger as every later request's prefill does; the first decode adopts the arena whatever its epoch, and takes
    // back what the room allows then (regrow). So only a cache that can give room back takes its storage here
    // (partial reclaim, or elastic): an arena that cannot would refuse the first prefill's ledger requests, where a
    // cache sized at the first decode token comes after them. The slots enabled are the ones the first decode token
    // would size, when no prefill holds room; the slots committed leave the room the ledger holds for the first prefill's
    // pages (prefill_pages: the load-time graph's, the largest prefill's), which the first decode token takes back.
    // Returns the slots committed.
    size_t reserve_at_load(size_t max_requests, int threads, double & us) {
        us = 0;
        if (!keep_across_requests || !gives_room_back() || paused || !stats.budget_bytes || arena || layers.empty()) {
            return 0;
        }
        std::vector<std::thread> pool;
        pool.reserve(size_t(std::max(1, threads))); // before anything changes: a failure here leaves the cache as it was
        struct decode_view {
            bool & projection;
            explicit decode_view(bool & p) : projection(p) { projection = true; }
            ~decode_view() { projection = false; }
        };
        {
            decode_view view(decode_projection);
            if (!geometry(std::max<size_t>(1, max_requests)) || !stats.capacity_bytes) { return 0; }
        }
        const uint64_t slot_pages = add(ceil_div(stride, page_size), stride % page_size != 0);
        const uint64_t payload_pages = multiply(slot_pages, page_size), tables = page_tables(payload_pages);
        auto cost = [&](size_t n) { return add(multiply(n, add(payload_pages, tables)), 64 * 1024); };
        uint64_t surplus = 0;
        if (check_room(0, nullptr, &surplus) == room_unreadable) { return 0; }
        size_t n = std::min<size_t>(entries.size(), surplus > 64 * 1024 ? (surplus - 64 * 1024) / add(payload_pages, tables) : 0);
        // The slots committed, as runs [first, first + count): the first n, or for a room-sized cache the first of
        // each layer's enabled slots, n in all.
        std::vector<std::pair<size_t, size_t>> runs;
        if (room_sized()) {
            size_t left = n;
            for (const auto & l : layers) {
                // after the layer's stand-in for a device, which is never enabled (device_spare)
                const size_t s0 = std::min(device_spare, l.count);
                size_t k = 0;
                while (s0 + k < l.count && entries[l.begin + s0 + k].enabled) { ++k; }
                k = std::min(k, left);
                left -= k;
                if (k) { runs.emplace_back(l.begin + s0, k); }
            }
            n -= left;
        } else if (n) {
            runs.emplace_back(0, n);
        }
        if (!n) { return 0; }
        auto load_ticket = take_guard(cost(n));
        if (!load_ticket) { return 0; }
        if (map_arena()) { release(); return 0; }
        for (const auto & run : runs) { if (!commit_slots(run.first, run.second)) { release(); return 0; } }
        const auto start = detail::cache_clock::now();
        const size_t workers = size_t(std::max(1, std::min(threads, int(n))));
        std::atomic<bool> touched{false};
        // each worker pages in its share of every run
        auto populate = [&](size_t w) {
            for (const auto & run : runs) {
                char * begin = arena + (run.first + run.second * w / workers) * stride;
                char * end = arena + (run.first + run.second * (w + 1) / workers) * stride;
                if (end > begin && !ssd::platform::arena_populate(begin, size_t(end - begin))) { touched = true; }
            }
        };
        // this thread takes part 0 and whatever no started thread took (the pool's storage is reserved, so only a
        // thread's creation can fail, and then nothing was added)
        size_t started = 1;
        try {
            for (; started < workers; ++started) { pool.emplace_back(populate, started); }
        } catch (...) {}
        for (size_t w = started; w < workers; ++w) { populate(w); }
        populate(0);
        for (auto & t : pool) { t.join(); }
        // Page-aligned production strides are fully populated by the workers;
        // also touch the tail for a valid nonaligned legacy/test geometry.
        for (const auto & run : runs) { touch_pages(arena + (run.first + run.second) * stride - 1, 1, size_t(page_size)); }
        load_ticket.value.commit();
        us = detail::cache_elapsed_us(start);
        for (const auto & run : runs) {
            for (size_t i = run.first; i < run.first + run.second; ++i) { entries[i].resident = true; }
        }
        stats.committed_bytes = multiply(n, stride);
        stats.page_table_bytes = multiply(n, tables);
        stats.peak_bytes = std::max(stats.peak_bytes, stats.committed_bytes);
        adopt = true;
        std::fprintf(stderr, "[ssd_cpu_sink_cache] reason=load slots=%zu of=%zu slot_bytes=%zu committed_bytes=%llu us=%.0f threads=%zu pages=%s\n",
                n, entries.size(), stride, (unsigned long long) stats.committed_bytes, us, workers,
                touched ? "touched" : "populated");
        return n;
    }
    // The first decode token after a prefill (partial reclaim, not elastic): the slots the prefill gave back (the room
    // it held for its pages and its buffers, given back at its start) come back as far as the room allows now (an
    // automatic budget: geometry's price of a slot past the metadata room; a fixed one: all of them), so the cache
    // holds what one sized at this token would, within the arena's slots. They are paged in at their admission, as
    // every slot was without the load step. So are the enabled slots the load step did not commit (the room it saw
    // was smaller than the one geometry sized from, or it left the first prefill's pages): with an automatic budget
    // they take their room first (owed). `after`: "load" for the first request of an arena made at load, "prefill".
    // A room-sized cache grows here past the size it had, up to every slot of its arena, so a cache that started
    // short of memory takes the room that frees up later; one that had no room for its metadata learns its geometry
    // again at this request. A grow leaves one slot of room unused: the cache changes by whole slots, and a slot
    // enabled into the last of the room would be taken back by the next dip smaller than a slot, when it is filled.
    // `after` "decode": a later decode token of a room-sized cache; quiet: no line unless it grew.
    void regrow(const char * after, bool quiet = false) {
        if (!partial_reclaim || elastic || !stride || paused) { return; }
        const bool sized = room_sized();
        if (sized && entries.empty()) { stride = 0; std::fill(role_bytes, role_bytes + 3, 0); return; }
        if (!arena && !sized) { return; }
        const size_t before = enabled_slots();
        uint64_t more = entries.size() - before, surplus = 0, owed = 0;
        if (!more) { return; }
        if (stats.budget_bytes == auto_budget) {
            if (check_room(0, nullptr, &surplus) == room_unreadable || !slot_cost_bytes) { return; }
            for (const auto & e : entries) { owed += e.enabled && !e.resident; }
            // the room past the band (resize_band): a cache a device maps grows back only past it, and keeps it free
            const uint64_t keep = add(metadata_bytes, resize_band());
            const uint64_t room = surplus > keep ? (surplus - keep) / slot_cost_bytes : 0;
            more = std::min<uint64_t>(more, room > owed + 1 ? room - owed - 1 : 0);
            if (!regrow_step(more, quiet)) { return; }
        }
        enable_to(before + size_t(more));
        if (quiet && enabled_slots() == before) { return; }
        if (sized) { stats.capacity_bytes = std::max(stats.capacity_bytes, multiply(enabled_slots(), stride)); }
        std::fprintf(stderr, "[ssd_cpu_sink_cache] %s_regrow=1 before_slots=%zu after_slots=%zu of=%zu owed_slots=%llu surplus_bytes=%llu committed_bytes=%llu\n",
                after, before, enabled_slots(), entries.size(), (unsigned long long) owed, (unsigned long long) surplus,
                (unsigned long long) stats.committed_bytes);
    }
    // Host memory the cache may still commit before a reset: its enabled but not yet resident slots (an elastic
    // cache enables all of them again at the next decode phase), or before the first decode token maps the arena,
    // what geometry() will size it to for this slot size. Without a unified GPU tier the automatic size depends on
    // the cgroup at that time, and only the GPU tier of a unified device asks.
    uint64_t pending_bytes(size_t slot_bytes) const {
        if (!stats.budget_bytes || paused) { return 0; }
        if (arena) {
            const uint64_t usable = elastic ? stats.capacity_bytes : stats.enabled_bytes;
            return usable > stats.committed_bytes ? usable - stats.committed_bytes : 0;
        }
        if (!slot_bytes || layers.empty()) { return 0; }
        uint64_t budget = stats.budget_bytes;
        if (budget == auto_budget) {
            if (!tier_caches) { return 0; }
            budget = multiply(multiply(layers.size(), uint64_t(std::max(1, staging_per_layer))), slot_bytes);
        }
        return multiply(std::min(budget / slot_bytes, multiply(layers.size(), uint64_t(quota))), slot_bytes);
    }
    char * data(int index, int role) const {
        size_t offset = size_t(index) * stride;
        for (int r = 0; r < role; ++r) { offset += role_bytes[r]; }
        return arena + offset;
    }
    // Whether the layer's slots hold the expert or a read of it is on its way. Changes nothing: the next-layer
    // prefetch's statistics ask it for every rank of a hint, read or not.
    // holds() for every expert of a layer at once, one pass over its slots: out[expert] is 1 where holds() would be
    // true (out sized to the layer's experts, layer_experts).
    void holds_all(int32_t layer_id, std::vector<uint8_t> & out) const {
        out.assign(size_t(std::max(layer_experts, 0)), 0);
        if (!active || !arena) { return; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return; }
        const size_t layer_index = size_t(found - layers.begin());
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (e.enabled && (e.valid || e.reserved || e.inflight) && e.layer_index == layer_index && e.id >= 0 &&
                    size_t(e.id) < out.size()) {
                out[size_t(e.id)] = 1;
            }
        }
    }
    // The experts a device found in the RAM cache itself (the GPU expert lookup's usage log): counted as a run's hits
    // are (the token's selection counts once a layer, the window kept, the entries touched), so the policy keeps them.
    void touch(int32_t layer_id, const int32_t * ids, int n) {
        if (!active || !arena) { return; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end() || !found->count) { return; }
        layer & l = *found;
        const size_t layer_index = size_t(found - layers.begin());
        std::vector<int32_t> distinct;
        distinct.reserve(size_t(std::max(n, 0)));
        for (int k = 0; k < n; ++k) {
            if (ids[k] >= 0 && std::find(distinct.begin(), distinct.end(), ids[k]) == distinct.end()) {
                distinct.push_back(ids[k]);
            }
        }
        const bool repeat = l.seen && l.token == token;
        l.seen = true; l.token = token;
        try {
            if (!repeat && policy == count_decay2) {
                const double factor = std::exp2(-double(age_steps - l.count_step) / 2.0);
                for (auto & item : l.count_frequency) { item.second *= factor; }
                l.count_step = age_steps;
                for (int32_t id : distinct) { l.count_frequency[id] += 1.0; }
            }
            if (!repeat && (policy == lfu || policy == decay)) {
                for (int32_t id : distinct) {
                    auto & frequency = l.frequency[id];
                    if (frequency != UINT64_MAX) { ++frequency; }
                }
            }
        } catch (const std::bad_alloc &) {
            return; // counts are advice: without room for one, the policy goes on without it
        }
        for (int32_t id : distinct) {
            for (size_t i = l.begin; i < l.begin + l.count; ++i) {
                auto & e = entries[i];
                if (e.enabled && e.valid && e.layer_index == layer_index && e.id == id) {
                    e.last_touch = ++clock;
                    if (e.prefetched) { e.prefetched = false; ++prefetch_hits; }
                    break;
                }
            }
        }
    }
    bool holds(int32_t layer_id, int32_t expert) const {
        if (!active || !arena) { return false; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return false; }
        const size_t layer_index = size_t(found - layers.begin());
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (e.enabled && (e.valid || e.reserved || e.inflight) && e.layer_index == layer_index && e.id == expert) { return true; }
        }
        return false;
    }
    // Whether a grouped prefill's read of the layer's retained entries (prepare_prefill_read) could serve the expert, its
    // sources aside. holds() answers for decode: a prefill phase leaves the cache inactive, its retained entries readable.
    bool prefill_holds(int32_t layer_id, int32_t expert) const {
        if (!prefill_read || !arena || !stride || !stats.valid_bytes) { return false; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return false; }
        const size_t layer_index = size_t(found - layers.begin());
        for (const size_t i : lent) {
            const auto & e = entries[i];
            if (e.valid && e.resident && e.layer_index == layer_index && e.id == expert) { return true; }
        }
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (e.enabled && e.valid && e.resident && e.layer_index == layer_index && e.id == expert) { return true; }
        }
        return false;
    }
    // What a slot held when a grouped prefill's read-ahead took it, before its read was issued: a read never issued
    // gives the slot back as it was (prefetch_restore), and only an issued one evicts the entry (prefetch_issued).
    struct prefetch_prior {
        bool valid = false, prefetched = false;
        int32_t id = -1;
        size_t layer_index = 0;
        uint64_t last_touch = 0;
        source_key source[3] = {};
    };
    // Next-layer prefetch, of a decode run or of a grouped prefill (its read-ahead, where the prefill reads the retained
    // entries): take a resident, idle slot of the layer (a free one first, else the coldest) for an expert that is not
    // cached. The slot is inflight, invisible to lookups and allocation, until prefetch_done publishes it (or
    // prefetch_activate publishes it early as a hit that its run waits for). keep: per expert of the layer, 1 for one
    // whose entry the caller's pass is about to use, which is no victim (null: none). prior: where the slot's entry is
    // kept, not evicted, until its read is issued (null: evicted now).
    // Returns -2 when the expert is already cached or on its way, -1 when there is no slot.
    int prefetch_reserve(int32_t layer_id, int32_t expert, const ssd_cpu_sink_source * roles,
            const std::vector<uint8_t> * keep = nullptr, prefetch_prior * prior = nullptr) {
        if (!(active || prefill_read) || paused || !stats.budget_bytes || !arena || !stride) { return -1; }
        return reserve_slot(layer_id, expert, roles, keep, false, prior);
    }
    // At load (the sink's preload), before any request: an empty slot of the layer for an expert no request has named,
    // its read to follow as a prefetch's (prefetch_done publishes it). -1 when the layer has no empty slot.
    int preload_reserve(int32_t layer_id, int32_t expert, const ssd_cpu_sink_source * roles) {
        if (active || paused || !stats.budget_bytes || !arena || !stride) { return -1; }
        return reserve_slot(layer_id, expert, roles, nullptr, true);
    }
    int reserve_slot(int32_t layer_id, int32_t expert, const ssd_cpu_sink_source * roles,
            const std::vector<uint8_t> * keep, bool empty_only, prefetch_prior * prior = nullptr) {
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end() || !found->count) { return -1; }
        const size_t layer_index = size_t(found - layers.begin());
        source_key keys[3];
        for (int role = 0; role < 3; ++role) { keys[role] = key(roles[role]); }
        // an empty slot, else a backup (even of an expert `keep` names: the tier serves that one), else the coldest
        if (empty_only) { backup_slots.assign(found->count, 0); } else { find_backups(*found, layer_index); }
        int victim = -1, victim_rank = 3;
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (!e.enabled) { continue; }
            if ((e.valid || e.reserved || e.inflight) && e.layer_index == layer_index && e.id == expert &&
                    e.source[0] == keys[0] && e.source[1] == keys[1] && e.source[2] == keys[2]) { return -2; }
            if (!e.resident || e.reserved || e.inflight || e.leases || e.protected_now || e.lent) { continue; }
            const bool backup = backup_slots[i - found->begin] != 0;
            if (e.valid && !backup && (empty_only || (keep && e.id >= 0 && size_t(e.id) < keep->size() && (*keep)[size_t(e.id)]))) {
                continue;
            }
            const int rank = !e.valid ? 0 : backup ? 1 : 2;
            if (victim < 0 || rank < victim_rank || (rank == victim_rank && rank > 0 && colder(i, size_t(victim)))) {
                victim = int(i); victim_rank = rank;
            }
        }
        for (const size_t i : lent) {
            const auto & e = entries[i];
            if ((e.valid || e.inflight) && e.layer_index == layer_index && e.id == expert &&
                    e.source[0] == keys[0] && e.source[1] == keys[1] && e.source[2] == keys[2]) { return -2; }
        }
        if (victim < 0) { return -1; }
        auto & e = entries[size_t(victim)];
        take_victim(e, prior);
        e.id = expert; e.layer_index = layer_index; e.inflight = true; e.prefetched = false;
        e.generation = generation; e.last_touch = ++clock;
        for (int role = 0; role < 3; ++role) { e.source[role] = keys[role]; }
        return victim;
    }
    // A prefetch's victim: its entry is evicted now, or, with prior, kept there for the read's issue to evict.
    void take_victim(entry & e, prefetch_prior * prior) {
        if (prior) {
            prior->valid = e.valid; prior->prefetched = e.prefetched; prior->id = e.id;
            prior->layer_index = e.layer_index; prior->last_touch = e.last_touch;
            for (int role = 0; role < 3; ++role) { prior->source[role] = e.source[role]; }
        }
        if (e.valid) {
            e.valid = false; stats.valid_bytes -= stride;
            if (!prior) { evicted(e.prefetched); }
        }
    }
    void evicted(bool prefetched) {
        ++stats.evictions;
        if (prefetched) { ++prefetch_unused; }
    }
    // A read-ahead's read into the slot was issued: the entry the slot held is gone.
    void prefetch_issued(const prefetch_prior & prior) {
        if (prior.valid) { evicted(prior.prefetched); }
    }
    // A read-ahead's slot whose read was never issued: the slot holds what it held before the reservation, its bytes
    // untouched, and leaves the layer it was lent to.
    void prefetch_restore(int index, uint64_t reserved_generation, const prefetch_prior & prior) {
        if (index < 0 || size_t(index) >= entries.size() || reserved_generation != generation) { return; }
        auto & e = entries[size_t(index)];
        if (!e.inflight || e.generation != reserved_generation) { return; }
        e.inflight = false;
        if (e.lent) {
            e.lent = false;
            lent.erase(std::remove(lent.begin(), lent.end(), size_t(index)), lent.end());
        }
        e.id = prior.id; e.layer_index = prior.layer_index; e.last_touch = prior.last_touch; e.prefetched = prior.prefetched;
        for (int role = 0; role < 3; ++role) { e.source[role] = prior.source[role]; }
        if (prior.valid && e.enabled && e.resident) { e.valid = true; stats.valid_bytes += stride; }
        else if (prior.valid) { evicted(prior.prefetched); e.id = -1; e.prefetched = false; }
    }
    static bool lendable_now(const entry & e) {
        return e.enabled && e.resident && !e.reserved && !e.inflight && !e.leases && !e.protected_now && !e.lent;
    }
    // The slots a prefill read-ahead for `layer_id`, planned in the call for `calling`, may borrow once the layer has
    // no slot of its own left (prefetch_reserve), in the order its plan takes them (prefetch_borrow): idle slots of any
    // layer but these two, the calling one's entries being what its call is about to read. A borrowed slot serves the
    // borrower's prefill read once, then comes back empty (return_borrowed) for the next plan to borrow again, so that
    // a pass's read-ahead cycles one pool of slots, as large at the pass's first layers as at its last. The order costs
    // the pass the least first: empty slots, then backups, then the coldest entries of the layers this pass finished
    // (ones a later pass or decode may read), then the coldest of the layers it has yet to reach (ones this pass may
    // read). The first `costless` hold nothing the pass reads again; the rest may each cost the pass a hit. Ranked once
    // a plan: while a plan is made nothing else takes a slot, and its own layer's are not here.
    struct lendable_slots {
        std::vector<size_t> order;
        size_t costless = 0;
    };
    lendable_slots lendable(int32_t layer_id, int32_t calling) {
        lendable_slots slots;
        if (!prefill_read || paused || !stats.budget_bytes || !arena || !stride) { return slots; }
        struct candidate {
            int rank;
            std::pair<uint64_t, double> score; // as colder() compares two entries
            uint64_t touch;
            size_t index;
        };
        std::vector<candidate> candidates;
        for (const auto & l : layers) {
            if (l.id == calling || l.id == layer_id) { continue; }
            find_backups(l, size_t(&l - layers.data()));
            for (size_t i = l.begin; i < l.begin + l.count; ++i) {
                const auto & e = entries[i];
                if (!lendable_now(e)) { continue; }
                const int rank = !e.valid ? 0 : backup_slots[i - l.begin] ? 1 : l.id < calling ? 2 : 3;
                const auto cold = rank && policy != lru ? score(e.layer_index, e.id) : std::pair<uint64_t, double>{};
                candidates.push_back({ rank, cold, rank ? e.last_touch : 0, i });
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const candidate & a, const candidate & b) {
            return std::tie(a.rank, a.score, a.touch, a.index) < std::tie(b.rank, b.score, b.touch, b.index);
        });
        slots.order.reserve(candidates.size());
        for (const auto & c : candidates) {
            slots.order.push_back(c.index);
            slots.costless += c.rank < 3;
        }
        return slots;
    }
    // A grouped prefill's call for `layer_id`, its requests known: of the layer's entries its prefill read could serve
    // (prefill_holds), leaving out `landed` (what the read-ahead read for it), how many there are and how many hold an
    // expert `requested` names (indexed by expert id).
    std::pair<uint64_t, uint64_t> retained_use(int32_t layer_id, const std::vector<uint8_t> & requested,
            const std::vector<int> & landed) const {
        std::pair<uint64_t, uint64_t> use{ 0, 0 };
        if (!prefill_read || !arena || !stride) { return use; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return use; }
        const size_t layer_index = size_t(found - layers.begin());
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (!e.enabled || !e.valid || !e.resident || e.layer_index != layer_index || e.id < 0) { continue; }
            if (std::find(landed.begin(), landed.end(), int(i)) != landed.end()) { continue; }
            ++use.first;
            use.second += size_t(e.id) < requested.size() && requested[size_t(e.id)];
        }
        return use;
    }
    // Slot `index`, one lendable named, lent to a prefill read-ahead for `layer_id`; -1 when it is not idle any more.
    int prefetch_borrow(size_t index, int32_t layer_id, int32_t expert, const ssd_cpu_sink_source * roles,
            prefetch_prior * prior = nullptr) {
        if (!prefill_read || paused || !stats.budget_bytes || !arena || !stride || index >= entries.size()) {
            return -1;
        }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end() || !lendable_now(entries[index])) { return -1; }
        const int victim = int(index);
        auto & e = entries[index];
        take_victim(e, prior);
        e.id = expert; e.layer_index = size_t(found - layers.begin()); e.inflight = true; e.prefetched = false;
        e.lent = true; e.generation = generation; e.last_touch = ++clock;
        for (int role = 0; role < 3; ++role) { e.source[role] = key(roles[role]); }
        lent.push_back(size_t(victim));
        return victim;
    }
    // The borrowed slots back to their own layers, empty: all of them but those lent to `keep_layer`, whose call has
    // not read them yet (-1: all). A slot still read into or leased stays lent until a later call.
    void return_borrowed(int32_t keep_layer) {
        for (size_t k = 0; k < lent.size();) {
            const size_t index = lent[k];
            auto & e = entries[index];
            if ((keep_layer >= 0 && layers[e.layer_index].id == keep_layer) || e.inflight || e.leases) { ++k; continue; }
            if (e.valid) { e.valid = false; stats.valid_bytes -= stride; }
            e.id = -1; e.prefetched = false; e.lent = false;
            for (size_t l = 0; l < layers.size(); ++l) {
                if (index >= layers[l].begin && index < layers[l].begin + layers[l].count) { e.layer_index = l; break; }
            }
            lent.erase(lent.begin() + std::ptrdiff_t(k));
        }
    }
    // prefetched: a decode prefetch's entry, which its statistics follow until a run takes it (a grouped prefill's
    // read-ahead publishes an ordinary entry).
    void prefetch_done(int index, uint64_t reserved_generation, bool ok, bool prefetched = true) {
        if (index < 0 || size_t(index) >= entries.size() || reserved_generation != generation) { return; }
        auto & e = entries[size_t(index)];
        if (!e.inflight || e.generation != reserved_generation) { return; }
        e.inflight = false;
        if (e.valid) { // published early as a hit
            if (!ok) { e.valid = false; e.prefetched = false; e.id = -1; stats.valid_bytes -= stride; }
            return;
        }
        if (ok && e.enabled && e.resident) {
            e.valid = true; e.prefetched = prefetched; e.last_touch = ++clock;
            stats.valid_bytes += stride;
        } else {
            e.id = -1;
        }
    }
    bool prefetch_activate(int index, uint64_t reserved_generation) {
        if (index < 0 || size_t(index) >= entries.size() || reserved_generation != generation) { return false; }
        auto & e = entries[size_t(index)];
        if (!e.inflight || e.valid || e.generation != reserved_generation || !e.enabled || !e.resident) { return false; }
        e.valid = true; e.prefetched = true; e.last_touch = ++clock;
        stats.valid_bytes += stride;
        return true;
    }
    void prepare_prefill_read(std::vector<expert_request> & requests, int32_t layer_id, ssd_cpu_sink_stats & current) {
        if (!prefill_read || !arena || !stride || !stats.valid_bytes || requests.empty()) { return; }
        const auto found = std::find_if(layers.begin(), layers.end(),
            [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end() || !found->count) { return; }
        const size_t layer_index = size_t(found - layers.begin());

        // the layer's own slots, then the ones a read-ahead borrowed for it
        std::vector<size_t> slots(found->count);
        std::iota(slots.begin(), slots.end(), found->begin);
        slots.insert(slots.end(), lent.begin(), lent.end());
        for (auto & request : requests) {
            if (request.vram_slot >= 0 || request.cache_hit >= 0) { continue; }
            for (const size_t index : slots) {
                auto & e = entries[index];
                if (!e.enabled || !e.valid || !e.resident || e.layer_index != layer_index ||
                        e.id != request.id || !matches(e, request)) { continue; }
                acquire_lease(int(index), request);
                request.cache_hit = int(index);
                request.cache_lease = true;
                e.protected_now = true;
                ++current.cache_hits;
                current.cache_hit_bytes = add(current.cache_hit_bytes, stride);
                ++stats.prefill_hits;
                stats.prefill_hit_bytes = add(stats.prefill_hit_bytes, stride);
                ++stats.prefill_leases;
                break;
            }
        }
    }
    void release_prefill_leases(std::vector<expert_request> & requests) {
        for (auto & request : requests) {
            if (!request.cache_lease) { continue; }
            release_lease(request.cache_hit);
            request.cache_lease = false;
        }
    }
    void admit(const expert_request & request, ssd_cpu_sink_stats & current) {
        if (request.cache_admit < 0) { return; }
        auto & e = entries[request.cache_admit];
        if (!e.enabled || !e.resident) { throw std::runtime_error("CPU sink cache admitted a disabled slot"); }
        // All three reads completed and no compute worker retains this slot.
        // Publication changes metadata only; the expert payload never moves.
        e.valid = true; e.reserved = false;
        stats.valid_bytes += stride;
        stats.admitted_bytes += stride;
        ++current.cache_admitted; current.cache_admitted_bytes += stride;
    }
    void acquire_lease(int index, const expert_request & request) {
        auto & e = entries.at(size_t(index));
        if (!e.enabled || (!e.valid && !e.reserved) || e.id != request.id ||
                !matches(e, request) || e.leases == UINT32_MAX) {
            throw std::runtime_error("CPU sink cache lease identity mismatch");
        }
        ++e.leases;
    }
    void release_lease(int index) {
        auto & e = entries.at(size_t(index));
        if (!e.leases || e.reserved) { throw std::runtime_error("CPU sink cache lease released before completion"); }
        if (!--e.leases) { e.protected_now = false; }
    }
};

}} // namespace ssd::host
