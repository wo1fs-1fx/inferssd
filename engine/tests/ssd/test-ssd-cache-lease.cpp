// Inspect private metadata without creating workers, a GPU context or a payload
// arena. Real file identities exercise version rejection and RAM lease vetoes.
#include "ggml-ssd/host/expert-cache.h"
#include "test-resources.h"
#include <stdexcept>
#include <vector>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
using sink_cache = ssd::host::expert_cache;
#if !defined(_WIN32)
// How many of a range's pages are resident (mincore), or SIZE_MAX when it cannot tell.
static size_t pages_in_core(char * p, size_t bytes, size_t page) {
#if defined(__APPLE__)
    std::vector<char> in(bytes / page);
#else
    std::vector<unsigned char> in(bytes / page);
#endif
    if (mincore(p, bytes, in.data()) != 0) { return SIZE_MAX; }
    size_t n = 0;
    for (auto v : in) { n += (v & 1) != 0; }
    return n;
}
#endif
using sink_request = ssd::host::expert_request;
int main() {
    // As llama_backend_init does: on Windows ggml_time_us divides by the timer frequency this records.
    ggml_time_init();
    try {
    int checks = 0;
    auto require = [&](bool ok) { ++checks; if (!ok) throw std::runtime_error("cache lease assertion"); };
    const std::string path = test_resources::temp_file("ssd-cache-lease");
    const int fd = ssd::platform::open_buffered(path.c_str()); require(fd >= 0);
    ssd::host::expert_cache_options configuration;
    configuration.require_shared = false; configuration.cache_policy = "lru";
    sink_cache cache(configuration); sink_cache::layer layer; layer.id = 1; layer.count = 1;
    cache.layers.push_back(layer); cache.entries.resize(1); cache.stride = 12288;
    sink_request r; r.id = 5;
    auto & e = cache.entries[0]; e.id = 5; e.valid = e.resident = e.enabled = true;
    for (int role = 0; role < 3; ++role) {
        r.role[role] = {fd,uint64_t(role)*4096,4096}; e.source[role] = sink_cache::key(r.role[role]);
    }
    cache.stats.valid_bytes = cache.stats.committed_bytes = cache.stride;
    cache.acquire_lease(0,r); require(e.leases == 1);
    e.protected_now = true; cache.release_lease(0); require(!e.protected_now && !e.leases && e.valid);
    {
        // A read-ahead slot comes from an entry its pass is not likely to use (keep), the older one first otherwise;
        // a load-time preload takes only an empty slot, and none while decode runs.
        sink_cache c(configuration); sink_cache::layer l; l.id = 1; l.count = 2;
        c.layers.push_back(l); c.entries.resize(2); c.stride = 12288; c.stats.budget_bytes = 1; c.prefill_read = true;
        for (int role = 0; role < 3; ++role) { c.role_bytes[role] = 4096; }
        std::vector<char> arena(2 * c.stride); c.arena = arena.data();
        for (int i = 0; i < 2; ++i) {
            auto & x = c.entries[size_t(i)]; x.id = 5 + i; x.valid = x.resident = x.enabled = true; x.last_touch = uint64_t(i + 1);
        }
        c.stats.valid_bytes = 2 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(8 + role)*4096,4096}; }
        std::vector<uint8_t> keep(16, 0); keep[5] = 1;
        require(c.prefetch_reserve(1, 9, n.role) == 0);
        c.prefetch_done(0, c.generation, false);
        c.entries[0].id = 5; c.entries[0].valid = true; c.stats.valid_bytes += c.stride;
        require(c.prefetch_reserve(1, 9, n.role, &keep) == 1 && c.entries[0].valid && c.entries[1].inflight);
        c.prefetch_done(1, c.generation, true, false);
        require(c.entries[1].valid && c.entries[1].id == 9 && !c.entries[1].prefetched);
        require(c.preload_reserve(1, 11, n.role) == -1);
        c.entries[0].valid = false; c.stats.valid_bytes -= c.stride;
        c.active = true; require(c.preload_reserve(1, 11, n.role) == -1); c.active = false;
        require(c.preload_reserve(1, 11, n.role) == 0 && c.entries[0].inflight);
        c.prefetch_done(0, c.generation, false);
        // A copy of an expert the GPU tier holds (tier_held) is a backup: a read-ahead takes its slot before any other
        // entry's, even one older, and even where the pass is likely to use the expert (the tier serves it).
        c.entries[0].id = 5; c.entries[0].valid = true; c.entries[0].last_touch = 1; c.stats.valid_bytes += c.stride;
        c.entries[1].last_touch = 2;
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int i = 0; i < count; ++i) { held[i] = layer == 1 && experts[i] == 9; } };
        keep[9] = 1;
        require(c.prefetch_reserve(1, 12, n.role, &keep) == 1 && c.entries[0].valid && c.entries[1].inflight);
        c.prefetch_done(1, c.generation, false);
        // A prefill read-ahead's slot keeps its entry until a read into it is issued: one never issued comes back as it
        // was, with its bytes counted again and no eviction; an issued one evicts it once.
        c.tier_held = nullptr;
        c.entries[1].id = 6; c.entries[1].valid = true; c.entries[1].last_touch = 3; c.stats.valid_bytes += c.stride;
        const auto before = c.stats.valid_bytes, evictions = c.stats.evictions;
        sink_cache::prefetch_prior prior;
        const int slot = c.prefetch_reserve(1, 13, n.role, nullptr, &prior);
        require(slot >= 0 && prior.valid && c.entries[size_t(slot)].inflight && !c.entries[size_t(slot)].valid &&
                c.stats.evictions == evictions);
        const int32_t held = prior.id;
        c.prefetch_restore(slot, c.generation, prior);
        require(!c.entries[size_t(slot)].inflight && c.entries[size_t(slot)].valid && c.entries[size_t(slot)].id == held &&
                c.stats.valid_bytes == before && c.stats.evictions == evictions);
        require(c.prefetch_reserve(1, 13, n.role, nullptr, &prior) == slot);
        c.prefetch_issued(prior);
        c.prefetch_done(slot, c.generation, true, false);
        require(c.entries[size_t(slot)].valid && c.entries[size_t(slot)].id == 13 && c.stats.evictions == evictions + 1 &&
                c.stats.valid_bytes == before);
        c.arena = nullptr; // the test's own buffer
    }
    {
        // A slot lent to a later layer (prefetch_borrow) and never read into goes back to its own layer as it was.
        sink_cache c(configuration); c.prefill_read = true; c.stats.budget_bytes = 1; c.stride = 12288;
        for (int role = 0; role < 3; ++role) { c.role_bytes[role] = 4096; }
        for (int id = 1; id <= 2; ++id) { sink_cache::layer l; l.id = id; l.begin = size_t(id - 1); l.count = 1; c.layers.push_back(l); }
        c.entries.resize(2);
        std::vector<char> arena(2 * c.stride); c.arena = arena.data();
        auto & own = c.entries[0]; own.id = 4; own.layer_index = 0; own.valid = own.resident = own.enabled = true;
        c.entries[1].layer_index = 1; c.entries[1].resident = c.entries[1].enabled = true;
        c.entries[1].id = 7; c.entries[1].valid = true;
        c.stats.valid_bytes = 2 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(20 + role)*4096,4096}; }
        sink_cache::prefetch_prior prior;
        require(c.lendable(2, 2).order == std::vector<size_t>({ 0 }) && c.lendable(2, 2).costless == 1);
        require(c.prefetch_borrow(0, 2, 9, n.role, &prior) == 0 && own.lent && own.layer_index == 1 && c.lent.size() == 1);
        c.prefetch_restore(0, c.generation, prior);
        require(!own.lent && c.lent.empty() && own.layer_index == 0 && own.id == 4 && own.valid &&
                c.stats.valid_bytes == 2 * c.stride && !c.stats.evictions);
        c.arena = nullptr;
    }
    {
        // Four layers of two slots, the call for layer 2 planning layer 3's read-ahead: it may borrow no slot of either
        // layer, an empty slot first (layer 4's), then the coldest entry of the finished layer 1, then layer 4's, which
        // the pass has yet to reach, however old, the one slot whose entry the pass may still read. A lent slot is
        // lendable no more. Of layer 1's entries a call names one: what its read-ahead read for it aside, it used one.
        sink_cache c(configuration); c.prefill_read = true; c.stats.budget_bytes = 1; c.stride = 12288;
        for (int role = 0; role < 3; ++role) { c.role_bytes[role] = 4096; }
        for (int id = 1; id <= 4; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(2 * (id - 1)); l.count = 2; c.layers.push_back(l);
        }
        c.entries.resize(8);
        std::vector<char> arena(8 * c.stride); c.arena = arena.data();
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i];
            x.layer_index = i / 2; x.id = int32_t(20 + i); x.valid = x.resident = x.enabled = true;
            x.last_touch = 100 - i; // a later layer's entries are older
        }
        c.entries[7].valid = false; c.entries[7].id = -1;
        c.stats.valid_bytes = 7 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(40 + role)*4096,4096}; }
        std::vector<uint8_t> requested(64, 0); requested[20] = 1;
        require(c.retained_use(1, requested, {}) == std::pair<uint64_t, uint64_t>(2, 1));
        require(c.retained_use(1, requested, { 0 }) == std::pair<uint64_t, uint64_t>(1, 0));
        const auto lent = c.lendable(3, 2);
        const auto & order = lent.order;
        require(order == std::vector<size_t>({ 7, 1, 0, 6 }) && lent.costless == 3);
        for (size_t k = 0; k < order.size(); ++k) {
            sink_cache::prefetch_prior prior;
            require(c.prefetch_borrow(order[k], 3, int32_t(30 + k), n.role, &prior) == int(order[k]));
            require(c.prefetch_borrow(order[k], 3, int32_t(40 + k), n.role, &prior) == -1);
        }
        require(c.lent.size() == 4 && c.lendable(3, 2).order.empty());
        for (size_t i = 2; i < 6; ++i) { require(!c.entries[i].lent && !c.entries[i].inflight && c.entries[i].valid); }
        c.arena = nullptr;
    }
    {
        // A guard's shrink for room: a layer whose slots past its share are busy leaves the rest to the others' coldest
        // idle slots, and every busy slot stays.
        sink_cache c(configuration); c.partial_reclaim = true; c.stride = 3 * c.page_size;
        for (int id = 1; id <= 2; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(4 * (id - 1)); l.count = 4; c.layers.push_back(l);
        }
        c.entries.resize(8);
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i]; x.enabled = true; x.layer_index = i / 4; x.id = int32_t(i % 4); x.last_touch = i + 1;
        }
        c.stats.enabled_bytes = 8 * c.stride;
        for (size_t i = 1; i < 4; ++i) { c.entries[i].leases = 1; } // layer 1: one idle slot of four
        require(c.shrink_to(4, true, "test", false) == 4);
        require(c.entries[1].enabled && c.entries[2].enabled && c.entries[3].enabled && !c.entries[0].enabled);
        size_t second = 0;
        for (size_t i = 4; i < 8; ++i) { second += c.entries[i].enabled; }
        require(second == 1 && c.entries[7].enabled); // the coldest of layer 2 went, its warmest stayed
        // a strict shrink (a phase boundary) keeps each layer to its share and refuses a busy one
        c.enable_to(8);
        c.entries[0].leases = 1;
        bool refused = false;
        try { c.shrink_to(4, false, "test", true); } catch (const std::runtime_error &) { refused = true; }
        require(refused);
    }
    {
        // A cache a device maps changes size in steps with a band of room between them (resize_band): a fiftieth of the
        // cache, between 128 MiB and 1 GiB; none where no device maps the slots.
        sink_cache c(configuration);
        c.stats.capacity_bytes = 44804014080ull; // Qwen3.8 Flash Next's on a 96 GB Mac
        require(c.resize_band() == 0);
        c.device_spare = 1;
        require(c.resize_band() == 44804014080ull / 50);
        c.stats.capacity_bytes = 1ull << 30;
        require(c.resize_band() == 128ull << 20);
        c.stats.capacity_bytes = 200ull << 30;
        require(c.resize_band() == 1ull << 30);
        // a decode token's regrow (quiet) is a step of half the band at least; after a prompt, any regrow
        c.stats.capacity_bytes = 44804014080ull;
        c.slot_cost_bytes = 2785280; // a slot of Qwen3.8 Flash Next's experts
        require(!c.regrow_step(160, true) && c.regrow_step(161, true));
        require(c.regrow_step(1, false) && !c.regrow_step(0, false) && !c.regrow_step(0, true));
        c.device_spare = 0;
        require(c.regrow_step(1, true));
        c.stats.capacity_bytes = 0; c.slot_cost_bytes = 0;
    }
    {
        // A cache that keeps a stand-in for a device (device_spare: each layer's first slot, never enabled) gives back
        // each layer's highest slots, and the victims below them take their experts, bytes and entries, so that the
        // enabled slots stay one range from the first; the experts evicted are the coldest, as without the device.
        const size_t page = ssd::platform::page_size();
        const size_t stride = 3 * page, slots = 8;
        char * arena = static_cast<char *>(ssd::platform::arena_reserve(slots * stride, stride));
        require(arena != nullptr);
        // the arena is the test's: a cache must not release it
        const auto drop = [](sink_cache * p) { p->arena = nullptr; delete p; };
        auto fresh = [&](bool spare) {
            std::unique_ptr<sink_cache, decltype(drop)> c(new sink_cache(configuration), drop);
            c->partial_reclaim = true; c->stride = stride; c->arena = arena; c->device_spare = spare ? 1 : 0;
            for (int role = 0; role < 3; ++role) { c->role_bytes[role] = page; }
            sink_cache::layer l; l.id = 1; l.begin = 0; l.count = slots; c->layers.push_back(l);
            c->entries.resize(slots);
            for (size_t i = 1; i < slots; ++i) {
                require(ssd::platform::arena_commit(arena + i * stride, stride));
                std::memset(arena + i * stride, int(i), stride);
                auto & x = c->entries[i]; x.layer_index = 0; x.id = int32_t(10 + i);
                x.valid = x.resident = x.enabled = true; x.last_touch = 100 + i;
            }
            c->stats.enabled_bytes = c->stats.committed_bytes = c->stats.valid_bytes = (slots - 1) * stride;
            return c;
        };
        auto filled = [&](size_t slot, int with) {
            for (size_t b = 0; b < stride; b += page) { if (arena[slot * stride + b] != char(with)) { return false; } }
            return arena[slot * stride + stride - 1] == char(with);
        };
        {
            auto c = fresh(true);
            c->entries[2].last_touch = 1; c->entries[4].last_touch = 2; // the coldest: experts 12 and 14
            require(c->shrink_to(5, false, "test", true) == 5);
            for (size_t i = 1; i <= 5; ++i) { require(c->entries[i].enabled && c->entries[i].valid && c->entries[i].resident); }
            for (size_t i = 6; i < slots; ++i) { require(!c->entries[i].enabled && !c->entries[i].resident && c->entries[i].was_released); }
            require(!c->entries[0].enabled);
            // the coldest victim took the highest slot's expert (17), the next the one below it (16)
            require(c->entries[2].id == 17 && filled(2, 7) && c->entries[2].last_touch == 107);
            require(c->entries[4].id == 16 && filled(4, 6) && c->entries[4].last_touch == 106);
            require(c->entries[1].id == 11 && filled(1, 1) && c->entries[3].id == 13 && c->entries[5].id == 15);
            require(c->stats.evictions == 2 && c->stats.valid_bytes == 5 * stride && c->stats.committed_bytes == 5 * stride &&
                    c->stats.enabled_bytes == 5 * stride && c->stats.released_bytes == 2 * stride);
        }
        {
            // a victim that is the highest slot goes itself; a busy highest slot leaves its victim where it is
            auto c = fresh(true);
            c->entries[7].last_touch = 1; c->entries[3].last_touch = 2; c->entries[6].protected_now = true;
            require(c->shrink_to(5, false, "test", false) == 5);
            require(!c->entries[7].enabled && !c->entries[3].enabled && c->entries[6].enabled && c->entries[6].id == 16);
            require(c->stats.evictions == 2 && c->stats.valid_bytes == 5 * stride);
        }
        {
            // an empty highest slot goes instead of an empty victim; a victim whose pages are not committed stays a hole
            // under a highest slot that holds an expert (a shrink commits nothing)
            auto c = fresh(true);
            c->entries[7].valid = false; c->entries[2].valid = false; c->stats.valid_bytes -= 2 * stride;
            c->entries[2].last_touch = 1; c->entries[7].last_touch = 2;
            require(c->shrink_to(6, false, "test", false) == 6); // one: empty 2 is the coldest, empty 7 goes for it
            require(c->entries[2].enabled && !c->entries[2].valid && !c->entries[7].enabled && c->stats.evictions == 0);
            ssd::platform::arena_discard(arena + 2 * stride, stride);
            c->entries[2].resident = false; c->stats.committed_bytes -= stride;
            require(c->shrink_to(5, false, "test", false) == 5); // empty 2 not committed: it goes, under expert 16
            require(!c->entries[2].enabled && c->entries[6].enabled && c->entries[6].id == 16);
        }
        {
            // without a device the victims go where they are, as before
            auto c = fresh(false);
            c->entries[2].last_touch = 1; c->entries[4].last_touch = 2;
            require(c->shrink_to(5, false, "test", true) == 5);
            require(!c->entries[2].enabled && !c->entries[4].enabled && c->entries[7].enabled && c->entries[7].id == 17 &&
                    filled(7, 7) && c->stats.evictions == 2);
        }
        {
            // a guard's shrink: what a busy layer could not give comes from the others' coldest idle slots, each given
            // back as its layer's highest
            auto c = fresh(true);
            c->layers[0].count = 4;
            sink_cache::layer second; second.id = 2; second.begin = 4; second.count = 4; c->layers.push_back(second);
            c->entries[4].enabled = c->entries[4].valid = false; c->entries[4].id = -1; // layer 2's stand-in
            ssd::platform::arena_discard(arena + 4 * stride, stride); c->entries[4].resident = false;
            c->stats.enabled_bytes = c->stats.committed_bytes = c->stats.valid_bytes = 6 * stride;
            for (size_t i = 5; i < 8; ++i) { c->entries[i].layer_index = 1; }
            for (size_t i = 1; i < 4; ++i) { c->entries[i].leases = 1; } // layer 1 busy
            c->entries[5].last_touch = 1; c->entries[6].last_touch = 2;
            require(c->shrink_to(4, true, "test", false) == 4);
            require(c->entries[5].enabled && !c->entries[6].enabled && !c->entries[7].enabled && c->entries[5].id == 17 &&
                    filled(5, 7) && c->stats.evictions == 2);
            for (size_t i = 1; i < 4; ++i) { c->entries[i].leases = 0; }
        }
        {
            // a device's mapping commits the enabled slots the cache had not committed: they count as committed, a slot a
            // read is reserved for or one never enabled stays as it is, and one given back before counts as refaulted
            auto c = fresh(true);
            c->entries[5].resident = c->entries[6].resident = c->entries[7].resident = false;
            c->entries[5].valid = c->entries[6].valid = c->entries[7].valid = false;
            c->stats.committed_bytes = c->stats.valid_bytes = 4 * stride;
            c->entries[6].reserved = true; c->entries[7].was_released = true;
#if !defined(_WIN32)
            // the slots it does not hold are fresh pages, as a discard leaves them; the mapping touches the ones it
            // commits, so that the OS charges them to the process (macOS charges no page the device wires first)
            for (size_t i : {size_t(5), size_t(6), size_t(7)}) { require(ssd::platform::arena_discard(arena + i * stride, stride)); }
            require(pages_in_core(arena + 5 * stride, 3 * stride, page) == 0);
#endif
            for (size_t i = 0; i < slots; ++i) { c->commit_for_device(i); }
            require(c->entries[5].resident && !c->entries[6].resident && c->entries[7].resident && !c->entries[0].resident);
            require(c->stats.committed_bytes == 6 * stride && c->stats.refaulted_bytes == stride && !c->entries[7].was_released);
#if !defined(_WIN32)
            require(pages_in_core(arena + 5 * stride, stride, page) == stride / page);
            require(pages_in_core(arena + 6 * stride, stride, page) == 0); // reserved: its read commits it
            require(pages_in_core(arena + 7 * stride, stride, page) == stride / page);
#endif
            // a slot it holds keeps its bytes
            require(filled(1, 1) && filled(3, 3) && c->entries[3].id == 13);
            c->entries[6].reserved = false;
        }
        ssd::platform::arena_release(arena, slots * stride);
    }
    ssd::platform::close_fd(fd); test_resources::remove_file(path); std::printf("CACHE_LEASE_PASS assertions=%d payload_allocated=0\n",checks); return 0;
} catch (const std::exception & e) { std::fprintf(stderr,"CACHE_LEASE_FAIL: %s\n",e.what()); return 1; } }
