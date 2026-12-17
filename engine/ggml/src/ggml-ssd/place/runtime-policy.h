#pragma once
// Numeric policy boundary. Observations are copied scalars or borrowed expert
// arrays; plans contain request/rank indices, never sink, cache, worker or device
// handles. The executor gathers observations and applies each action at its
// existing synchronization point. All learned state belongs to one executor.
#include "layer-plan.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <cstdint>
#include <utility>
#include <vector>

namespace ssd { namespace place {

struct decode_learning {
    double cpu_expert_us = 0, read_bytes_per_us = 0;
    std::deque<std::pair<double, double>> reads;
    double early = 0, fixed_us = 0, cpu_alone_us = 0, cpu_shared_us = 0;
    double cpu_moved() const {
        return cpu_alone_us > 0 && cpu_shared_us > 0 ? std::max(1.0, cpu_shared_us / cpu_alone_us) : 1.0;
    }
};
struct expert_feedback { double expert_us, early_us; bool no_reads, moved; };
inline void observe_expert(decode_learning & s, const expert_feedback & f) {
    s.cpu_expert_us = s.cpu_expert_us > 0 ? 0.9 * s.cpu_expert_us + 0.1 * f.expert_us : f.expert_us;
    if (f.expert_us > 0) {
        const double early = f.early_us / f.expert_us;
        s.early = s.early > 0 ? 0.9 * s.early + 0.1 * early : early;
        if (f.no_reads) {
            double & line = f.moved ? s.cpu_shared_us : s.cpu_alone_us;
            line = line > 0 ? 0.9 * line + 0.1 * f.expert_us : f.expert_us;
        }
    }
}
inline void observe_read_rate(decode_learning & s, uint64_t read_bytes, double io_us) {
    if (read_bytes && io_us > 0) {
        const double rate = double(read_bytes) / io_us;
        s.read_bytes_per_us = s.read_bytes_per_us > 0 ? 0.9 * s.read_bytes_per_us + 0.1 * rate : rate;
    }
}
inline double observe_layer(decode_learning & s, uint64_t read_bytes, double io_us, double lanes_us, double total_us) {
    if (read_bytes && io_us > 0) {
        s.reads.emplace_back(double(read_bytes) / 1e6, io_us);
        if (s.reads.size() > 64) { s.reads.pop_front(); }
    }
    const double fixed = std::max(0.0, total_us - lanes_us);
    s.fixed_us = s.fixed_us > 0 ? 0.9 * s.fixed_us + 0.1 * fixed : fixed;
    return fixed;
}
// The CPUs a decode pool leaves to the machine's other work while decode runs (the GPU backend's threads, the reads,
// other processes): the work's measured CPUs, other_ns of busy time over wall_ns, rounded up. The counters put the
// sums within error_ns; while that band holds a whole number of CPUs the current choice stays, since the measurement
// cannot tell the two counts apart.
inline int decode_reserve(int current, double other_ns, double wall_ns, double error_ns) {
    if (!(wall_ns > 0)) { return current; }
    const int low = std::max(0, int(std::ceil((other_ns - error_ns) / wall_ns)));
    const int high = std::max(0, int(std::ceil((other_ns + error_ns) / wall_ns)));
    return low == high ? low : current;
}
// Decode's threads: its pool, within the CPUs the reserve leaves of `cpus`, at least one.
inline int decode_participants(int pool, int cpus, int reserve) { return std::max(1, std::min(pool, cpus - reserve)); }

struct cost_lines {
    double cpu_fixed_us = 204.0, cpu_route_us = 87.0;
    double gpu_fixed_us = 25.0, gpu_route_us = 8.2;
    double gpu_host_fixed_us = 0.0, gpu_host_route_us = 0.0;
    double link_gbps = 6.74, pageable_gbps = 0.0;
    double drive_gbps = 0.0, drive_fixed_us = 0.0;
    double gpu_overhead_fixed_us = 0.0, gpu_token_us = -1.0;
};
struct lane_measurement {
    double resident_call_us, resident_expert_us, host_call_us, host_expert_us;
    int vector_tokens;
    double copy_us_per_mb, pageable_us_per_mb, link_busy_us;
    bool in_place, in_place_only;
};
struct lane_geometry {
    uint64_t token_bytes, output_bytes;
    bool batched, in_place;
};
// One line's samples: the last `window` layers that measured it. A layer that did not (a pass whose experts all
// stayed on the CPU, a layer without reads) tells nothing about that line and leaves its samples as they are; counted
// as a sample, it would push out the layers that fix the line. A short pass that ends a request (a few tokens, every
// expert on the CPU) then left the GPU lane's line one sample of one route an expert, and the next prompt's first
// layers priced the lane at 101 us a route against the 0.94 it had measured, keeping their experts on the CPU.
template <class T> struct prefill_line_window {
    std::vector<T> items;
    size_t next = 0;
    void push(const T & item, size_t window) {
        window = std::max<size_t>(1, window);
        if (items.size() < window) { items.push_back(item); } else { items[next] = item; }
        next = (next + 1) % window;
    }
};
struct prefill_overhead_sample { double tokens, us; };
struct prefill_read_sample { double bytes = 0, us = 0; };
struct prefill_learning {
    ssd_prefill_fit cpu_fit;
    size_t window = 0;
    prefill_line_window<ssd_prefill_fit> cpu, gpu, gpu_host;
    prefill_line_window<prefill_overhead_sample> overhead;
    prefill_read_sample reads; // the newest layer with reads
    uint64_t calibrations = 0;
};
inline double overhead_row_prior(const cost_lines & prior, const lane_geometry & lane, double locked_us_per_mb) {
    if (prior.gpu_token_us >= 0.0) { return prior.gpu_token_us; }
    const double us_per_mb = locked_us_per_mb > 0.0 ? locked_us_per_mb : 1e3 / prior.link_gbps;
    return (double(lane.token_bytes) + double(lane.output_bytes)) / 1e6 * us_per_mb;
}
// The drive's prefill sample: the newest layer with reads. A layer reads hundreds of experts, which fix the drive's
// rate to about 2%, and a drive changes speed at once (a throttled volume, a hot drive), so an older layer can only
// make the line late. On the RTX 5090 VM, replaying 40 servers' 1,754 layers, the newest layer alone predicted the next
// layer's reads within 4.0% on average at a steady rate, against 28% for the pass's 40 layers, and within 56% just
// after a slow span, against 113%. Layers without reads (every expert a cache hit) keep it.
inline void prefill_reads(const prefill_learning & s, ssd_prefill_fit & drive) {
    if (s.reads.bytes > 0.0 && s.reads.us > 0.0) { drive.add(s.reads.bytes / 1e6, s.reads.us); }
}
inline ssd_place_table make_table(const cost_lines & s, const cost_lines & prior,
        const decode_learning & decode, const prefill_learning & prefill,
        const lane_measurement & c, const lane_geometry & lane, int ntokens, double route_bytes) {
    ssd_place_table t;
    t.cpu_fixed_us = s.cpu_fixed_us; t.cpu_route_us = s.cpu_route_us;
    t.cpu_one_us = decode.cpu_expert_us > 0 ? decode.cpu_expert_us : s.cpu_fixed_us + s.cpu_route_us;
    t.cpu_early = std::clamp(decode.early, 0.0, 1.0);
    t.cpu_moved = decode.cpu_moved();
    t.vector.device = { c.resident_call_us, c.resident_expert_us, 0.0 };
    t.vector.moved = { c.host_call_us > 0 ? c.host_call_us : c.resident_call_us,
        c.host_expert_us > 0 ? c.host_expert_us : c.resident_expert_us, 0.0 };
    t.vector_tokens = c.vector_tokens > 0 ? c.vector_tokens : 1;
    t.batched.device = { 0.0, s.gpu_fixed_us, s.gpu_route_us };
    if (s.gpu_host_fixed_us > 0 || s.gpu_host_route_us > 0) { t.batched.moved = { 0.0, s.gpu_host_fixed_us, s.gpu_host_route_us }; }
    t.locked_us_per_mb = c.copy_us_per_mb;
    const double rows_us_per_mb = c.copy_us_per_mb > 0 ? c.copy_us_per_mb : 1e3 / s.link_gbps;
    t.pageable_us_per_mb = c.pageable_us_per_mb > 0 ? c.pageable_us_per_mb :
        1e3 / (s.pageable_gbps > 0 ? s.pageable_gbps : s.link_gbps);
    t.link_busy_us = c.link_busy_us;
    t.in_place = c.in_place && (t.one(ntokens) || (lane.batched && lane.in_place));
    t.in_place_only = c.in_place_only;
    t.route_us = t.one(ntokens) ? 0.0 : route_bytes / 1e6 * rows_us_per_mb;
    t.overhead_fixed_us = s.gpu_overhead_fixed_us;
    t.token_us = s.gpu_token_us >= 0 ? s.gpu_token_us : overhead_row_prior(prior, lane, c.copy_us_per_mb);
    ssd_prefill_fit drive;
    for (const auto & x : decode.reads) { drive.add(x.first, x.second); }
    prefill_reads(prefill, drive);
    double fixed = s.drive_fixed_us, slope = s.drive_gbps > 0 ? 1e3 / s.drive_gbps :
        decode.read_bytes_per_us > 0 ? 1e6 / decode.read_bytes_per_us : 0.0;
    if (drive.n > 0) { ssd_prefill_fit_line(drive, s.drive_fixed_us, slope > 0 ? slope : 1.0, fixed, slope); }
    t.drive_fixed_us = fixed; t.drive_us_per_mb = slope;
    return t;
}

struct decode_plan {
    bool valid = false;
    std::vector<uint8_t> gpu;
    double predicted_us = 0, cpu_only_us = 0;
    size_t residents = 0, ram = 0, misses = 0, candidates = 0, moves = 0, locked = 0;
    size_t pending = 0, pending_moves = 0;
};
inline void describe_decode(decode_plan & plan, std::vector<ssd_place_item> & items, const std::vector<double> & pending) {
    plan.residents = plan.ram = plan.misses = plan.locked = plan.pending = plan.pending_moves = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        auto & x = items[i];
        if (x.resident) { ++plan.residents; continue; }
        if (x.routes <= 0) { continue; }
        if (!x.read) {
            ++plan.ram; plan.locked += x.movable && x.locked;
            x.pending_mb = pending[i];
            plan.pending += pending[i] > 0.0;
        } else { ++plan.misses; }
    }
}
inline ssd_place_result plan_decode(decode_plan & plan, const ssd_place_table & table,
        size_t ring_slots, const std::vector<ssd_place_item> & items, const ssd_place_limits & limits) {
    auto placed = ssd_place_layer(table, 1, ring_slots, items.data(), items.size(), limits);
    plan.gpu = placed.gpu;
    for (size_t i : placed.moved) { plan.pending_moves += items[i].pending_mb > 0.0; }
    plan.cpu_only_us = placed.time_none; plan.predicted_us = placed.time;
    plan.candidates = placed.candidates; plan.moves = placed.moved.size(); plan.valid = true;
    return placed;
}
struct lock_plan { std::vector<size_t> requests; double saved_us = 0; bool considered = false; };
inline lock_plan plan_locks(const ssd_place_table & table, size_t ring_slots,
        const std::vector<ssd_place_item> & items, const ssd_place_limits & limits, double current_us) {
    std::vector<size_t> unlocked;
    auto would = items;
    for (size_t i = 0; i < items.size(); ++i) {
        auto & x = would[i];
        if (x.resident || x.routes <= 0) { continue; }
        if (x.read) { x.movable = false; continue; }
        if (x.movable && !x.locked) { x.locked = true; unlocked.push_back(i); }
    }
    lock_plan result;
    if (unlocked.empty()) { return result; }
    result.considered = true;
    ssd_place_table free_copy = table;
    if (!(free_copy.locked_us_per_mb > 0)) { free_copy.locked_us_per_mb = 1e-12; }
    auto alt = ssd_place_layer(free_copy, 1, ring_slots, would.data(), would.size(), limits);
    result.saved_us = current_us - alt.time;
    result.requests = std::move(alt.moved);
    result.requests.erase(std::remove_if(result.requests.begin(), result.requests.end(), [&](size_t i) {
        return std::find(unlocked.begin(), unlocked.end(), i) == unlocked.end();
    }), result.requests.end());
    return result;
}

struct prefetch_plan { int layer, ranks; bool hinted, open_gate; };
inline prefetch_plan plan_prefetch(int next_layer, int hint_layer, int hint_n, int topk, bool demand_reads) {
    const bool hinted = hint_n && next_layer >= 0 && hint_layer == next_layer;
    return {next_layer, hinted ? std::min(topk, hint_n) : 0, hinted, !demand_reads};
}
// How likely the next layer selects a novel expert of a hint rank: the share of the rank's novel experts it selected,
// by the rule of succession (no evidence: one half).
inline double prefetch_use_probability(uint64_t selected, uint64_t novel) {
    return (double(selected) + 1.0) / (double(novel) + 2.0);
}
// What a speculative read of an expert is worth, in reads of it: p what the read gains if it lands (the chance the
// next layer uses the expert, less the chance the pass would have used what its slot held); after the drive's idle
// window opens, issue_us when the read is issued and start_us when the drive gets to it (at its issue where a reader
// takes one read at a time, later where the reads ahead of it are in flight with it); read_us how long the drive
// takes on it; windows the idle windows seen (length in us, weight). A window that ends after the read saves a read
// if the expert is used. One that ends during it, a share r of the read left: the done part (1 - r) is saved if the
// expert is used. A wrong read competes with new demand with estimated probability (1 - no_demand_probability).
// The score is p * (1 - r) - (1 - p) * (1 - no_demand_probability) * r. An issued read that has not started has
// r = 1. A read not yet issued can be dropped at no cost. With no observed window the score is p.
inline double prefetch_read_value(double p, double issue_us, double start_us, double read_us,
        const std::vector<std::pair<double, double>> & windows, double no_demand_probability = 0.0) {
    const double remaining_cost = 1.0 - (1.0 - p) * no_demand_probability;
    double value = 0, weight = 0;
    for (const auto & w : windows) {
        weight += w.second;
        if (w.first >= start_us + read_us) { value += w.second * p; }
        else if (w.first > start_us) { value += w.second * (p - remaining_cost * ((start_us + read_us - w.first) / read_us)); }
        else if (w.first > issue_us) { value -= w.second * (1.0 - p) * (1.0 - no_demand_probability); }
    }
    return weight > 0 ? value / weight : p;
}
// How many of a plan's reads, taken in order, to keep: the run whose summed worth (prefetch_read_value) is largest,
// none if no run is worth anything. A read the window ends before is never issued and costs nothing, so a read past
// a stretch of windows that end can be worth something again in the longer ones.
inline size_t best_read_run(const std::vector<double> & worth) {
    double total = 0, best_total = 0;
    size_t best = 0;
    for (size_t i = 0; i < worth.size(); ++i) {
        total += worth[i];
        if (total > best_total) { best_total = total; best = i + 1; }
    }
    return best;
}
struct prefetch_rank { bool novel, skipped, request; };
inline prefetch_rank plan_prefetch_rank(int32_t expert, bool held, bool cached, int rank, int topk) {
    return {expert >= 0 && !held && !cached, expert >= 0 && held && rank < topk, expert >= 0 && !held && rank < topk};
}

// Grouped-prefill feedback is measured by the executor, then applied before
// the next layer builds its table. The two stages deliberately leave the
// backend-cost observation between fitting expert lines and fitting overhead.
struct prefill_feedback {
    ssd_prefill_fit gpu, host;
    double upload_us, ssd_upload_us, engine_overhead_us, transient_wait_us;
    double output_add_us, total_worker_us, read_wait_us;
    uint64_t read_bytes;
    double read_us;
    int ntokens;
};
struct prefill_fit_result {
    double gpu_lane_us, gpu_overhead_us;
    ssd_prefill_overhead_fit overhead;
};
// Which grouped-prefill passes teach the prompt lines (the sink's calibrate_prefill). A one-token pass ran the vector
// engine and is priced as decode. A pass of fewer than min_tokens doesn't teach them either: a chat turn's new words or a
// reply's verified rows give each expert a route or two, so the lane's fixed costs make up its samples, and a line
// fitted on them can price the lane at tens of us a route. A prompt's experts have hundreds of routes each, so such a
// line keeps a whole long prompt on the CPU, and with no lane work left in it nothing corrects the line (Qwen3.8 Flash
// Next on an M3 Ultra: a 24K-token read after six short chat turns at 170-197 tok/s, the lane's line at 66-72 us a
// route; 360-420 tok/s otherwise). min_tokens 0 or 1: every pass above the vector engine's, as before.
inline bool prefill_pass_teaches(int ntokens, int vector_tokens, int min_tokens) {
    return ntokens > vector_tokens && ntokens >= min_tokens;
}
inline prefill_fit_result observe_prefill_lines(prefill_learning & learning, cost_lines & cost,
        const cost_lines & prior, const prefill_feedback & f) {
    const double upload_us = f.upload_us + f.ssd_upload_us;
    const bool gpu_work = f.gpu.n + f.host.n > 0.0;
    const bool engine = f.engine_overhead_us > 0.0;
    const double gpu_lane_us = f.gpu.t + f.host.t + (engine ? f.transient_wait_us : upload_us);
    const double gpu_overhead_us = !gpu_work ? 0.0 : f.output_add_us + (engine ? f.engine_overhead_us :
        std::max(0.0, f.total_worker_us - f.read_wait_us - gpu_lane_us));
    // each line from the last layers that measured it
    if (learning.cpu_fit.n > 0.0) { learning.cpu.push(learning.cpu_fit, learning.window); }
    if (f.gpu.n > 0.0) { learning.gpu.push(f.gpu, learning.window); }
    if (f.host.n > 0.0) { learning.gpu_host.push(f.host, learning.window); }
    if (gpu_work) { learning.overhead.push({ double(f.ntokens), gpu_overhead_us }, learning.window); }
    if (f.read_bytes > 0 && f.read_us > 0.0) { learning.reads = { double(f.read_bytes), f.read_us }; }
    ssd_prefill_fit cpu, gpu, gpu_host;
    ssd_prefill_overhead_fit overhead;
    for (const auto & s : learning.cpu.items) { cpu.add(s); }
    for (const auto & s : learning.gpu.items) { gpu.add(s); }
    for (const auto & s : learning.gpu_host.items) { gpu_host.add(s); }
    for (const auto & s : learning.overhead.items) { overhead.add(int(s.tokens), s.us); }
    ssd_prefill_fit_line(cpu, prior.cpu_fixed_us, prior.cpu_route_us, cost.cpu_fixed_us, cost.cpu_route_us);
    ssd_prefill_fit_line(gpu, prior.gpu_fixed_us, prior.gpu_route_us, cost.gpu_fixed_us, cost.gpu_route_us);
    ssd_prefill_fit_line(gpu_host, prior.gpu_host_fixed_us > 0 || prior.gpu_host_route_us > 0 ? prior.gpu_host_fixed_us :
        prior.gpu_fixed_us, prior.gpu_host_fixed_us > 0 || prior.gpu_host_route_us > 0 ? prior.gpu_host_route_us :
        prior.gpu_route_us, cost.gpu_host_fixed_us, cost.gpu_host_route_us);
    return { gpu_lane_us, gpu_overhead_us, overhead };
}
inline void observe_prefill_overhead(prefill_learning & learning, cost_lines & cost,
        const ssd_prefill_overhead_fit & overhead, double row_prior) {
    overhead.fit(row_prior, cost.gpu_overhead_fixed_us, cost.gpu_token_us);
    ++learning.calibrations;
}

// Only metadata crosses the prefill policy boundary. Payload addresses, cache
// leases and their lifetime stay with the executor; this scratch is reused.
struct prefill_expert { int32_t id; bool resident, ram, leased; uint64_t bytes; };
struct prefill_choice { size_t index; int source; }; // 0: RAM, 1: SSD
struct prefill_selection {
    std::vector<prefill_choice> chosen;
    size_t ram_candidates = 0, ssd_candidates = 0, ssd_limit = 0;
    double time_before = 0, time_after = 0, cpu_before = 0, gpu_before = 0;
    double cpu_after = 0, gpu_after = 0, link_after = 0;
    bool in_ring = false;
    ssd_place_result placed;
};
struct prefill_input {
    const std::vector<prefill_expert> & experts;
    const std::vector<int> & routes;
    const std::vector<ssd_place_item> & items;
    const ssd_place_table & table;
    int ntokens;
    size_t ssd_staging_limit, ring_slots;
};
struct prefill_candidates {
    size_t ram_candidates = 0, ssd_candidates = 0, ssd_limit = 0;
};
// The experts a layer could move to the GPU: from a leased RAM entry, or from the drive.
inline prefill_candidates count_prefill(const prefill_input & in, uint64_t & candidate_count) {
    const auto & source = in.experts;
    prefill_candidates out;
    for (size_t i = 0; i < source.size(); ++i) {
        if (source[i].resident || in.routes[i] <= 0) { continue; }
        if (source[i].ram && source[i].leased) { ++out.ram_candidates; }
        else if (!source[i].ram) { ++out.ssd_candidates; }
    }
    candidate_count = out.ssd_candidates;
    out.ssd_limit = in.ssd_staging_limit;
    return out;
}
inline prefill_selection plan_prefill(const prefill_input & in, const prefill_candidates & counted, bool & in_place) {
    const auto & source = in.experts;
    const auto & table = in.table;
    prefill_selection out;
    out.ram_candidates = counted.ram_candidates; out.ssd_candidates = counted.ssd_candidates;
    out.ssd_limit = counted.ssd_limit;
    ssd_place_limits limits;
    limits.reads = out.ssd_limit;
    out.placed = ssd_place_layer(table, in.ntokens, in.ring_slots, in.items.data(), in.items.size(), limits);
    in_place = !table.one(in.ntokens) && out.placed.in_place;
    for (size_t i : out.placed.moved) { out.chosen.push_back({ i, source[i].ram ? 0 : 1 }); }
    out.time_before = out.placed.time_none; out.time_after = out.placed.time; out.in_ring = out.placed.ring;
    for (size_t i = 0; i < source.size(); ++i) {
        if (!source[i].resident) { out.cpu_before += table.cpu(in.ntokens, in.routes[i]); }
    }
    out.cpu_after = out.placed.cpu; out.gpu_after = out.placed.gpu_lane; out.link_after = out.placed.link;
    return out;
}

// What a decode use of an expert outside the GPU tier costs: from the RAM cache, its compute by the faster processor
// that can take it; from the drive, no less than its share of the layer's reads (io_us over its `ssd` drive experts).
struct expert_use_costs { double ram_us = 0, drive_us = 0; };
inline expert_use_costs miss_costs(size_t ssd, double cpu_expert_us, double io_us, bool in_place, double host_expert_us) {
    double compute = cpu_expert_us;
    if (in_place && host_expert_us > 0) { compute = std::min(compute, host_expert_us); }
    return { compute, ssd ? std::max(compute, io_us / double(ssd)) : 0.0 };
}

}} // namespace ssd::place
