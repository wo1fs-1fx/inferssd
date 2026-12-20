// Unit tests for cross-model ggml concurrency, barrier, and allocator invariants:
// 1. ggml-cpu n_threads == 1 executes accurately on the calling thread without waking
//    idle worker threads in a shared threadpool, handles aborts cleanly, and preserves
//    alternating 1-thread / multi-thread execution on the same threadpool.
// 2. ggml_gallocr wave-deferred free eliminates WAR aliasing between independent sibling
//    ops in the same wave (including across empty view ops), reuses freed memory at real
//    wave boundaries, and stays bounded by the 4 MiB per-tensor / 8 MiB total caps.
// 3. ggml_mem_ranges_check treats [p0, p1) as half-open so contiguous adjacent ranges
//    ([0, 100) and [100, 200)) and empty ranges do not trigger phantom overlap barriers.
// 4. A large GET_ROWS runs on every thread, and on macOS on at most 16: its rows may come from a mapped file, whose
//    page faults more threads only contend for.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-metal-common.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

bool require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
    return cond;
}

const ggml_tensor * base_tensor(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    a = base_tensor(a);
    b = base_tensor(b);
    if (!a || !b || !a->buffer || !b->buffer || a->buffer != b->buffer) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

#if defined(__linux__)
// Sum voluntary context switches across all non-calling threads in this process.
// Used to verify sleeping worker threads in a shared ggml_threadpool are not woken
// when ggml_graph_compute runs with cplan.n_threads == 1.
int64_t read_other_threads_voluntary_ctxt_switches() {
    const long self_tid = syscall(SYS_gettid);
    DIR * dir = opendir("/proc/self/task");
    if (!dir) {
        return -1;
    }
    int64_t total = 0;
    struct dirent * ent = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        if (ent->d_name[0] < '0' || ent->d_name[0] > '9') {
            continue;
        }
        const long tid = std::strtol(ent->d_name, nullptr, 10);
        if (tid == self_tid) {
            continue;
        }
        char path[512];
        std::snprintf(path, sizeof(path), "/proc/self/task/%s/status", ent->d_name);
        FILE * f = std::fopen(path, "r");
        if (!f) {
            continue;
        }
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "voluntary_ctxt_switches:", 24) == 0) {
                total += std::strtoll(line + 24, nullptr, 10);
                break;
            }
        }
        std::fclose(f);
    }
    closedir(dir);
    return total;
}
#endif

struct custom_check_state {
    std::atomic<int> calls{0};
    std::atomic<int> bad_ith_nth{0};
};

void custom_op_verify_1t(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void * userdata) {
    auto * st = static_cast<custom_check_state *>(userdata);
    st->calls.fetch_add(1, std::memory_order_relaxed);
    if (ith != 0 || nth != 1) {
        st->bad_ith_nth.fetch_add(1, std::memory_order_relaxed);
    }
    const int64_t n = ggml_nelements(a);
    const float * src_p = static_cast<const float *>(a->data);
    float * dst_p = static_cast<float *>(dst->data);
    for (int64_t i = 0; i < n; ++i) {
        dst_p[i] = src_p[i] + 1.0f;
    }
}

bool test_cpu_gdn_planes() {
    auto * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, false });
    if (!require(ctx != nullptr, "ggml_init for GDN planes")) { return false; }
    bool ok = true;
    constexpr int cases[][2] = {{64, 1}, {128, 2}, {128, 3}, {128, 4}, {128, 5}, {64, 8}};
    for (const auto & [width, n] : cases) {
        const int heads = 4, state_size = width * width * heads;
        auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, heads/2, n);
        auto * k = ggml_dup_tensor(ctx, q);
        auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, heads, n);
        auto * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, heads, n);
        auto * beta = ggml_dup_tensor(ctx, g);
        auto * state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, state_size);
        int seed = 0;
        for (auto * t : { q, k, v, g, beta, state }) {
            auto * data = static_cast<float *>(t->data);
            for (int i = 0; i < ggml_nelements(t); ++i) { data[i] = float(++seed % 97 - 48) / 512; }
        }
        auto * planes = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_size, n);
        auto * out = ggml_gated_delta_net_planes(ctx, q, k, v, g, beta, state, planes);
        auto * graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, out);
        auto plan = ggml_graph_plan(graph, 1, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        plan.use_ref = true;
        ok = require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "GDN reference") && ok;
        std::vector<float> ref(ggml_nelements(out) + ggml_nelements(planes));
        std::memcpy(ref.data(), out->data, ggml_nbytes(out));
        std::memcpy(ref.data() + ggml_nelements(out), planes->data, ggml_nbytes(planes));
        for (int threads : { 1, 7, 8 }) {
            std::memset(out->data, 0xff, ggml_nbytes(out));
            std::memset(planes->data, 0xff, ggml_nbytes(planes));
            ok = require(ggml_graph_compute_with_ctx(ctx, graph, threads) == GGML_STATUS_SUCCESS &&
                std::memcmp(ref.data(), out->data, ggml_nbytes(out)) == 0 &&
                std::memcmp(ref.data() + ggml_nelements(out), planes->data, ggml_nbytes(planes)) == 0,
                "GDN attention and rollback planes differ from reference") && ok;
        }
    }
    ggml_free(ctx);
    return ok;
}

bool abort_always(void * userdata) {
    auto * count = static_cast<int *>(userdata);
    (*count)++;
    return true;
}

bool test_cpu_single_thread_bypass() {
    bool ok = true;

    const int64_t K = 64;
    const int64_t N = 128;
    const size_t mem_size = 16ULL * 1024 * 1024;
    ggml_init_params params{ mem_size, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    if (!require(ctx != nullptr, "ggml_init for cpu single-thread test")) {
        return false;
    }

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    float * wp = static_cast<float *>(w->data);
    float * xp = static_cast<float *>(x->data);
    for (int64_t i = 0; i < K * N; ++i) {
        wp[i] = std::sin((float) (i + 1) * 0.017f);
    }
    for (int64_t i = 0; i < K; ++i) {
        xp[i] = std::cos((float) (i + 1) * 0.031f);
    }

    ggml_tensor * mm   = ggml_mul_mat(ctx, w, x);
    ggml_tensor * norm = ggml_rms_norm(ctx, mm, 1e-5f);
    ggml_tensor * out  = ggml_add(ctx, norm, mm);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    // 1. Reference run on 4 threads.
    ggml_threadpool_params tpp = ggml_threadpool_params_default(4);
    tpp.poll   = 0;
    tpp.paused = false;
    ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    if (!require(tp != nullptr, "ggml_threadpool_new(4)")) {
        ggml_free(ctx);
        return false;
    }

    ggml_cplan plan_4t = ggml_graph_plan(gf, 4, tp);
    std::vector<uint8_t> work_4t(plan_4t.work_size);
    plan_4t.work_data = work_4t.data();
    ok = require(ggml_graph_compute(gf, &plan_4t) == GGML_STATUS_SUCCESS, "4-thread compute succeeded") && ok;

    std::vector<float> ref(N);
    std::memcpy(ref.data(), out->data, sizeof(float) * N);

    // Pause threadpool and let worker threads settle in cond_wait before testing n_threads == 1.
    ggml_threadpool_pause(tp);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    ggml_cplan plan_1t = ggml_graph_plan(gf, 1, tp);
    std::vector<uint8_t> work_1t(plan_1t.work_size);
    plan_1t.work_data = work_1t.data();
    ok = require(plan_1t.n_threads == 1, "cplan has n_threads == 1") && ok;

#if defined(__linux__)
    const int64_t ctxt_before = read_other_threads_voluntary_ctxt_switches();
#endif
    for (int iter = 0; iter < 200; ++iter) {
        std::memset(out->data, 0, sizeof(float) * N);
        const ggml_status st = ggml_graph_compute(gf, &plan_1t);
        if (st != GGML_STATUS_SUCCESS) {
            ok = require(false, "1-thread compute with shared threadpool failed") && ok;
            break;
        }
    }
#if defined(__linux__)
    const int64_t ctxt_after = read_other_threads_voluntary_ctxt_switches();
    if (ctxt_before >= 0 && ctxt_after >= 0) {
        const int64_t delta = ctxt_after - ctxt_before;
        // Without the bypass, 200 calls x 3 worker threads >= 600 voluntary wakeups.
        if (delta > 16) {
            std::fprintf(stderr, "FAIL: idle worker threads woke up during n_threads==1 compute (delta=%lld)\n",
                (long long) delta);
            ok = false;
        }
    }
#endif

    // Verify numerical parity between 1-thread bypass and 4-thread reference.
    float max_diff = 0.0f;
    const float * got = static_cast<const float *>(out->data);
    for (int64_t i = 0; i < N; ++i) {
        max_diff = std::fmax(max_diff, std::fabs(got[i] - ref[i]));
    }
    ok = require(max_diff < 1e-4f, "1-thread bypass matches 4-thread reference") && ok;

    // 2. Alternate 4-thread and 1-thread runs on the same threadpool (must not deadlock or drift).
    for (int iter = 0; iter < 16; ++iter) {
        std::memset(out->data, 0, sizeof(float) * N);
        ggml_cplan & active_plan = (iter % 2 == 0) ? plan_4t : plan_1t;
        ok = require(ggml_graph_compute(gf, &active_plan) == GGML_STATUS_SUCCESS,
            "alternating 4-thread / 1-thread compute succeeded") && ok;
        float d = 0.0f;
        for (int64_t i = 0; i < N; ++i) {
            d = std::fmax(d, std::fabs(got[i] - ref[i]));
        }
        ok = require(d < 1e-4f, "alternating compute matches reference") && ok;
    }

    // 3. Single-thread run with threadpool == NULL (no disposable threadpool allocation).
    {
        ggml_cplan plan_null = ggml_graph_plan(gf, 1, nullptr);
        std::vector<uint8_t> work_null(plan_null.work_size);
        plan_null.work_data = work_null.data();
        std::memset(out->data, 0, sizeof(float) * N);
        ok = require(ggml_graph_compute(gf, &plan_null) == GGML_STATUS_SUCCESS,
            "1-thread compute with threadpool==NULL succeeded") && ok;
        float d = 0.0f;
        for (int64_t i = 0; i < N; ++i) {
            d = std::fmax(d, std::fabs(got[i] - ref[i]));
        }
        ok = require(d < 1e-4f, "1-thread threadpool==NULL matches reference") && ok;
    }

    // 4. Custom op verifies ith == 0, nth == 1 on single-thread bypass, and abort_callback works.
    {
        custom_check_state st;
        ggml_tensor * c1 = ggml_map_custom1(ctx, x, custom_op_verify_1t, 1, &st);
        ggml_tensor * c2 = ggml_scale(ctx, c1, 2.0f);
        ggml_cgraph * gf_c = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf_c, c2);

        ggml_cplan plan_c = ggml_graph_plan(gf_c, 1, tp);
        std::vector<uint8_t> work_c(plan_c.work_size);
        plan_c.work_data = work_c.data();
        ok = require(ggml_graph_compute(gf_c, &plan_c) == GGML_STATUS_SUCCESS, "custom 1-thread compute succeeded") && ok;
        ok = require(st.calls.load() == 1 && st.bad_ith_nth.load() == 0, "custom op saw ith==0, nth==1") && ok;

        int abort_calls = 0;
        plan_c.abort_callback = abort_always;
        plan_c.abort_callback_data = &abort_calls;
        ok = require(ggml_graph_compute(gf_c, &plan_c) == GGML_STATUS_ABORTED, "1-thread abort_callback returns ABORTED") && ok;
        ok = require(abort_calls == 1, "abort_callback invoked once before stopping") && ok;
    }

    ggml_threadpool_free(tp);
    ggml_free(ctx);
    return ok;
}

bool fake_device_buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

const char * fake_device_buft_name(ggml_backend_buffer_type_t) {
    return "fake_device";
}

bool test_gallocr_wave_deferred_free() {
    bool ok = true;
    // Wave-deferred free applies to device (non-host) compute buffers (Metal/CUDA/Vulkan)
    // where sibling ops in a wave can run concurrently on the GPU.
    ggml_backend_buffer_type dev_buft = *ggml_backend_cpu_buffer_type();
    dev_buft.iface.is_host  = fake_device_buft_is_host;
    dev_buft.iface.get_name = fake_device_buft_name;
    ggml_backend_buffer_type_t buft = &dev_buft;

    // Case 1: Independent sibling ops in wave 2 (reading wave-1 outputs p0, p1) must not
    // alias each other's wave-1 parents (preventing WAR hazards), including when accessed
    // through empty view/reshape nodes, while wave 3 reuses wave-1 memory after flushing.
    {
        const int64_t D = 512;
        ggml_init_params w_params{ ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * w_ctx = ggml_init(w_params);
        ggml_tensor * x  = ggml_new_tensor_1d(w_ctx, GGML_TYPE_F32, D);
        ggml_tensor * w0 = ggml_new_tensor_2d(w_ctx, GGML_TYPE_F32, D, D);
        ggml_tensor * w1 = ggml_new_tensor_2d(w_ctx, GGML_TYPE_F32, D, D);
        ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors_from_buft(w_ctx, buft);
        if (!require(w_buf != nullptr, "alloc external weights buffer")) {
            ggml_free(w_ctx);
            return false;
        }

        ggml_init_params params{ ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);

        // Wave 1: independent projections p0, p1 (each 2 KiB, <= 4 MiB).
        ggml_tensor * p0 = ggml_mul_mat(ctx, w0, x);
        ggml_tensor * p1 = ggml_mul_mat(ctx, w1, x);
        ggml_build_forward_expand(gf, p0);
        ggml_build_forward_expand(gf, p1);

        // Insert empty reshape views before wave 2: empty ops must not trigger premature flush,
        // and real consumers of the views must still detect the wave-1 -> wave-2 RAW boundary.
        ggml_tensor * p0_v = ggml_reshape_2d(ctx, p0, D, 1);
        ggml_tensor * p1_v = ggml_reshape_2d(ctx, p1, D, 1);

        // Wave 2: independent non-inplace sibling ops consuming p0_v and p1_v.
        // Note: GGML_OP_NORM is not in-place (unlike GGML_OP_RMS_NORM), so gallocr allocates fresh outputs.
        ggml_tensor * y0 = ggml_norm(ctx, p0_v, 1e-5f);
        ggml_tensor * y1 = ggml_norm(ctx, p1_v, 1e-5f);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);

        // Wave 3: depends on Wave 2 -> flushes p0 & p1 before allocating z0, z1.
        ggml_tensor * z0 = ggml_norm(ctx, y0, 1e-5f);
        ggml_tensor * z1 = ggml_norm(ctx, y1, 1e-5f);
        ggml_tensor * out = ggml_add(ctx, z0, z1);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t galloc = ggml_gallocr_new(buft);
        size_t probed = 0;
        ggml_gallocr_reserve_n_size(galloc, gf, nullptr, nullptr, &probed);
        ok = require(ggml_gallocr_reserve(galloc, gf), "wave-deferred reserve succeeded") && ok;
        ok = require(ggml_gallocr_get_buffer_size(galloc, 0) == probed, "wave-deferred probed size matches held size") && ok;
        ok = require(ggml_gallocr_alloc_graph(galloc, gf), "wave-deferred alloc succeeded") && ok;

        // Core invariant: y1 must NOT alias p0 (and y0 must NOT alias p1) -> zero WAR hazard in Wave 2.
        ok = require(!tensors_overlap(y1, p0), "wave-2 sibling y1 does not alias wave-1 parent p0") && ok;
        ok = require(!tensors_overlap(y0, p1), "wave-2 sibling y0 does not alias wave-1 parent p1") && ok;
        ok = require(!tensors_overlap(y0, y1), "wave-2 siblings y0 and y1 do not overlap") && ok;
        // Wave 3 sibling z1 must not alias Wave 2 parent y0 either.
        ok = require(!tensors_overlap(z1, y0), "wave-3 sibling z1 does not alias wave-2 parent y0") && ok;
        // Wave 3 z0 and z1 reuse flushed Wave 1 memory (p0 and p1), proving wave flush reclaims space.
        ok = require(tensors_overlap(z0, p0) || tensors_overlap(z0, p1),
            "wave-3 z0 reuses flushed wave-1 parent buffer") && ok;
        ok = require(tensors_overlap(z1, p0) || tensors_overlap(z1, p1),
            "wave-3 z1 reuses flushed wave-1 parent buffer") && ok;

        ggml_gallocr_free(galloc);
        ggml_free(ctx);
        ggml_backend_buffer_free(w_buf);
        ggml_free(w_ctx);
    }

    // Case 2: Huge tensors (> 4 MiB per tensor) must NOT be deferred so prefill VRAM stays tight.
    {
        const int64_t elems_6m = (6ULL << 20) / sizeof(float); // 6 MiB per F32 tensor (> 4 MiB cap)
        ggml_init_params params{ ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32, false);

        ggml_tensor * in[4];
        ggml_tensor * y[4];
        for (int k = 0; k < 4; ++k) {
            in[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, elems_6m);
            ggml_set_input(in[k]);
        }
        for (int k = 0; k < 4; ++k) {
            // Non-inplace op: each in[k] dies immediately after y[k].
            y[k] = ggml_norm(ctx, in[k], 1e-5f);
            ggml_build_forward_expand(gf, y[k]);
        }
        ggml_tensor * sum01 = ggml_add(ctx, y[0], y[1]);
        ggml_tensor * sum23 = ggml_add(ctx, y[2], y[3]);
        ggml_tensor * out   = ggml_add(ctx, sum01, sum23);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t galloc = ggml_gallocr_new(buft);
        size_t probed = 0;
        ggml_gallocr_reserve_n_size(galloc, gf, nullptr, nullptr, &probed);

        // 4 inputs live initially (24 MiB) + 1 output slot (6 MiB) = 30 MiB peak when each >4 MiB
        // input is freed immediately; deferring all 4 would have needed 48 MiB.
        const size_t max_expected = (32ULL << 20);
        if (probed > max_expected) {
            std::fprintf(stderr, "FAIL: huge (>4 MiB) tensors bloated peak buffer size to %zu bytes (expected <= %zu)\n",
                probed, max_expected);
            ok = false;
        }

        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    // Case 3: Total wave-deferred cap (<= 8 MiB) bounds multiple 3 MiB (<= 4 MiB) tensors.
    {
        const int64_t elems_3m = (3ULL << 20) / sizeof(float); // 3 MiB each (<= 4 MiB individual cap)
        ggml_init_params params{ ggml_tensor_overhead() * 48 + ggml_graph_overhead_custom(48, false), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 48, false);

        // 6 independent inputs (18 MiB live up front). Without a total cap, deferring all 6 would
        // add 18 MiB (36 MiB peak). With the 8 MiB cap, at most 2 inputs (6 MiB) stay deferred at
        // once, so peak stays <= 18 + 6 + 3 = 27 MiB (+ alignment).
        ggml_tensor * in[6];
        ggml_tensor * y[6];
        for (int k = 0; k < 6; ++k) {
            in[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, elems_3m);
            ggml_set_input(in[k]);
        }
        for (int k = 0; k < 6; ++k) {
            y[k] = ggml_norm(ctx, in[k], 1e-5f);
            ggml_build_forward_expand(gf, y[k]);
        }
        ggml_tensor * acc = y[0];
        for (int k = 1; k < 6; ++k) {
            acc = ggml_add(ctx, acc, y[k]);
        }
        ggml_set_output(acc);
        ggml_build_forward_expand(gf, acc);

        ggml_gallocr_t galloc = ggml_gallocr_new(buft);
        size_t probed = 0;
        ggml_gallocr_reserve_n_size(galloc, gf, nullptr, nullptr, &probed);

        // 6 inputs (18 MiB) + at most 2 deferred (6 MiB) + 1 live output slot (3 MiB) = 27 MiB (+ minor alignment).
        const size_t max_expected = (28ULL << 20);
        if (probed > max_expected) {
            std::fprintf(stderr, "FAIL: total wave-deferred bytes exceeded 8 MiB cap (probed=%zu, max_expected=%zu)\n",
                probed, max_expected);
            ok = false;
        }

        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    return ok;
}

bool test_metal_mem_ranges_half_open() {
    bool ok = true;

    ggml_mem_ranges_t mrs = ggml_mem_ranges_init(0);
    if (!require(mrs != nullptr, "ggml_mem_ranges_init")) {
        return false;
    }

    // Build mock buffer + tensors backed by explicit contiguous half-open ranges [0, 100) and [100, 200).
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(cpu_buft, 1024);
    if (!require(buf != nullptr, "alloc backing buffer for mem_ranges test")) {
        ggml_mem_ranges_free(mrs);
        return false;
    }
    uint8_t * base_ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf));

    ggml_init_params params{ ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * ctx = ggml_init(params);

    // 25 floats = 100 bytes each.
    ggml_tensor * t_a    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 25); // [0, 100)
    ggml_tensor * t_b    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 25); // [100, 200)
    ggml_tensor * t_ov   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 25); // [99, 199)
    ggml_tensor * t_zero = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 0);  // [100, 100)

    t_a->buffer    = buf; t_a->data    = base_ptr + 0;
    t_b->buffer    = buf; t_b->data    = base_ptr + 100;
    t_ov->buffer   = buf; t_ov->data   = base_ptr + 99;
    t_zero->buffer = buf; t_zero->data = base_ptr + 100;

    // 1. Add DST [0, 100), check adjacent DST [100, 200) -> must NOT overlap.
    ok = require(ggml_mem_ranges_add(mrs, t_a), "add DST [0, 100)") && ok;
    ok = require(ggml_mem_ranges_check(mrs, t_b), "adjacent DST [100, 200) does not overlap DST [0, 100)") && ok;
    ok = require(ggml_mem_ranges_check_src_range(mrs, (uint64_t) buf, (uint64_t) (base_ptr + 100), (uint64_t) (base_ptr + 200)),
        "adjacent SRC [100, 200) does not overlap DST [0, 100)") && ok;
    ok = require(!ggml_mem_ranges_check(mrs, t_ov), "overlapping DST [99, 199) conflicts with DST [0, 100)") && ok;
    ok = require(!ggml_mem_ranges_check_src_range(mrs, (uint64_t) buf, (uint64_t) (base_ptr + 99), (uint64_t) (base_ptr + 200)),
        "overlapping SRC [99, 200) conflicts with DST [0, 100)") && ok;
    ok = require(ggml_mem_ranges_check(mrs, t_zero), "zero-size DST [100, 100) does not overlap DST [0, 100)") && ok;

    // 2. Reverse order: add DST [100, 200), check adjacent DST [0, 100) and SRC [0, 100) -> must NOT overlap.
    ggml_mem_ranges_reset(mrs);
    ok = require(ggml_mem_ranges_add(mrs, t_b), "add DST [100, 200)") && ok;
    ok = require(ggml_mem_ranges_check(mrs, t_a), "adjacent DST [0, 100) does not overlap DST [100, 200)") && ok;
    ok = require(ggml_mem_ranges_check_src_range(mrs, (uint64_t) buf, (uint64_t) (base_ptr + 0), (uint64_t) (base_ptr + 100)),
        "adjacent SRC [0, 100) does not overlap DST [100, 200)") && ok;
    ok = require(!ggml_mem_ranges_check_src_range(mrs, (uint64_t) buf, (uint64_t) (base_ptr + 0), (uint64_t) (base_ptr + 101)),
        "overlapping SRC [0, 101) conflicts with DST [100, 200)") && ok;

    // 3. Adjacent SRC [100, 200) vs DST [0, 100) -> must NOT trigger WAR conflict.
    ggml_mem_ranges_reset(mrs);
    ok = require(ggml_mem_ranges_add_src_range(mrs, (uint64_t) buf, (uint64_t) (base_ptr + 100), (uint64_t) (base_ptr + 200)),
        "add SRC [100, 200)") && ok;
    ok = require(ggml_mem_ranges_check(mrs, t_a), "adjacent DST [0, 100) does not trigger WAR against SRC [100, 200)") && ok;
    ok = require(!ggml_mem_ranges_check(mrs, t_b), "identical DST [100, 200) triggers WAR against SRC [100, 200)") && ok;
    ok = require(ggml_mem_ranges_check_src_range(mrs, (uint64_t) buf, (uint64_t) (base_ptr + 100), (uint64_t) (base_ptr + 200)),
        "overlapping SRC [100, 200) allowed against SRC [100, 200)") && ok;

    // 4. Stored zero-size DST [50, 50) must not block [0, 100).
    ggml_mem_ranges_reset(mrs);
    t_zero->data = base_ptr + 50;
    ok = require(ggml_mem_ranges_add(mrs, t_zero), "add zero-size DST [50, 50)") && ok;
    ok = require(ggml_mem_ranges_check(mrs, t_a), "DST [0, 100) does not conflict with zero-size DST [50, 50)") && ok;

    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_mem_ranges_free(mrs);
    return ok;
}

struct abort_at_state {
    int calls = 0;
    int abort_on = 1;
};

bool abort_on_nth_call(void * userdata) {
    auto * st = static_cast<abort_at_state *>(userdata);
    return (++st->calls) >= st->abort_on;
}

bool test_cpu_multithread_cancel_and_reuse() {
    bool ok = true;

    // Build a graph with parallel -> serial (coalesced) -> serial -> parallel transitions:
    //   1) MUL_MAT (parallel)
    //   2) tiny RMS_NORM (serial coalesced, 256 elems <= ST threshold)
    //   3) tiny SCALE    (serial coalesced, 256 elems)
    //   4) wide MUL_MAT  (parallel)
    //   5) tiny ADD      (serial coalesced)
    //   6) wide MUL_MAT  (parallel)
    const int64_t K = 256;
    const int64_t N = 256;
    const size_t mem_size = 32ULL * 1024 * 1024;
    ggml_init_params params{ mem_size, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    if (!require(ctx != nullptr, "ggml_init for multithread cancel+reuse test")) {
        return false;
    }

    ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * w3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * x  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    auto fill = [](ggml_tensor * t, float scale) {
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            p[i] = std::sin((float) (i + 1) * scale) * 0.1f;
        }
    };
    fill(w1, 0.013f);
    fill(w2, 0.019f);
    fill(w3, 0.023f);
    fill(x,  0.031f);

    ggml_tensor * p1  = ggml_mul_mat(ctx, w1, x);        // parallel
    ggml_tensor * s1  = ggml_rms_norm(ctx, p1, 1e-5f);   // serial coalesced
    ggml_tensor * s2  = ggml_scale(ctx, s1, 1.25f);      // serial coalesced
    ggml_tensor * p2  = ggml_mul_mat(ctx, w2, s2);       // parallel
    ggml_tensor * s3  = ggml_add(ctx, p2, s2);           // serial coalesced
    ggml_tensor * out = ggml_mul_mat(ctx, w3, s3);       // parallel

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_threadpool_params tpp = ggml_threadpool_params_default(4);
    tpp.poll   = 50;
    tpp.paused = false;
    ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    if (!require(tp != nullptr, "ggml_threadpool_new(4) for cancel+reuse test")) {
        ggml_free(ctx);
        return false;
    }

    ggml_cplan plan = ggml_graph_plan(gf, 4, tp);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();

    ok = require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS,
        "cancel+reuse reference compute succeeded") && ok;
    std::vector<float> ref(N);
    std::memcpy(ref.data(), out->data, sizeof(float) * N);

    // Repeatedly abort at every node boundary (parallel, first serial, second serial, later parallel)
    // and immediately reuse the exact same threadpool for a full compute.
    for (int iter = 0; iter < 60; ++iter) {
        for (int abort_on = 1; abort_on <= 6; ++abort_on) {
            abort_at_state st{ 0, abort_on };
            ggml_cplan abort_plan = ggml_graph_plan(gf, 4, tp);
            abort_plan.work_data           = work.data();
            abort_plan.abort_callback      = abort_on_nth_call;
            abort_plan.abort_callback_data = &st;

            const ggml_status rc = ggml_graph_compute(gf, &abort_plan);
            ok = require(rc == GGML_STATUS_ABORTED, "multithread cancel returned GGML_STATUS_ABORTED") && ok;
            if (!ok) {
                break;
            }
        }
        if (!ok) {
            break;
        }
        std::memset(out->data, 0, sizeof(float) * N);
        ggml_cplan reuse_plan = ggml_graph_plan(gf, 4, tp);
        reuse_plan.work_data = work.data();
        const ggml_status rc_reuse = ggml_graph_compute(gf, &reuse_plan);
        ok = require(rc_reuse == GGML_STATUS_SUCCESS, "threadpool reuse after cancel succeeded") && ok;
        const float * got = static_cast<const float *>(out->data);
        float max_diff = 0.0f;
        for (int64_t i = 0; i < N; ++i) {
            max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
        }
        ok = require(max_diff == 0.0f, "threadpool reuse after cancel matches reference bitwise") && ok;
        if (!ok) {
            break;
        }
    }

    ggml_threadpool_free(tp);
    ggml_free(ctx);
    return ok;
}

bool test_get_rows_threads() {
    ggml_init_params params{ 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!require(ctx != nullptr, "ggml_init for GET_ROWS threads test")) {
        return false;
    }
    ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 65536);
    ggml_tensor * rows  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16384);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ggml_get_rows(ctx, table, rows));
#if defined(__APPLE__)
    const int most = 16;
#else
    const int most = 32;
#endif
    bool ok = require(ggml_graph_plan(gf, 32, nullptr).n_threads == most, "GET_ROWS takes 32 threads, or 16 on macOS");
    ok = require(ggml_graph_plan(gf, 8, nullptr).n_threads == 8, "GET_ROWS takes all of 8 threads") && ok;
    ggml_free(ctx);

    // beside a node that takes all 32 threads every row still arrives
    params = { size_t(64) << 20, nullptr, false };
    ctx = ggml_init(params);
    if (!require(ctx != nullptr, "ggml_init for GET_ROWS beside another node")) {
        return false;
    }
    table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4096);
    rows  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16384);
    for (int64_t i = 0; i < ggml_nelements(table); ++i) { static_cast<float *>(table->data)[i] = float(i); }
    for (int32_t i = 0; i < 16384; ++i) { static_cast<int32_t *>(rows->data)[i] = (i * 1021) % 4096; }
    gf = ggml_new_graph(ctx);
    ggml_tensor * out = ggml_get_rows(ctx, table, rows);
    ggml_build_forward_expand(gf, ggml_mul_mat(ctx, ggml_view_2d(ctx, table, 256, 64, table->nb[1], 0), out));
    ok = require(ggml_graph_plan(gf, 32, nullptr).n_threads == 32, "the other node takes 32 threads") && ok;
    ok = require(ggml_graph_compute_with_ctx(ctx, gf, 32) == GGML_STATUS_SUCCESS, "GET_ROWS beside another node runs") && ok;
    for (int64_t i = 0; ok && i < 16384; ++i) {
        ok = require(std::memcmp(static_cast<const char *>(out->data) + i * out->nb[1],
            static_cast<const char *>(table->data) + (i * 1021) % 4096 * table->nb[1], table->nb[1]) == 0,
            "GET_ROWS beside another node gathers every row");
    }
    ggml_free(ctx);
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok = test_cpu_single_thread_bypass() && ok;
    std::printf("  cpu_single_thread_bypass: %s\n", ok ? "OK" : "FAIL");

    const bool ok_cancel = test_cpu_multithread_cancel_and_reuse();
    std::printf("  cpu_multithread_cancel_and_reuse: %s\n", ok_cancel ? "OK" : "FAIL");
    ok = ok && ok_cancel;

    ok = test_cpu_gdn_planes() && ok;

    const bool ok_alloc = test_gallocr_wave_deferred_free();
    std::printf("  gallocr_wave_deferred_free: %s\n", ok_alloc ? "OK" : "FAIL");
    ok = ok && ok_alloc;

    const bool ok_ranges = test_metal_mem_ranges_half_open();
    std::printf("  metal_mem_ranges_half_open: %s\n", ok_ranges ? "OK" : "FAIL");
    ok = ok && ok_ranges;

    const bool ok_rows = test_get_rows_threads();
    std::printf("  get_rows_threads: %s\n", ok_rows ? "OK" : "FAIL");
    ok = ok && ok_rows;

    std::printf("ggml_concurrency: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
