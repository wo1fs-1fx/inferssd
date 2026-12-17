// Included after sink_cache. Private, default-off GPU tier adapter.
static_assert(int(SSD_VRAM_ACTIVATION_SITU) == int(SSD_CPU_SINK_ACTIVATION_SITU) &&
    int(SSD_VRAM_ACTIVATION_SWIGLU_CLAMP) == int(SSD_CPU_SINK_ACTIVATION_SWIGLU_CLAMP) &&
    int(SSD_VRAM_ACTIVATION_SWIGLU) == int(SSD_CPU_SINK_ACTIVATION_SWIGLU),
    "VRAM tier and CPU sink activation kinds must match");
struct sink_vram {
    const ssd_vram_tier_api * api = nullptr;
    const ssd_vram_residency_api * residency = nullptr;
    const ssd_vram_format_api * format = nullptr; // optional explicit-format extension
    const ssd_vram_prefill_api * prefill_api = nullptr;
    const ssd_vram_elastic_api * elastic = nullptr;
    bool format_path = false;
    void * context = nullptr;
    std::vector<ssd_vram_request> requests;
    std::vector<int> slots;
    // a run of several rows' routes, as launch_rows hands them over
    std::vector<int32_t> route_request, route_row;
    std::vector<float> route_weight;
    // the routes of each request of the next prefill prepare's union, set by the stream (prepare_prefill sends them)
    std::vector<int32_t> prefill_seed_routes;
    int hits = 0;
    // The format's grouped-prefill lane (the tier's, prefill API v9): whether its passes run on the batched engine, and
    // this layer's use of it, and whether this pass's streamed transients are read in place.
    ssd_vram_prefill_lane prefill_lane = {};
    bool prefill_batched = false, prefill_in_place = false;
    bool decode = false, prefill_open = false, async_upload = false, prefill_enabled = false;
    // A tier with no residency table holds nothing across layers: it serves grouped prefill alone, decode never calls it.
    bool prefill_only = false;
    bool prefill_job_active = false;
    // The start values of the cost table's lines the sink fits (ggml-ssd/place/layer-plan.h, ssd_place_table) and the fitted
    // lines. Typed place.costs overlays named priors; each calibrated line reports the same names.
    using prefill_costs = ssd::place::cost_lines;
    prefill_costs cost, prior;
    ssd::place::prefill_learning learning;
    // This layer's plan, set by select_prefill_transient for the makespan rule: its predicted lanes.
    struct prefill_plan_state {
        bool valid;
        int ntokens;
        double cpu_us, gpu_us, link_us, drive_us, fill_us, gpu_overhead_us, layer_us;
    } prefill_plan = {};
    // Whether a RAM cache slot is page-locked (the sink's decode registrar; unset: none is), and whether the read
    // ring is (B3: registered when a GPU lane copies from it).
    std::function<bool(int)> ram_slot_locked;
    bool ring_locked = false;
    std::vector<ssd_vram_prefill_transient> prefill_transient;
    std::vector<ssd::place::prefill_expert> prefill_policy_experts;
    ssd_vram_prefill_stats prefill_stats = {};
    uint64_t epoch = 0;
    std::vector<int> ram_leases;
    // Opt-in deferred uploads: the RAM source of an upload that outlives its layer stays leased until collected.
    const ssd_vram_deferred_api * deferred_api = nullptr;
    bool deferred_upload = false, have_token = false;
    uint64_t token = 0, deferred_queued = 0, deferred_collected = 0, deferred_stale = 0, deferred_aborted = 0;
    struct deferred_source { ssd_vram_request key; sink_request source; int lease; uint64_t cache_generation; };
    std::vector<deferred_source> deferred;
    std::vector<uint8_t> upload_queued; // per request of the current layer
    // Optional: the GPU computes experts straight from host memory (ssd_vram_host_api).
    const ssd_vram_host_api * host_api = nullptr;
    uint64_t host_experts = 0;
    const ssd_vram_policy_api * policy_api = nullptr; // optional: miss cost, host demand and floor, host reclaim
    // The CPUs the tier's threads were given (policy set_thread_cpus): the process's other than those of the run's
    // coordinator, read at the first layer on the tier after each begin, once ggml has placed the graph's threads. The
    // process's are read when the sink starts, before ggml places any thread (Linux reads the calling thread's mask).
    ssd::platform::cpu_list thread_cpus, coordinator_cpus, process_cpus;
    bool placement_due = true;
    // The routed layers the tier serves: the sink's layout, declared to the tier once it is made.
    int routed_layers = 0, layer_experts = 0;
    void initialize(bool ready_first, const sink_configuration & configuration, const ssd_expert_layout & layout) {
        routed_layers = layout.n_layers; layer_experts = layout.experts;
        if (!ssd::platform::process_cpus(process_cpus)) { process_cpus.clear(); }
        uint64_t bytes = configuration.policy.vram_budget;
        if (!configuration.production) {
            async_upload = configuration.policy.vram_async;
            deferred_upload = configuration.policy.vram_deferred;
            prefill_enabled = configuration.policy.vram_prefill;
        }
        if (configuration.production) {
            const auto * budget = configuration.settings.vram_budget();
            if (!budget) { throw std::runtime_error("missing typed vram.budget"); }
            bytes = budget->tier_bytes(configuration.has_gpu);
            async_upload = deferred_upload = prefill_enabled = bytes != 0;
        }
        {
            const auto * costs = configuration.production ? configuration.settings.costs() : &configuration.policy.place_costs;
            if (!costs) { throw std::runtime_error("missing typed place.costs"); }
            static const struct { const char * key; double prefill_costs::* field; } terms[] = {
                { "cpu_fixed_us", &prefill_costs::cpu_fixed_us }, { "cpu_route_us", &prefill_costs::cpu_route_us },
                { "gpu_fixed_us", &prefill_costs::gpu_fixed_us }, { "gpu_route_us", &prefill_costs::gpu_route_us },
                { "gpu_host_fixed_us", &prefill_costs::gpu_host_fixed_us },
                { "gpu_host_route_us", &prefill_costs::gpu_host_route_us },
                { "link_gbps", &prefill_costs::link_gbps }, { "pageable_gbps", &prefill_costs::pageable_gbps },
                { "drive_gbps", &prefill_costs::drive_gbps }, { "drive_fixed_us", &prefill_costs::drive_fixed_us },
                { "gpu_token_us", &prefill_costs::gpu_token_us },
            };
            for (const auto & term : terms) {
                const auto found = costs->find(term.key);
                if (found != costs->end()) { cost.*(term.field) = found->second; }
            }
        }
        prior = cost;
        std::fprintf(stderr,
            "[ssd_cpu_prefill_cost] rule=makespan cpu_fixed_us=%.3f cpu_route_us=%.3f gpu_fixed_us=%.3f "
            "gpu_route_us=%.3f gpu_host_fixed_us=%.3f gpu_host_route_us=%.3f link_gbps=%.3f pageable_gbps=%.3f "
            "drive_gbps=%.3f drive_fixed_us=%.3f gpu_token_us=%.3f\n",
            cost.cpu_fixed_us, cost.cpu_route_us, cost.gpu_fixed_us, cost.gpu_route_us, cost.gpu_host_fixed_us,
            cost.gpu_host_route_us, cost.link_gbps, cost.pageable_gbps, cost.drive_gbps, cost.drive_fixed_us,
            cost.gpu_token_us);
        if (!bytes) { return; }
        if (!ready_first) { throw std::runtime_error("GPU tier requires READY_FIRST=1 for ordered reduction"); }
        if (!configuration.has_gpu) { throw std::runtime_error("GPU provider was not injected; no fallback"); }
        prefill_only = !configuration.gpu.residency;
        if (prefill_only) { async_upload = deferred_upload = false; }
        api = configuration.gpu.api;
        if (!api || api->version != 3 || api->size != sizeof(*api) || !api->create || !api->destroy || !api->declare ||
                !api->begin || !api->admit || !api->finish || !api->cancel) {
            throw std::runtime_error("GPU tier ABI mismatch");
        }
        if (configuration.gpu.format) {
            format = configuration.gpu.format;
            if (!format || format->version != 5 || format->size != sizeof(*format) || !format->prepare || !format->launch ||
                    !format->prepare_rows || !format->launch_rows) {
                throw std::runtime_error("GPU tier explicit-format ABI mismatch");
            }
        }
        if (prefill_enabled) {
            prefill_api = configuration.gpu.prefill;
            if (!prefill_api || prefill_api->version != 12 || prefill_api->size != sizeof(*prefill_api) ||
                    !prefill_api->prepare || !prefill_api->transient_available || !prefill_api->launch ||
                    !prefill_api->finish || !prefill_api->cancel || !prefill_api->cold_admission_active ||
                    !prefill_api->admit_cold || !prefill_api->lane || !prefill_api->seed_routes ||
                    !prefill_api->seed_host || !prefill_api->seed_wait) {
                throw std::runtime_error("GPU tier grouped-prefill ABI missing or incompatible; no fallback");
            }
            if (!format && !prefill_only) { throw std::runtime_error("GPU tier grouped prefill requires the explicit-format ABI"); }
        }
        if (configuration.gpu.elastic) {
            elastic = configuration.gpu.elastic;
            if (!elastic || elastic->version != 8 || elastic->size != sizeof(*elastic) ||
                    !elastic->phase_complete || !elastic->reserve_accumulate || !elastic->reserve ||
                    !elastic->preload_slots || !elastic->preload || !elastic->reserve_pass) {
                throw std::runtime_error("GPU tier elastic lifecycle ABI mismatch");
            }
        }
        if (!prefill_only) {
            // what the tier holds: the next-layer prefetch asks, and the RAM cache, whose copy of such an expert is a backup
            residency = configuration.gpu.residency;
            if (!residency || residency->version != 3 || residency->size != sizeof(*residency) || !residency->held) {
                throw std::runtime_error("GPU residency ABI missing or incompatible; no fallback");
            }
        }
        if (deferred_upload) {
            if (!async_upload) { throw std::runtime_error("deferred VRAM uploads require async uploads"); }
            deferred_api = configuration.gpu.deferred;
            if (!deferred_api || deferred_api->version != 3 || deferred_api->size != sizeof(*deferred_api) ||
                    !deferred_api->admit || !deferred_api->collect || !deferred_api->wait) {
                throw std::runtime_error("GPU tier deferred-upload ABI missing or incompatible; no fallback");
            }
            deferred.reserve(64);
        }
        if (async_upload) { ram_leases.reserve(16); }
        char error[512] = {};
        if (configuration.production) {
            const auto * settings_api = configuration.gpu.settings;
            if (!settings_api || settings_api->version != 2 || settings_api->size != sizeof(*settings_api) ||
                    settings_api->runtime_services_size != sizeof(ssd::runtime_services) || !settings_api->create) {
                throw std::runtime_error("GPU tier typed-settings ABI missing or incompatible");
            }
            const ssd::runtime_services services{ configuration.events, &configuration.debug, configuration.host,
                &configuration.gpu, configuration.gpu_device, configuration.source, configuration.gpu_transport };
            context = settings_api->create(&configuration.settings, &services, error, sizeof(error));
        } else {
            const auto * test_api = configuration.gpu.testing;
            if (!test_api || test_api->version != 3 || test_api->size != sizeof(*test_api) || !test_api->create) {
                throw std::runtime_error("explicit CUDA fixture factory missing");
            }
            context = test_api->create(bytes, &configuration.policy.tier, error, sizeof(error));
        }
        if (!context) { throw std::runtime_error(std::string("GPU tier create: ") + error); }
        if (api->declare(context, &layout, error, sizeof(error))) {
            api->destroy(context); context = nullptr;
            throw std::runtime_error(std::string("GPU tier: ") + error);
        }
        if (configuration.gpu.policy) {
            policy_api = configuration.gpu.policy;
            if (!policy_api || policy_api->version != 5 || policy_api->size != sizeof(*policy_api) ||
                    !policy_api->set_miss_cost || !policy_api->set_host_demand || !policy_api->set_host_floor ||
                    !policy_api->reclaim_host || !policy_api->host_bytes || !policy_api->set_thread_cpus || !policy_api->set_ram_holds) {
                throw std::runtime_error("GPU tier admission-policy ABI mismatch");
            }
        }
        if (configuration.gpu.host) {
            host_api = configuration.gpu.host;
            if (!host_api || host_api->version != 3 || host_api->size != sizeof(*host_api) ||
                    !host_api->available || !host_api->launch || !host_api->costs || !host_api->register_host ||
                    !host_api->unregister_host || !host_api->costs2) {
                throw std::runtime_error("GPU tier host-memory ABI mismatch");
            }
        }
    }
    ~sink_vram() {
        if (host_experts) { std::fprintf(stderr, "[ssd_vram_host_sink] gpu_host_experts=%llu\n", (unsigned long long) host_experts); }
        if (context) { api->destroy(context); }
        if (deferred_upload) { std::fprintf(stderr, "[ssd_vram_deferred_sink] queued=%llu collected=%llu aborted=%llu stale_leases=%llu\n",
            (unsigned long long) deferred_queued, (unsigned long long) deferred_collected, (unsigned long long) deferred_aborted,
            (unsigned long long) deferred_stale); }
    }
    void check(int result, const char * error) {
        if (result) { throw std::runtime_error(std::string("GPU tier: ") + error); }
    }
    // The tier's threads copy and wait beside this thread, the coordinator, which launches a decode layer's engine calls
    // itself and polls through the layer: they take the process's other CPUs, where it does not wait behind them (all
    // of them when none is left, its own when the process's are unknown). Set again when the coordinator's change.
    void place_threads() {
        if (!placement_due || !policy_api) { return; }
        if (ssd::platform::thread_pinning() == ssd::platform::pin_policy::unsupported) {
            placement_due = false;
            return;
        }
        std::string why;
        if (!ssd::platform::current_thread_cpus(coordinator_cpus, &why)) {
            throw std::runtime_error("GPU tier thread placement: " + why);
        }
        ssd::platform::cpu_list cpus;
        for (int cpu : process_cpus) {
            if (std::find(coordinator_cpus.begin(), coordinator_cpus.end(), cpu) == coordinator_cpus.end()) {
                cpus.push_back(cpu);
            }
        }
        if (cpus.empty()) { cpus = process_cpus.empty() ? coordinator_cpus : process_cpus; }
        if (cpus != thread_cpus) {
            char error[512] = {};
            check(policy_api->set_thread_cpus(context, cpus.data(), int(cpus.size()), error, sizeof(error)), error);
            thread_cpus = cpus;
        }
        placement_due = false;
    }
    void begin(uint64_t epoch, uint64_t token, bool decode, sink_cache & cache, bool request = false) {
        if (!context) { return; }
        placement_due = true;
        // Graph-layer prefill calls repeat the context boundary transition.
        // The first transition owns shrink/reclaimer arming; repeating it after
        // scheduler reserve would incorrectly re-arm OOM reclamation mid-graph.
        // A prefill phase stays open until phase_complete(true) or a decode
        // begin, not until the next decode graph: a request that samples no
        // decode step must still let the next request reopen prefill. A
        // request's boundary opens a new phase even then: a prompt evaluated
        // outside any request leaves its phase open.
        if (prefill_open && !decode && !request) { return; }
        if (deferred_upload) {
            // Anything but a later decode step of this epoch (a token, or a draft's rows, at any position) may release
            // the arena or the RAM cache.
            const bool next = decode && this->decode && have_token && epoch == this->epoch;
            collect_deferred(cache, next ? SSD_VRAM_COLLECT_NONE : SSD_VRAM_COLLECT_ALL);
        }
        char error[512] = {};
        const int result = api->begin(context, epoch, token, decode, error, sizeof(error));
        check(result, error);
        this->epoch = epoch;
        this->decode = decode;
        prefill_open = !decode;
        this->token = token;
        have_token = decode;
    }
    // A pass's engine buffers, announced before its reads (none without the GPU's grouped prefill).
    void reserve_accumulate(int tokens) {
        if (!context || !elastic || !prefill_enabled) { return; }
        char error[512] = {};
        check(elastic->reserve_accumulate(context, tokens, error, sizeof(error)), error);
    }
    // The working memory a pass of `tokens` tokens cannot run without, held at that size while its prompt graph is
    // reserved (ssd_vram_elastic_api reserve_pass).
    void reserve_pass(int tokens) {
        if (!context || !elastic || !prefill_enabled) { return; }
        char error[512] = {};
        check(elastic->reserve_pass(context, tokens, error, sizeof(error)), error);
    }
    // At load (unified memory): the tier's storage before any request, for the declared layout's experts.
    void reserve() {
        if (!context || !elastic || (!format && !prefill_only)) { return; }
        char error[512] = {};
        check(elastic->reserve(context, error, sizeof(error)), error);
    }
    // At load, after the load's passes (ssd_cpu_sink_preload): the slots no entry holds, a tier made at load having
    // grown into the card first if its memory settled; 0 without a tier.
    size_t preload_slots() {
        if (!context || !elastic) { return 0; }
        int slots = 0;
        char error[512] = {};
        check(elastic->preload_slots(context, &slots, error, sizeof(error)), error);
        return size_t(std::max(0, slots));
    }
    // One expert into an empty slot from its roles in host memory, keyed as decode keys it (sink_cache::key):
    // false when no slot is empty or the tier holds it already.
    bool preload(int32_t layer, const sink_request & expert, const void * const * data) {
        ssd_vram_request r = {};
        r.layer = layer; r.expert = expert.id; r.weight = 1.0f;
        for (int role = 0; role < 3; ++role) {
            const auto k = sink_cache::key(expert.role[role]);
            r.role[role] = { k.device, k.inode, k.size, k.offset, k.bytes, k.mtime_s, k.mtime_ns, k.ctime_s, k.ctime_ns, k.inode_hi };
        }
        int copied = 0;
        char error[512] = {};
        check(elastic->preload(context, &r, data[0], data[1], data[2], &copied, error, sizeof(error)), error);
        return copied != 0;
    }
    void phase_complete(bool decode) {
        if (decode) { prefill_open = false; } // the tier leaves prefill: scratch released, arena grown
        if (!context || !elastic) { return; }
        char error[512] = {};
        check(elastic->phase_complete(context, decode ? 1 : 0, error, sizeof(error)), error);
    }
    // A decode run's experts of routed layer `layer`: the tier pins those it holds as hits. A run of several rows names
    // the union of its rows' experts, the first `counted` its first row's (prepare_rows); SIZE_MAX: a run of one row.
    void prepare(std::vector<sink_request> & source, int32_t layer, sink_cache & cache, bool unweighted = false,
            size_t counted = SIZE_MAX) {
        hits = 0;
        if (!context || prefill_only) { return; }
        place_threads();
        const bool rows = counted != SIZE_MAX;
        if (layer < 0 || layer >= SSD_VRAM_MAX_LAYERS || source.size() > (rows ? 256u : 16u)) {
            throw std::runtime_error(rows ? "GPU tier requires a routed layer and <=256 experts a decode step" :
                "GPU tier requires a routed layer and <=16 slots");
        }
        if (!format) {
            throw std::runtime_error("GPU tier lacks the explicit expert format ABI for these experts; no fallback");
        }
        if (deferred_upload && decode) {
            // The RAM cache refuses a layer's prepare while that layer's entries are leased.
            collect_deferred(cache, cache.allocation == sink_cache::global ? SSD_VRAM_COLLECT_ALL : layer);
        }
        upload_queued.assign(source.size(), 0);
        requests.resize(source.size()); slots.assign(source.size(), -1);
        for (size_t i = 0; i < source.size(); ++i) {
            auto & r = requests[i]; r.layer = layer; r.expert = source[i].id; r.weight = unweighted ? 1.0f : source[i].weight;
            for (int role = 0; role < 3; ++role) {
                const auto k = sink_cache::key(source[i].role[role]);
                r.role[role] = { k.device, k.inode, k.size, k.offset, k.bytes,
                                k.mtime_s, k.mtime_ns, k.ctime_s, k.ctime_ns, k.inode_hi };
            }
        }
        char error[512] = {};
        const int result = rows ?
            format->prepare_rows(context, requests.data(), int(requests.size()), int(counted), slots.data(), error, sizeof(error)) :
            format->prepare(context, requests.data(), int(requests.size()), slots.data(), error, sizeof(error));
        format_path = true;
        check(result, error);
        for (size_t i = 0; i < source.size(); ++i) { source[i].vram_slot = slots[i]; hits += slots[i] >= 0; }
    }
    // The tier's engines take the f32 input row.
    void launch(const float * input, size_t bytes, const ssd_cpu_sink_activation & activation) {
        if (!context || prefill_only) { return; }
        char error[512] = {};
        int result;
        if (format_path) {
            const ssd_vram_activation a = { activation.kind, activation.situ_beta, activation.situ_linear_beta, activation.swiglu_limit };
            result = format->launch(context, input, bytes, &a, error, sizeof(error));
        } else {
            throw std::runtime_error("GPU launch requires an explicit expert format");
        }
        check(result, error);
    }
    // A run of several rows: each route to an expert the tier holds runs on its row's f32 input (rows of `latent`
    // floats), and finish writes its row of the contributions, a route's. A post-norm model's routes come back
    // unweighted, as a one-row layer's requests do.
    void launch_rows(const float * input, int latent, const std::vector<sink_route> & routes,
            const ssd_cpu_sink_activation & activation, bool unweighted) {
        if (!context || prefill_only) { return; }
        if (!format_path) { throw std::runtime_error("GPU launch requires an explicit expert format"); }
        route_request.clear(); route_row.clear(); route_weight.clear();
        for (const auto & r : routes) {
            route_request.push_back(int32_t(r.request));
            route_row.push_back(r.row);
            route_weight.push_back(unweighted ? 1.0f : r.weight);
        }
        const ssd_vram_activation a = { activation.kind, activation.situ_beta, activation.situ_linear_beta, activation.swiglu_limit };
        char error[512] = {};
        check(format->launch_rows(context, input, size_t(latent) * sizeof(float), route_request.data(), route_row.data(),
            route_weight.data(), int(routes.size()), &a, error, sizeof(error)), error);
    }
    void pin_ram_batch(sink_cache & cache, const std::vector<sink_request> & source) {
        if (!async_upload || !decode) { return; }
        if (!ram_leases.empty()) { throw std::runtime_error("GPU tier still holds a previous RAM batch"); }
        // One lease per physical slot covers CPU, its read CQEs and a possible
        // borrowed upload. Repeated router IDs cannot release it twice.
        for (const auto & r : source) {
            const int index = r.cache_hit >= 0 ? r.cache_hit : r.cache_admit;
            if (index < 0 || std::find(ram_leases.begin(), ram_leases.end(), index) != ram_leases.end()) { continue; }
            cache.acquire_lease(index, r); ram_leases.push_back(index);
        }
    }
    void admit(size_t index, const void * const * data, bool borrow_until_finish) {
        if (!context || prefill_only) { return; }
        char error[512] = {};
        if (deferred_upload && borrow_until_finish) {
            int queued = 0;
            check(deferred_api->admit(context, &requests.at(index), data[0], data[1], data[2], &queued, error, sizeof(error)), error);
            if (queued) { upload_queued.at(index) = 1; ++deferred_queued; }
            return;
        }
        const int result = api->admit(context, &requests.at(index), data[0], data[1], data[2],
                                      borrow_until_finish, error, sizeof(error));
        check(result, error);
    }
    // Which of `count` experts of `layer` the tier holds now (out: 1 or 0); none without a tier.
    void held(int32_t layer, const int32_t * experts, int count, uint8_t * out) const {
        std::fill(out, out + count, uint8_t(0));
        if (context && residency) { residency->held(context, layer, experts, count, out); }
    }
    // A tier that keeps experts across layers, not one that serves grouped prefill alone (the graph lane).
    bool holds_experts() const { return context && !prefill_only; }
    void set_host_demand(uint64_t bytes) {
        if (context && policy_api) { policy_api->set_host_demand(context, bytes); }
    }
    // The host-memory ledger's floor, which the tier keeps free on unified memory.
    void set_host_floor(uint64_t bytes) {
        if (context && policy_api) { policy_api->set_host_floor(context, bytes); }
    }
    // Unified memory: tier blocks go so that `bytes` of host memory can be allocated (false: a layer is live, or not
    // enough could go). Deferred uploads are collected first by the caller.
    bool reclaim_host(uint64_t bytes) {
        return context && policy_api && !policy_api->reclaim_host(context, bytes);
    }
    // DRAM the tier holds on unified memory (0 on a discrete GPU).
    uint64_t host_bytes() {
        return context && policy_api ? policy_api->host_bytes(context) : 0;
    }
    // The tier prices a replacement by whether the RAM cache keeps a copy of the expert it gives up.
    void set_ram_holds(sink_cache & cache) {
        if (!context || !policy_api) { return; }
        policy_api->set_ram_holds(context, [](void * p, int32_t layer, int32_t expert) {
            return int(static_cast<const sink_cache *>(p)->holds(layer, expert)); }, &cache);
    }
    void set_miss_cost(double ram_us, double drive_us) {
        if (context && policy_api && decode && (ram_us > 0 || drive_us > 0)) { policy_api->set_miss_cost(context, ram_us, drive_us); }
    }
    // The GPU can compute a decode expert from host memory in this layer (in place, or after a copy: costs2 says).
    bool host_ready() {
        return context && host_api && decode && format_path && host_api->available(context);
    }
    void host_costs(double & resident_us, double & host_us) {
        resident_us = host_us = 0;
        if (context && host_api) { host_api->costs(context, &resident_us, &host_us); }
    }
    // Page-locks host memory for the device's copies (no-op where it reads host memory in place). false: refused.
    bool register_host(const void * pointer, size_t bytes, std::string * why = nullptr) {
        if (!context || !host_api) { return false; }
        char error[256] = {};
        const bool ok = host_api->register_host(context, pointer, bytes, error, sizeof(error)) == 0;
        if (!ok && why) { *why = error; }
        return ok;
    }
    bool unregister_host(const void * pointer) {
        if (!context || !host_api) { return false; }
        char error[256] = {};
        return host_api->unregister_host(context, pointer, error, sizeof(error)) == 0;
    }
    // Queues experts behind the layer's resident batch, as one engine batch where possible; false if the tier
    // has no launched layer to follow.
    bool launch_host(const std::vector<ssd_vram_host_job> & jobs) {
        char error[512] = {};
        int accepted = 0;
        check(host_api->launch(context, jobs.data(), int(jobs.size()), &accepted, error, sizeof(error)), error);
        if (accepted) { host_experts += jobs.size(); }
        return accepted != 0;
    }
    void finish(float * contributions, size_t stride, sink_cache & cache, const std::vector<sink_request> & source) {
        if (!context || prefill_only) { return; }
        char error[512] = {};
        const int result = api->finish(context, contributions, stride, error, sizeof(error));
        check(result, error);
        if (!decode) { return; }
        if (deferred_upload) { retain_deferred(cache, source); }
        release_ram_batch(cache);
        if (deferred_upload) { collect_deferred(cache, SSD_VRAM_COLLECT_NONE); }
    }
    // The layer's grouped prefill on the tier: every format the tier has a lane for (its decode arena may wait for the
    // first decode token).
    int prepare_prefill(std::vector<sink_request> & source, int32_t layer, bool post_norm) {
        hits = 0;
        prefill_plan.valid = false;
        learning.cpu_fit = {};
        prefill_stats = {};
        prefill_batched = prefill_in_place = false;
        if (!context || !prefill_enabled || source.empty()) { return 0; }
        place_threads();
        if (layer < 0 || layer >= SSD_VRAM_MAX_LAYERS || source.size() > static_cast<size_t>(layer_experts)) {
            throw std::runtime_error("GPU grouped prefill requires a routed layer and a distinct expert union");
        }
        if (!learning.window) { learning.window = std::max<size_t>(1, size_t(routed_layers)); }
        requests.resize(source.size()); slots.assign(source.size(), -1);
        for (size_t i = 0; i < source.size(); ++i) {
            auto & r = requests[i]; r.layer = layer; r.expert = source[i].id; r.weight = 1.0f;
            for (int role = 0; role < 3; ++role) {
                const auto k = sink_cache::key(source[i].role[role]);
                r.role[role] = { k.device, k.inode, k.size, k.offset, k.bytes,
                                k.mtime_s, k.mtime_ns, k.ctime_s, k.ctime_ns, k.inode_hi };
            }
        }
        char error[512] = {};
        // the pass's routes of each request, so that the prepare seeds the layer's empty slots with the experts the
        // pass routes most (ssd_vram_prefill_api v10)
        if (prefill_seed_routes.size() == requests.size()) {
            check(prefill_api->seed_routes(context, prefill_seed_routes.data(), int(prefill_seed_routes.size()), error,
                sizeof(error)), error);
        }
        prefill_seed_routes.clear();
        check(prefill_api->prepare(context, requests.data(), int(requests.size()), slots.data(), error, sizeof(error)), error);
        prefill_lane = {};
        prefill_api->lane(context, &prefill_lane);
        if (prefill_lane.engine == SSD_VRAM_PREFILL_ENGINE_NONE || (post_norm && !prefill_lane.post_norm)) {
            // the tier pinned the layer's residents only where it has a lane: give them back
            if (std::any_of(slots.begin(), slots.end(), [](int slot) { return slot >= 0; })) {
                check(prefill_api->cancel(context, error, sizeof(error)), error);
            }
            std::fill(slots.begin(), slots.end(), -1);
            return 0;
        }
        prefill_batched = prefill_lane.engine == SSD_VRAM_PREFILL_ENGINE_BATCHED;
        for (size_t i = 0; i < source.size(); ++i) {
            source[i].vram_slot = slots[i];
            hits += slots[i] >= 0;
        }
        return hits;
    }
    // The layer's experts as the cost table's planner takes them (ssd_place_item), for decode and grouped prefill
    // alike: routes(i) its tokens in the layer (0: no work), movable(i) whether the caller can hand it to the GPU,
    // needs_slot(i) whether a move takes one of the tier's free device slots. Its host memory is page-locked where its
    // RAM cache slot is (the decode registrar), or, for a read into the ring, where the ring is.
    template <class Routes, class Movable, class NeedsSlot>
    std::vector<ssd_place_item> place_items(const std::vector<sink_request> & source, Routes routes, Movable movable,
            NeedsSlot needs_slot) const {
        std::vector<ssd_place_item> items(source.size());
        auto locked = [&](int entry) { return entry >= 0 && ram_slot_locked && ram_slot_locked(entry); };
        for (size_t i = 0; i < source.size(); ++i) {
            const auto & r = source[i];
            auto & x = items[i];
            x.routes = routes(i);
            x.mb = double(r.role[0].nbytes + r.role[1].nbytes + r.role[2].nbytes) / 1e6;
            x.mb_early = double(r.role[0].nbytes + r.role[1].nbytes) / 1e6;
            x.resident = r.vram_slot >= 0;
            if (x.resident || x.routes <= 0) { continue; }
            x.read = r.cache_hit < 0;
            x.locked = r.cache_hit >= 0 ? locked(r.cache_hit) : r.cache_admit >= 0 ? locked(r.cache_admit) : ring_locked;
            x.movable = movable(i);
            x.needs_slot = needs_slot(i);
        }
        return items;
    }
    void select_prefill_transient(std::vector<sink_request> & source,
            ssd_cpu_sink_prefill_batch & batch, sink_cache & cache, size_t ssd_staging_limit, size_t ring_slots,
            const ssd_place_table & table) {
        prefill_transient.clear();
        for (auto & request : source) {
            request.vram_transient = false;
            request.vram_ssd_transient = false;
            request.vram_ssd_streaming = false;
            request.vram_ssd_staging = -1;
            request.lane_start_us = 0.0;
            request.prefill_routes = 0;
        }
        const bool batched = prefill_batched;
        if (!context || !prefill_enabled || !batched || source.empty()) { return; }
        if (!prefill_api->transient_available(context)) { return; }

        std::vector<int> token_routes(source.size(), 0);
        std::vector<int> last_token(source.size(), -1);
        for (int token_index = 0; token_index < batch.ntokens; ++token_index) {
            for (int slot = 0; slot < batch.nslots; ++slot) {
                const size_t route = size_t(token_index) * size_t(batch.nslots) + size_t(slot);
                const int32_t request = batch.route_request_index[route];
                if (request >= 0 && size_t(request) < source.size() &&
                        last_token[size_t(request)] != token_index) {
                    ++token_routes[size_t(request)];
                    last_token[size_t(request)] = token_index;
                }
            }
        }
        for (size_t i = 0; i < source.size(); ++i) { source[i].prefill_routes = token_routes[i]; }

        // The makespan rule places the layer from the cost table (ggml-ssd/place/layer-plan.h, ssd_place_layer), as a
        // decode layer is placed: the CPU and the GPU at their measured lines for this pass's size, the copies at the measured rate of their transport (from the
        // page-locked ring or RAM slot: DMA on the link while the GPU computes; pageable: staged by the GPU's
        // worker), the drive's line, and the form the reads take (the list schedule when they fit the ring,
        // the coupled streamed form otherwise). The candidates move in order of routes, and the planner keeps the
        // fewest within its form's resolution of the lowest time. The reads are then issued in the order the
        // lanes need them (lane_start_us), so that the lanes overlap. An expert moves to the GPU from a leased RAM
        // entry or from the drive (a streamed transient holds a ring slot and a device slot, whatever the count).
        auto expert_bytes = [&source](size_t i) {
            return source[i].role[0].nbytes + source[i].role[1].nbytes + source[i].role[2].nbytes;
        };
        auto ram_movable = [&](size_t i) {
            return source[i].cache_hit >= 0 && source[i].cache_lease && token_routes[i] > 0;
        };
        auto ssd_movable = [&](size_t i) { return source[i].cache_hit < 0 && token_routes[i] > 0; };
        prefill_policy_experts.resize(source.size());
        for (size_t i = 0; i < source.size(); ++i) {
            prefill_policy_experts[i] = { source[i].id, source[i].vram_slot >= 0,
                source[i].cache_hit >= 0, source[i].cache_lease, expert_bytes(i) };
        }
        std::vector<ssd_place_item> items;
        const ssd::place::prefill_input input = {prefill_policy_experts, token_routes, items, table,
            batch.ntokens, ssd_staging_limit, ring_slots};
        const auto counted = ssd::place::count_prefill(input, batch.gpu_ssd_transient_candidates);
        items = place_items(source, [&](size_t i) { return token_routes[i]; },
            [&](size_t i) { return ram_movable(i) || ssd_movable(i); }, [](size_t) { return false; });
        const auto selected_plan = ssd::place::plan_prefill(input, counted, prefill_in_place);
        const auto & placed = selected_plan.placed;
        size_t ram_selected = 0, ssd_selected = 0;
        uint64_t ram_selected_routes = 0, ssd_selected_routes = 0;
        uint64_t ram_selected_bytes = 0, ssd_selected_bytes = 0;
        for (const auto & item : selected_plan.chosen) {
            const size_t index = item.index;
            const int routes = token_routes[index];
            const uint64_t bytes = expert_bytes(index);
            ssd_vram_prefill_transient selected = {};
            selected.request_index = int32_t(index);
            selected.source = item.source;
            if (item.source == SSD_VRAM_PREFILL_TRANSIENT_RAM) {
                for (int role = 0; role < 3; ++role) {
                    selected.role[role] = static_cast<const char *>(cache.data(source[index].cache_hit, role)) + source[index].role[role].data_offset;
                }
                ++ram_selected;
                ram_selected_routes += uint64_t(routes);
                ram_selected_bytes += bytes;
            } else {
                source[index].vram_ssd_transient = true;
                source[index].vram_ssd_staging = int(ssd_selected++);
                ssd_selected_routes += uint64_t(routes);
                ssd_selected_bytes += bytes;
            }
            prefill_transient.push_back(selected);
            source[index].vram_transient = true;
        }
        prefill_plan = { true, batch.ntokens, placed.cpu, placed.gpu_lane, placed.link, placed.drive,
            placed.fill, placed.overhead, placed.time };
        // Each lane's predicted start of its experts (the GPU's in selection order, a page-locked copy at its
        // place on the link; the CPU's in request order), for the reads' issue order.
        for (size_t i = 0; i < source.size(); ++i) { source[i].lane_start_us = placed.start[i]; }
        std::fprintf(stderr,
            "[ssd_cpu_prefill_schedule] format=%s rule=makespan ssd_limit=%zu "
            "ram_candidates=%zu ram_selected=%zu ram_selected_routes=%llu ram_upload_bytes=%llu "
            "ssd_candidates=%zu ssd_selected=%zu ssd_selected_routes=%llu ssd_upload_bytes=%llu "
            "cpu_backlog_before_us=%.1f cpu_backlog_after_us=%.1f gpu_backlog_before_us=%.1f "
            "gpu_backlog_after_us=%.1f link_backlog_us=%.1f "
            "drive_us=%.1f fill_us=%.1f gpu_overhead_us=%.1f ring=%zu form=%s ring_locked=%d in_place=%d "
            "makespan_before_us=%.1f makespan_after_us=%.1f scratch_available=1 displacement_slots=0\n",
            "batched", selected_plan.ssd_limit,
            selected_plan.ram_candidates,ram_selected,(unsigned long long)ram_selected_routes,
            (unsigned long long)ram_selected_bytes,selected_plan.ssd_candidates,ssd_selected,
            (unsigned long long)ssd_selected_routes,(unsigned long long)ssd_selected_bytes,
            selected_plan.cpu_before,selected_plan.cpu_after,selected_plan.gpu_before,selected_plan.gpu_after,selected_plan.link_after,
            placed.drive,placed.fill,placed.overhead,ring_slots,selected_plan.in_ring?"ring":"streamed",int(ring_locked),
            int(prefill_in_place),selected_plan.time_before,selected_plan.time_after);
    }
    void bind_prefill_ssd_transient(size_t request_index, const void * const data[3],
            int (*stage)(void *, int32_t, int) = nullptr, void * context = nullptr) {
        for (auto & item : prefill_transient) {
            if (item.source != SSD_VRAM_PREFILL_TRANSIENT_SSD ||
                    item.request_index != int32_t(request_index)) { continue; }
            for (int role = 0; role < 3; ++role) {
                if (!data[role] || item.role[role]) {
                    throw std::runtime_error("invalid SSD prefill staging binding");
                }
                item.role[role] = data[role];
            }
            item.stage = stage;
            item.stage_context = context;
            return;
        }
        throw std::runtime_error("SSD prefill staging request was not scheduled");
    }
    void launch_prefill(const float * input, size_t stride, const int32_t * route_requests, const float * weights,
            int nslots, int ntokens, const ssd_cpu_sink_activation & activation) {
        if (!context || !prefill_enabled || (!hits && prefill_transient.empty())) { return; }
        const ssd_vram_prefill_launch options = {
            { activation.kind, activation.situ_beta, activation.situ_linear_beta, activation.swiglu_limit },
            activation.post_exp_norm, activation.post_exp_norm_eps, int32_t(prefill_in_place),
        };
        char error[512] = {};
        check(prefill_api->launch(context, input, stride, route_requests, weights, nslots, ntokens,
                prefill_transient.data(), int(prefill_transient.size()), &options, error, sizeof(error)), error);
        prefill_job_active = true;
    }
    void finish_prefill(float * output, size_t stride, ssd_cpu_sink_prefill_batch & batch) {
        if (!context || !prefill_enabled || !prefill_job_active) { return; }
        char error[512] = {};
        prefill_stats = {};
        check(prefill_api->finish(context, output, stride, &prefill_stats, error, sizeof(error)), error);
        batch.gpu_transient_experts = prefill_stats.ram_transient_experts;
        batch.gpu_transient_routes = prefill_stats.ram_transient_routes;
        batch.gpu_transient_upload_bytes = prefill_stats.ram_transient_upload_bytes;
        batch.gpu_transient_upload_us = prefill_stats.ram_transient_upload_us;
        batch.gpu_ssd_transient_experts = prefill_stats.ssd_transient_experts;
        batch.gpu_ssd_transient_routes = prefill_stats.ssd_transient_routes;
        batch.gpu_ssd_transient_upload_bytes = prefill_stats.ssd_transient_upload_bytes;
        batch.gpu_ssd_transient_upload_us = prefill_stats.ssd_transient_upload_us;
        batch.gpu_worker_us = prefill_stats.total_worker_us;
        batch.gpu_expert_us = prefill_stats.gpu_fit_us;
        batch.gpu_read_wait_us = prefill_stats.read_wait_us;
        hits = 0; prefill_job_active = false; prefill_transient.clear();
    }
    // A request the CPU computes in a sink prefill: the tier copies its payload into the seed slot it reserved for it,
    // if any (ssd_vram_prefill_api v10). seed_wait returns once the copy is done, before the payload's ring slot or
    // RAM cache lease goes back.
    void seed_host(size_t request, const void * const * data) {
        if (!context || !prefill_api) { return; }
        char error[512] = {};
        check(prefill_api->seed_host(context, int32_t(request), data[0], data[1], data[2], error, sizeof(error)), error);
    }
    void seed_wait(size_t request) {
        if (!context || !prefill_api) { return; }
        char error[512] = {};
        check(prefill_api->seed_wait(context, int32_t(request), error, sizeof(error)), error);
    }
    // The fewest tokens a grouped-prefill pass needs to teach the prompt lines: SSDTEST_PREFILL_FIT_MIN, 128 by default
    // (0: every pass above the vector engine's, as before).
    static int prefill_fit_min_tokens() {
        static const int tokens = [] {
            const char * value = std::getenv("SSDTEST_PREFILL_FIT_MIN");
            return value && *value ? std::max(0, std::atoi(value)) : 128;
        }();
        return tokens;
    }
    // The CPU consumer's time for one expert of the current grouped-prefill layer.
    void observe_prefill_cpu(int routes, double us) {
        if (prefill_plan.valid && routes > 0) { learning.cpu_fit.add(double(routes), us); }
    }
    ssd::place::lane_geometry lane_geometry() const {
        return { prefill_lane.token_bytes, prefill_lane.output_bytes,
            prefill_lane.engine == SSD_VRAM_PREFILL_ENGINE_BATCHED, prefill_lane.in_place != 0 };
    }
    double overhead_row_prior(double locked_us_per_mb) const {
        return ssd::place::overhead_row_prior(prior, lane_geometry(), locked_us_per_mb);
    }
    // After each grouped-prefill layer: read_us is the I/O time with reads in flight, layer_us the layer so far. The
    // batched lanes' lines are refit over the last pass's layers; table() then builds the cost table from them (with
    // decode's lines and the tier's copy rates), and the calibrated line prints it by the names the start values take,
    // with this layer's prediction (made before it ran, on the terms of then) against what it measured.
    template <class Table>
    void calibrate_prefill(double cpu_us, const ssd_cpu_sink_prefill_batch & batch, uint64_t read_bytes,
            double read_us, double layer_us, Table table) {
        if (!prefill_batched || !prefill_plan.valid) { return; }
        const prefill_plan_state plan = prefill_plan;
        prefill_plan.valid = false;
        // the batched lanes' lines: a one-token pass ran the vector engine and is priced as decode, and a pass too small
        // to say what a prompt costs leaves them as they are (ssd::place::prefill_pass_teaches)
        if (!ssd::place::prefill_pass_teaches(plan.ntokens, prefill_lane.vector_tokens, prefill_fit_min_tokens())) {
            return;
        }
        ssd::place::prefill_feedback measured = {};
        measured.gpu = { prefill_stats.gpu_fit_experts, prefill_stats.gpu_fit_routes,
            prefill_stats.gpu_fit_routes_sq, prefill_stats.gpu_fit_us, prefill_stats.gpu_fit_route_us };
        measured.host = { prefill_stats.host_fit_experts, prefill_stats.host_fit_routes,
            prefill_stats.host_fit_routes_sq, prefill_stats.host_fit_us, prefill_stats.host_fit_route_us };
        measured.upload_us = batch.gpu_transient_upload_us;
        measured.ssd_upload_us = batch.gpu_ssd_transient_upload_us;
        measured.engine_overhead_us = prefill_stats.engine_overhead_us;
        measured.transient_wait_us = prefill_stats.transient_wait_us;
        measured.output_add_us = prefill_stats.output_add_us;
        measured.total_worker_us = prefill_stats.total_worker_us;
        measured.read_wait_us = prefill_stats.read_wait_us;
        measured.read_bytes = read_bytes; measured.read_us = read_us; measured.ntokens = plan.ntokens;
        const auto fitted = ssd::place::observe_prefill_lines(learning, cost, prior, measured);
        const auto & overhead = fitted.overhead;
        ssd::place::observe_prefill_overhead(learning, cost, overhead, overhead_row_prior(table().locked_us_per_mb));
        const ssd_place_table t = table();
        std::fprintf(stderr,
            "[ssd_cpu_prefill_cost] calibrated=%llu tokens=%d samples=%zu gpu_samples=%zu gpu_host_samples=%zu "
            "cpu_fixed_us=%.3f cpu_route_us=%.3f "
            "gpu_fixed_us=%.3f gpu_route_us=%.3f gpu_host_fixed_us=%.3f gpu_host_route_us=%.3f link_gbps=%.3f "
            "pageable_gbps=%.3f drive_gbps=%.3f drive_fixed_us=%.3f gpu_overhead_fixed_us=%.3f gpu_token_us=%.3f "
            "gpu_overhead_samples=%.0f gpu_overhead_min_tokens=%d gpu_overhead_max_tokens=%d cpu_one_us=%.1f "
            "predicted_us=%.1f measured_us=%.1f cpu_predicted_us=%.1f cpu_us=%.1f gpu_predicted_us=%.1f gpu_us=%.1f "
            "drive_predicted_us=%.1f drive_us=%.1f gpu_overhead_predicted_us=%.1f gpu_overhead_us=%.1f\n",
            (unsigned long long) learning.calibrations, plan.ntokens, learning.cpu.items.size(),
            learning.gpu.items.size(), learning.gpu_host.items.size(),
            cost.cpu_fixed_us, cost.cpu_route_us, cost.gpu_fixed_us, cost.gpu_route_us, cost.gpu_host_fixed_us,
            cost.gpu_host_route_us, t.locked_us_per_mb > 0 ? 1e3 / t.locked_us_per_mb : 0.0,
            t.pageable_us_per_mb > 0 ? 1e3 / t.pageable_us_per_mb : 0.0, t.drive_us_per_mb > 0 ? 1e3 / t.drive_us_per_mb : 0.0,
            t.drive_fixed_us, cost.gpu_overhead_fixed_us, cost.gpu_token_us,
            overhead.samples.n, overhead.min_tokens, overhead.max_tokens, t.cpu_one_us,
            plan.layer_us, layer_us, plan.cpu_us, cpu_us, plan.gpu_us, fitted.gpu_lane_us,
            plan.drive_us, read_us, plan.gpu_overhead_us, fitted.gpu_overhead_us);
    }
    // The prefill window's drive samples (MB, us), for the table's drive line (fitted with decode's layers).
    void cancel_prefill() {
        if (!context || !prefill_enabled ||
                !prefill_job_active) { return; }
        char error[512] = {};
        if (prefill_api->cancel(context, error, sizeof(error))) {
            std::fprintf(stderr, "[ssd_vram_prefill] failed to drain GPU work: %s; aborting\n", error);
            std::abort();
        }
        hits = 0; prefill_job_active = false; prefill_transient.clear();
    }
    // Moves the RAM leases of this layer's queued uploads out of the batch; collect_deferred releases them.
    void retain_deferred(sink_cache & cache, const std::vector<sink_request> & source) {
        for (size_t i = 0; i < source.size() && i < upload_queued.size(); ++i) {
            if (!upload_queued[i]) { continue; }
            const int index = source[i].cache_hit >= 0 ? source[i].cache_hit : source[i].cache_admit;
            const auto lease = std::find(ram_leases.begin(), ram_leases.end(), index);
            if (index < 0 || lease == ram_leases.end()) { throw std::runtime_error("deferred VRAM upload without a RAM lease"); }
            ram_leases.erase(lease);
            deferred.push_back({requests[i], source[i], index, cache.generation});
        }
    }
    static bool same_key(const ssd_vram_request & a, const ssd_vram_request & b) {
        if (a.layer != b.layer || a.expert != b.expert) { return false; }
        for (int r = 0; r < 3; ++r) {
            const auto & x = a.role[r];
            const auto & y = b.role[r];
            if (x.device != y.device || x.inode != y.inode || x.inode_hi != y.inode_hi || x.size != y.size ||
                    x.offset != y.offset || x.bytes != y.bytes ||
                    x.mtime_s != y.mtime_s || x.mtime_ns != y.mtime_ns || x.ctime_s != y.ctime_s || x.ctime_ns != y.ctime_ns) {
                return false;
            }
        }
        return true;
    }
    // Publishes completed deferred uploads and releases their RAM leases; the RAM copies stay (backups).
    void collect_deferred(sink_cache & cache, int32_t wait_layer) {
        if (!deferred_upload || !context) { return; }
        try {
            ssd_vram_request done[16] = {};
            int32_t aborted[16] = {};
            int count = 0;
            do {
                char error[512] = {};
                check(deferred_api->collect(context, wait_layer, done, aborted, 16, &count, error, sizeof(error)), error);
                wait_layer = -2;
                for (int k = 0; k < count; ++k) {
                    const auto it = std::find_if(deferred.begin(), deferred.end(),
                        [&](const deferred_source & d) { return same_key(d.key, done[k]); });
                    if (it == deferred.end()) { throw std::runtime_error("GPU tier collected an upload without a CPU sink lease"); }
                    ++deferred_collected;
                    // A RAM cache released since the lease (pressure pause, geometry change) no longer holds it.
                    if (it->cache_generation != cache.generation) { ++deferred_stale; deferred.erase(it); continue; }
                    cache.release_lease(it->lease);
                    // An aborted upload's slot went with a reclaimed block: the RAM copy stays the only one.
                    if (aborted[k]) { ++deferred_aborted; }
                    deferred.erase(it);
                }
            } while (count == 16);
        } catch (...) {
            abandon_deferred(cache);
            throw;
        }
    }
    // After a failed collect: let every copy finish (a failed tier has already drained), then return the leases.
    void abandon_deferred(sink_cache & cache) {
        char error[512] = {};
        if (context) { deferred_api->wait(context, error, sizeof(error)); }
        for (const auto & d : deferred) {
            if (d.cache_generation != cache.generation) { continue; }
            const auto & e = cache.entries.at(size_t(d.lease));
            if (e.leases && !e.reserved) { cache.release_lease(d.lease); }
        }
        deferred.clear();
    }
    // Called by the RAM cache before it unmaps its arena.
    void wait_deferred() {
        if (!deferred_upload || !context || deferred.empty()) { return; }
        char error[512] = {};
        check(deferred_api->wait(context, error, sizeof(error)), error);
    }
    void release_ram_batch(sink_cache & cache) {
        for (int index : ram_leases) { cache.release_lease(index); }
        ram_leases.clear();
    }
    void cancel() {
        if (!context) { return; }
        char error[512] = {};
        if (api->cancel(context, error, sizeof(error))) {
            std::fprintf(stderr, "[ssd_vram_tier] failed to drain GPU work: %s; aborting\n", error);
            std::abort();
        }
        ram_leases.clear(); // caller releases RAM only after this drain
        deferred.clear(); upload_queued.clear();
        prefill_open = false;
    }
};
