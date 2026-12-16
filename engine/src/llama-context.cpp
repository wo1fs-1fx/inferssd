#include "llama-context.h"
#include "llama-node-name.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "ssd/cpu-runtime.h"
#include "ssd/model-adapter.h"
#include "ssd/host-gather.h"
#include "ssd/dense-homes.h"
#include "ggml-ssd/gpu/shared-memory.h"
#include "ggml-ssd/platform/file.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

//
// llama_context
//

namespace {

static std::atomic<uint64_t> ssd_cpu_sink_context_epoch { 1 };

}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    ssd_runtime(params.ssd_options ? std::make_unique<llama_ssd_context>(*params.ssd_options) : nullptr),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd())) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    // the rollback planes of the recurrent state exist where the model's graph writes them
    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && model.arch != LLM_ARCH_QWEN35MOE && model.arch != LLM_ARCH_QWEN4EXP) {
        LLAMA_LOG_INFO("%s: the recurrent state of %s does not roll back; n_rs_seq %u -> 0\n", __func__,
            llm_arch_name(model.arch), cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_threads        = params.n_threads;
    cparams.n_threads_batch  = params.n_threads_batch;
    cparams.yarn_ext_factor  = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast   = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow   = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings       = params.embeddings;
    cparams.embeddings_nextn = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv      = params.offload_kqv;
    cparams.no_perf          = params.no_perf;
    if (ssd_runtime) {
        const auto * engram = ssd_runtime->settings.integer("model.engram_prefetch");
        const auto * hc = ssd_runtime->settings.integer("model.hc_fused");
        if (engram) { cparams.ssd_engram_prefetch = *engram != 0; }
        if (hc) { cparams.ssd_hc_fused = *hc != 0; }
    }
    cparams.pooling_type     = params.pooling_type;
    cparams.warmup           = false;

    cparams.embeddings_layer_inp.resize(hparams.n_layer + 1, false);
    embd_layer_inp.resize(hparams.n_layer + 1);
    cparams.ctx_other = nullptr;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    // A sequence's context past the trained one holds positions the model has not seen, and its cache memory is
    // wasted, unless the RoPE is scaled to stretch the trained context. Sequences with caches of their own hold one
    // each; sequences that share a cache (kv_unified) may hold it between them, and theirs is left as asked.
    const uint32_t n_seq_ctx = std::max<uint32_t>(1, params.n_seq_max);
    const uint64_t n_ctx_max = uint64_t(hparams.n_ctx_train)*n_seq_ctx;
    if (hparams.n_ctx_train > 0 && cparams.n_ctx > n_ctx_max && (n_seq_ctx == 1 || !params.kv_unified) &&
            params.rope_freq_scale == 0.0f && params.yarn_orig_ctx == 0) {
        LLAMA_LOG_INFO("%s: n_ctx = %u is past the model's trained context, using n_ctx_train = %u a sequence\n",
                __func__, cparams.n_ctx, hparams.n_ctx_train);
        cparams.n_ctx = (uint32_t) n_ctx_max;
    }
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    auto rope_scaling_type = params.rope_scaling_type;
    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = true;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cpu_sink_enabled = ssd_runtime && !ssd_runtime->settings.sources()->empty();
    dense_gpu_phase_gate_enabled = cpu_sink_enabled;
    if (cpu_sink_enabled) {
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR ||
                (model.split_mode() == LLAMA_SPLIT_MODE_ROW && model.n_devices() > 1)) {
            throw std::runtime_error("SSD experts support single-device and layer split modes");
        }
        if (llama_ssd::describe_experts(model.arch, model.hparams, -1).activation ==
                llama_ssd::expert_activation::unsupported) {
            throw std::runtime_error("SSD CPU experts do not support this model architecture");
        }
        if (cparams.n_seq_max != 1) {
            throw std::runtime_error("SSD CPU experts require --parallel 1 (-np 1)");
        }
        if (cparams.n_ubatch > uint32_t(std::numeric_limits<int>::max() / 16)) {
            throw std::runtime_error("grouped CPU prefill ubatch exceeds route index range");
        }
        cpu_prefill_hint = *ssd_runtime->settings.integer("prefill.lookahead") != 0;
    }
    // The retained resource profile sizes each request's prompt graph, then
    // keeps a one-token decode graph. The configured ubatch remains available
    // to the recurrent backend and to the next prompt.
    reserve_horizon_enabled = true;
    // A prompt in one pass, the SSD experts' (each pass reads the experts it routes to once), its ubatch as large as
    // the context: each prompt reserves its own graph, a smaller ubatch where that does not fit (prefill_refit).
    cpu_prefill_actual_shape_enabled = cpu_sink_enabled;
    if (cpu_prefill_actual_shape_enabled) { cpu_prefill_configured_ubatch = cparams.n_ubatch; }
    // An SSD context's prompt graph holds the outputs the request asks for, not one a token: with routed experts or
    // without.
    cpu_prefill_output_sizing_enabled = ssd_runtime != nullptr;
    if (cpu_prefill_output_sizing_enabled) { sched_reserve_n_outputs = cparams.n_seq_max; }

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;

    // initialized later
    cparams.pipeline_parallel = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max     = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx         = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq     = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch       = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch      = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn   = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn    = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified    = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base     = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale    = %g\n",   __func__, cparams.rope_freq_scale);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        if (ssd_runtime) {
            for (const auto & backend : backends) { ssd_runtime->attach_backend(backend.get(), model.split_mode()); }
            // A model without routed experts streams the layers it keeps in host memory to the GPU; one with them
            // keeps the scheduler's own rule for any weight there, as before.
            ssd_runtime->stream.set_streaming(model.hparams.n_expert == 0);
            // the model files its homed layers are mapped from: a streamed layer without a pinned copy is read from
            // the drive, around the page cache
            const llama_dense_homes * homes = model.dense_homes();
            if (homes && ssd_runtime->services.gpu_transport && !homes->files().empty()) {
                std::vector<ssd::gpu::stream_file> files;
                for (const auto & file : homes->files()) {
                    std::string error;
                    const int fd = ssd::platform::open_direct(file.path.c_str(), &error);
                    if (fd < 0) {
                        LLAMA_LOG_WARN("%s: %s reads through its mapping: %s\n", __func__, file.path.c_str(), error.c_str());
                        continue;
                    }
                    files.push_back({file.base, uint64_t(file.bytes), fd});
                }
                (void) ssd_runtime->stream.stream_files(files.data(), files.size());
            }
            // After the backends: the sink has a GPU tier only when one of them injected its provider.
            if (cpu_sink_enabled) {
                // the routed layers (up, gate and down experts each) and their expert layout, described once here
                using layers = std::vector<ssd::store::expert_layout::routed_layer>;
                std::vector<std::pair<const ssd::runtime_services *, layers>> groups;
                const auto epoch = ssd_cpu_sink_context_epoch.fetch_add(1, std::memory_order_relaxed);
                for (uint32_t il = 0; il < model.hparams.n_layer_all(); ++il) {
                    const auto & layer = model.layers[il];
                    if (layer.ffn_up_exps && layer.ffn_gate_exps && layer.ffn_down_exps) {
                        const auto * target = &ssd_runtime->services_for(model.dev_layer(il));
                        auto group = std::find_if(groups.begin(), groups.end(),
                            [target](const auto & item) { return item.first == target; });
                        if (group == groups.end()) {
                            groups.emplace_back(target, layers{});
                            group = std::prev(groups.end());
                        }
                        group->second.push_back({ int32_t(il), { layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps } });
                    }
                }
                if (groups.empty()) { throw std::runtime_error("the model has no routed expert layers"); }
                cpu_sink_runtime = std::make_unique<llama_ssd_executor_group>();
                for (const auto & group : groups) {
                    cpu_sink_runtime->add(epoch, group.second, ssd_runtime->settings, *group.first, ssd_runtime->sources);
                }
            }
            auto * registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
            const auto get_api = reinterpret_cast<ssd::cpu::get_api_v2>(
                ggml_backend_reg_get_proc_address(registry, "ggml_backend_cpu_ssd_api_v2"));
            const auto * api = get_api ? get_api() : nullptr;
            if (!ssd::cpu::valid(api)) {
                throw std::runtime_error("CPU backend has no compatible SSD executor table");
            }
            // The host budget the settings give (host.headroom_mib, host.budget_mib), with routed experts or without:
            // the CPU backend's work memory takes its room from it as the expert caches do.
            if (!api->cache_make_room(nullptr, &ssd_runtime->settings, &ssd_runtime->services, 0, 0)) {
                throw std::runtime_error("cannot configure the context host budget");
            }
            for (auto & entry : ssd_runtime->additional_devices) {
                if (!api->cache_make_room(nullptr, &ssd_runtime->settings, &entry.second.services, 0, 0)) {
                    throw std::runtime_error("cannot configure host budget for the additional GPU");
                }
            }
            if (!api->attach_services(backend_cpu, &ssd_runtime->services)) {
                throw std::runtime_error("cannot attach context-owned CPU runtime services");
            }
        }

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    std::string spill_directory;
    uint32_t resident_cells = 0;
    if (ssd_runtime) {
        if (const auto * paths = ssd_runtime->settings.paths("kv.spill_directory"); paths && !paths->empty()) {
            if (paths->size() != 1 || cparams.n_seq_max != 1) {
                throw std::invalid_argument("kv.spill_directory requires one directory and one sequence");
            }
            spill_directory = paths->front();
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k   =*/ params.type_k,
            /*.type_v   =*/ params.type_v,
            /*.swa_full =*/ params.swa_full,
        };

        // n_ctx 0 in an SSD context: the largest context whose KV cache fits memory when full, with routed experts or
        // without (the expert caches and the layers a GPU holds give it room as it grows)
        // With kv.spill_directory the context is fitted too, and a context the SSD lets the cache grow to is taken in
        // place of an explicit one; without a spill (a cache that cannot spill, or no room on the SSD) an explicit
        // context stays as given.
        const bool fit_requested = params.n_ctx == 0 && ssd_runtime && cparams.n_seq_max == 1;
        if (fit_requested || !spill_directory.empty()) {
            const uint32_t fitted = fit_context(params_mem, spill_directory, resident_cells);
            if (fitted && fitted < cparams.n_ctx && (fit_requested || resident_cells)) {
                cparams.n_ctx = cparams.n_ctx_seq = fitted;
                cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;
                cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);
                if (cpu_prefill_actual_shape_enabled) { cpu_prefill_configured_ubatch = cparams.n_ubatch; }
            }
            LLAMA_LOG_INFO("%s: n_ctx = %u, what memory holds of the trained %u (n_batch = %u, n_ubatch = %u)\n",
                    __func__, cparams.n_ctx, hparams.n_ctx_train, cparams.n_batch, cparams.n_ubatch);
        }

        memory.reset(model.create_memory(params_mem, cparams));
        if (resident_cells && (!memory || !memory->set_kv_spill(spill_directory, resident_cells, [this](bool spilling) {
                if (sched) {
                    ggml_backend_sched_synchronize(sched.get());
                    ggml_backend_sched_reset(sched.get());
                }
                if (gf_res_prev) { gf_res_prev->reset(); }
                sched_need_reserve = true;
                // Where decode runs each node was recorded for the cache's old storage: a spilled cache is written on
                // the CPU and read through staging, a restored one on its devices again. A prompt graph is compared with
                // the decode graph of the same storage, recorded again when the decode graph is next reserved.
                decode_gpu_nodes.clear();
                if (spilling) {
                    ++kv_spilled_caches;
                } else {
                    GGML_ASSERT(kv_spilled_caches > 0);
                    --kv_spilled_caches;
                }
                cparams.pipeline_parallel = kv_spilled_caches == 0 && kv_default_pipeline;
            }))) {
            throw std::runtime_error("the chosen context does not support SSD-backed cache growth");
        }

        // The KV cache allocates its cells as they are used. Before it allocates more, the expert caches give the room
        // (on unified memory the device's bytes are the host's DRAM; a discrete GPU's tier gives its own in the
        // allocation); where they have none left, the layers the GPU holds give theirs; a refusal fails the batch that
        // needed them.
        if (memory) {
            memory->set_commit([this](size_t host_bytes, size_t device_bytes, const std::function<bool()> & allocate) {
                const auto grow = [&] {
                    return allocate() || (device_bytes && give_dense_layers(device_bytes) && allocate());
                };
                if (!cpu_sink_runtime) {
                    return grow();
                }
                auto granted = cpu_sink_runtime->primary().take_room(host_bytes, device_bytes);
                if (!granted) {
                    LLAMA_LOG_ERROR("%s: no room for more KV cache: %s\n", __func__, granted.error.c_str());
                    return false;
                }
                if (!grow()) {
                    granted.value.cancel();
                    return false;
                }
                granted.value.commit();
                return true;
            });
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides();

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;
        kv_default_pipeline = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // Nothing is cached yet: the first reserve covers one ubatch of positions and
        // grows with the context (decode) or is sized per request (actual-shape prefill).
        reserve_horizon_min = std::max<uint32_t>(1, std::min(cparams.n_ubatch, cparams.n_ctx));
        sched_reserve_n_ctx = reserve_horizon_bucket(1);
        // Where each prompt reserves its own graph (actual-shape prefill), the context starts as a request leaves
        // it (moe_prefill_phase_workspace): the graph for one token, the configured ubatch kept as the prompt graphs'
        // bound. The expert caches then size themselves at load beside the decode graph, and every graph that runs
        // takes its room when it is reserved (reserve_compute_graph), the load's passes and each prompt's alike.
        // Reserved at the configured ubatch (8192 tokens with one pass a prompt), the graph left a Mac's RAM cache
        // 15.5 GB at load instead of 23 GB.
        if (cpu_prefill_actual_shape_enabled) { cparams.n_ubatch = 1; }

        sched_reserve();

        // the layers the GPU holds, once the graph is reserved and before the expert caches take their storage
        hold_dense_layers();

        // The expert caches' storage once the worst-case graph is reserved (the GPU tier's on unified memory, the RAM
        // cache's elsewhere when it can give room back; the sink decides): its page population then leaves every
        // request's path.
        if (cpu_sink_runtime && cpu_sink_runtime->has_cache() && backend_cpu) {
            cpu_sink_runtime->reserve_tier(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu)),
                int(model.hparams.n_expert_used));
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    {
        ggml_backend_sched_ssd_copy_stats now = {};
        ggml_backend_sched_ssd_copy_stats_get(sched.get(), &now);
        const std::string line = dense_stream.end(now);
        if (!line.empty()) {
            LLAMA_LOG_INFO("%s\n", line.c_str());
        }
    }
    // Graph nodes borrow this context's runtime. Complete their work before
    // releasing cache pages, worker threads, and the backend API pointers.
    if (cpu_sink_runtime) {
        if (sched) { synchronize(); }
        cpu_sink_runtime.reset();
    }
    if (!model.hparams.no_alloc) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

// A prompt's graphs hold the backends' memory pools at what the largest of them needs, the decode's reserve after it
// gives back what decode does not need: the expert caches take device memory back only at that boundary
// (ggml_backend_pool_hold, ggml_cuda_pool::reserve). A backend without a pool of its own has nothing to hold.
void llama_context::dense_pool_hold(bool hold) {
    if (!dense_gpu_phase_gate_enabled) {
        return;
    }
    using pool_hold_fn = void (*)(ggml_backend_t, bool);
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto pool_hold = reinterpret_cast<pool_hold_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_pool_hold"));
        if (pool_hold != nullptr) {
            pool_hold(backend.get(), hold);
        }
    }
}

void llama_context::dense_graph_cache_begin_phase(int phase) {
    if (!dense_gpu_phase_gate_enabled) {
        return;
    }

    using graph_cache_begin_phase_fn = void (*)(ggml_backend_t, int);
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto begin_phase = reinterpret_cast<graph_cache_begin_phase_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_graph_cache_begin_phase"));
        if (begin_phase != nullptr) {
            begin_phase(backend.get(), phase);
        }
    }
    dense_gpu_scheduler_graph_phase = phase;
}

void llama_context::dense_graph_cache_end_phase() {
    if ((!dense_gpu_phase_gate_enabled) ||
            dense_gpu_scheduler_graph_phase == 0) {
        return;
    }

    const int phase = dense_gpu_scheduler_graph_phase;
    const bool retain = phase == 2;
    using graph_cache_end_phase_fn = void (*)(ggml_backend_t, int, bool);
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto end_phase = reinterpret_cast<graph_cache_end_phase_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_graph_cache_end_phase"));
        if (end_phase != nullptr) {
            end_phase(backend.get(), phase, retain);
        }
    }
    dense_gpu_scheduler_graph_phase = 0;
}

static uint32_t ssd_cpu_sink_reserve_tokens(const llama_cparams & params, bool decode, uint32_t decode_rows) {
    // A decode graph holds the rows of one decode step: a token, or the most rows a draft verification has had
    // (decode_rows). Reserving the ubatch-sized graph during decode needlessly allocates GPU expert workspace.
    // Keep the configured ubatch intact so the next prefill is unchanged.
    if (decode && params.n_seq_max == 1) {
        return std::min(params.n_ctx, std::max(1u, decode_rows));
    }
    return std::min(params.n_ctx, params.n_ubatch);
}

llama_memory_context_ptr llama_context::memory_init_reserve() {
    if (sched_reserve_n_ctx == 0 || sched_reserve_n_ctx >= cparams.n_ctx) {
        return memory->init_full();
    }
    return memory->init_reserve(sched_reserve_n_ctx);
}

// The KV cache memory of a context of n cells, by buffer type: the memory module built as a model loaded with no_alloc
// builds it, its tensors sized and no memory taken.
static std::map<ggml_backend_buffer_type_t, size_t> llama_memory_size(const llama_model & model,
        const llama_memory_params & params_mem, llama_cparams cparams, uint32_t n, bool * can_grow = nullptr,
        std::map<ggml_backend_dev_t, size_t> * staging = nullptr, bool * can_spill = nullptr) {
    cparams.n_ctx = cparams.n_ctx_seq = n;
    cparams.n_batch = std::min(cparams.n_batch, n);
    cparams.n_ubatch = std::min(cparams.n_ubatch, n);
    auto & hparams = const_cast<llama_hparams &>(model.hparams);
    const bool no_alloc = hparams.no_alloc;
    hparams.no_alloc = true;
    std::map<ggml_backend_buffer_type_t, size_t> sizes;
    try {
        std::unique_ptr<llama_memory_i> memory(model.create_memory(params_mem, cparams));
        // read while no_alloc holds: the sizes come from the tensors, not the placeholder buffers
        if (memory) {
            sizes = memory->memory_breakdown();
        }
        if (can_grow) {
            *can_grow = memory && memory->get_can_grow();
        }
        if (staging && memory) {
            *staging = memory->kv_stage_bytes();
        }
        if (can_spill) {
            *can_spill = memory && memory->can_spill();
        }
    } catch (...) {
        hparams.no_alloc = no_alloc;
        throw;
    }
    hparams.no_alloc = no_alloc;
    return sizes;
}

uint32_t llama_context::fit_context(const llama_memory_params & params_mem, const std::string & spill_directory,
                                    uint32_t & resident_cells) const {
    constexpr uint32_t step = 8192;
    const uint32_t n_train = model.hparams.n_ctx_train;
    if (n_train <= step || !ssd_runtime || !ssd_runtime->host) {
        return 0;
    }
    std::map<ggml_backend_buffer_type_t, size_t> small, large;
    std::map<ggml_backend_dev_t, size_t> staging;
    bool can_grow = false, can_spill = false;
    try {
        small = llama_memory_size(model, params_mem, cparams, step);
        large = llama_memory_size(model, params_mem, cparams, n_train, &can_grow,
                spill_directory.empty() ? nullptr : &staging, &can_spill);
    } catch (const std::exception & error) {
        LLAMA_LOG_WARN("%s: cannot size the KV cache: %s\n", __func__, error.what());
        return 0;
    }
    // The room the expert caches would otherwise take: host memory (with a device's that is the host's) as the host
    // arbiter measures it, and each device's free memory less vram.reserve_mib. A device that shares the host's memory
    // has that limit of its own as well (Metal: the working set it keeps resident).
    const auto measured = ssd_runtime->host->measure(0);
    if (!measured) {
        LLAMA_LOG_WARN("%s: cannot measure host memory: %s\n", __func__, measured.error.c_str());
        return 0;
    }
    const auto * reserve_mib = ssd_runtime->settings.integer("vram.reserve_mib");
    const uint64_t reserve = reserve_mib ? uint64_t(*reserve_mib) << 20 : 0;
    const auto device_room = [reserve](ggml_backend_dev_t dev) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        return ssd::gpu::shares_host_memory(dev) && total == 0 ? HUGE_VAL :
            free > reserve ? double(free - reserve) : 0.0;
    };
    // what each memory holds of a context: fixed bytes and bytes a cell, between the two sizes
    struct term { double fixed = 0, cell = 0, room = 0; };
    term host;
    host.room = double(measured.value.surplus());
    std::map<ggml_backend_dev_t, term> devices;
    for (const auto & [buft, bytes] : large) {
        const double at_small = small.count(buft) ? double(small.at(buft)) : 0.0;
        const double cell = (double(bytes) - at_small) / double(n_train - step);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        const bool device = dev && !ggml_backend_buft_is_host(buft);
        const bool shared = device && ssd::gpu::shares_host_memory(dev);
        std::vector<term *> terms;
        if (!device || shared) {
            terms.push_back(&host);
        }
        if (device) {
            auto inserted = devices.emplace(dev, term{});
            if (inserted.second) {
                inserted.first->second.room = device_room(dev);
            }
            terms.push_back(&inserted.first->second);
        }
        for (term * t : terms) {
            t->fixed += at_small - cell*step;
            t->cell  += cell;
        }
    }
    const auto fits = [&](uint32_t n) {
        const auto holds = [n](const term & t) { return t.fixed + t.cell*n <= t.room; };
        if (!holds(host)) {
            return false;
        }
        for (const auto & device : devices) {
            if (!holds(device.second)) {
                return false;
            }
        }
        return true;
    };
    // A cache that cannot allocate its cells as they are used (a device without growable buffers; a transposed V)
    // holds all of them from the start, taking memory the expert caches would use before any conversation needs it:
    // it holds no more than most conversations reach.
    constexpr uint32_t n_allocated_at_once = 32768;
    uint32_t n = can_grow ? n_train - n_train % step : std::min(n_train - n_train % step, n_allocated_at_once);
    while (n > step && !fits(n)) {
        n -= step;
    }
    if (!can_grow) {
        LLAMA_LOG_INFO("%s: the KV cache allocates every cell at once: at most %u cells\n", __func__, n_allocated_at_once);
    }
    LLAMA_LOG_INFO("%s: %u cells of the trained %u fit: host %.0f + %.4f MiB a cell in %.0f MiB",
            __func__, n, n_train, host.fixed/1048576.0, host.cell/1048576.0, host.room/1048576.0);
    for (const auto & device : devices) {
        LLAMA_LOG_CONT(", %s %.0f + %.4f MiB a cell in %.0f MiB", ggml_backend_dev_name(device.first),
                device.second.fixed/1048576.0, device.second.cell/1048576.0, device.second.room/1048576.0);
    }
    LLAMA_LOG_CONT("\n");
    if (!spill_directory.empty() && !can_spill) {
        // a memory whose cells cannot move to the SSD (DeepSeek-V4.1's compressed caches) keeps the context that fits
        LLAMA_LOG_INFO("%s: this model's KV cache cannot spill to kv.spill_directory; the context fits memory\n", __func__);
    }
    if (!spill_directory.empty() && can_grow && can_spill && fits(n)) {
        const auto path = std::filesystem::u8path(spill_directory);
        std::error_code error;
        const auto disk = std::filesystem::space(path, error);
        if (error || !std::filesystem::is_directory(path, error)) {
            throw std::invalid_argument("kv.spill_directory must be an existing local SSD directory");
        }
        double small_bytes = 0;
        double large_bytes = 0;
        for (const auto & [buft, bytes] : large) {
            large_bytes += bytes;
            if (small.count(buft)) { small_bytes += small.at(buft); }
        }
        // The layer staging only exists after the resident buffers are released: leave its room before admitting a
        // context, with a token's row of the mask over every cell (decode's). A prompt's ubatch, and with it the rows of
        // its mask, is sized to the room its graph finds (prefill_refit), as without a spill; budgeting the configured
        // ubatch here (a whole context in one pass) would admit no spill at all.
        const auto spill_fits = [&](uint32_t logical) {
            const double mask = double(logical)*sizeof(float);
            double host_scratch = mask;
            for (const auto & [dev, bytes] : staging) {
                const double layer = double(bytes)*logical/n_train;
                if (layer + mask > device_room(dev)) { return false; }
                if (ssd::gpu::shares_host_memory(dev)) { host_scratch += layer + mask; }
            }
            const double backing = small_bytes + (large_bytes - small_bytes)*(logical - step)/(n_train - step);
            return host_scratch <= host.room && backing <= double(disk.available);
        };
        uint32_t logical = std::min(cparams.n_ctx, n_train);
        while (logical > n && !spill_fits(logical)) {
            logical = logical > step ? logical - step : 0;
        }
        if (logical > n) {
            resident_cells = n;
            LLAMA_LOG_INFO("%s: %u logical cells, %u resident cells before SSD KV spill\n", __func__, logical, n);
            return logical;
        }
    }
    return n;
}

void llama_context::hold_dense_layers() {
    llama_dense_homes * homes = model.dense_homes();
    if (!homes || homes->empty() || !homes->next_bytes() || !ssd_runtime || !ssd_runtime->services.gpu_transport) {
        return;
    }
    // what the GPU keeps free beside them: the settings' reserve, the ring the streamed matrices land in, and the
    // backend's work memory for a product of the largest matrix (a copy of it at 16 bits where it runs through BLAS);
    // the ring now is part of what is free for them
    const size_t keep = ssd_runtime->services.gpu_reserve_bytes +
        ssd::stream::runtime::ring_bytes_for(homes->largest()) + homes->largest_f16();
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(homes->device(), &free, &total);
    free += ssd_runtime->stream.ring_bytes();
    if (free < keep || free - keep < homes->next_bytes()) {
        return;
    }
    if (sched) { ggml_backend_sched_synchronize(sched.get()); }
    // the ring was cut for every matrix streamed: a new one for those that still stream
    ssd_runtime->stream.release_ring();
    ggml_backend_dev_memory(homes->device(), &free, &total);
    const size_t pinned_before = homes->pinned_bytes();
    const size_t held = homes->hold(free > keep ? free - keep : 0);
    if (homes->pinned_bytes() != pinned_before && ssd_runtime->host) {
        (void) ssd_runtime->host->note_known_memory_change(); // the held layers' pinned copies went
    }
    pin_dense_layers();
    LLAMA_LOG_INFO("%s: %s holds %.2f GiB of the layers' matrices, %.2f GiB stream (%.2f GiB of them pinned; "
            "%.2f GiB free, %.2f GiB kept)\n", __func__, ggml_backend_dev_name(homes->device()),
            homes->held_bytes() / 1073741824.0, homes->streamed_bytes() / 1073741824.0,
            homes->pinned_bytes() / 1073741824.0, free / 1073741824.0, keep / 1073741824.0);
    // the graph reserved before read the matrices in host memory and placed their copies in the ring just freed
    if (gf_res_prev) { gf_res_prev->reset(); }
    sched_need_reserve = true;
    sched_reserve();
}

bool llama_context::give_dense_layers(size_t bytes) {
    llama_dense_homes * homes = model.dense_homes();
    if (!homes || homes->held_bytes() == 0 || !ssd_runtime) {
        return false;
    }
    // the work queued reads the layers given back; the ring takes its full size once a layer streams
    if (sched) { ggml_backend_sched_synchronize(sched.get()); }
    const uint64_t ring = ssd::stream::runtime::ring_bytes_for(homes->largest());
    const uint64_t ring_now = ssd_runtime->stream.ring_bytes();
    const size_t given = homes->give_back(bytes + size_t(ring > ring_now ? ring - ring_now : 0));
    if (!given) {
        return false;
    }
    pin_dense_layers();
    LLAMA_LOG_INFO("%s: %s gave back %.2f GiB of the layers' matrices for %.2f MiB: %.2f GiB held, %.2f GiB stream "
            "(%.2f GiB of them pinned)\n", __func__, ggml_backend_dev_name(homes->device()), given / 1073741824.0,
            bytes / 1048576.0, homes->held_bytes() / 1073741824.0, homes->streamed_bytes() / 1073741824.0,
            homes->pinned_bytes() / 1073741824.0);
    // the graphs split before read the given-back matrices in the device
    if (gf_res_prev) { gf_res_prev->reset(); }
    sched_need_reserve = true;
    return true;
}

void llama_context::pin_dense_layers() {
    llama_dense_homes * homes = model.dense_homes();
    if (!homes || !ssd_runtime || !ssd_runtime->host || !ssd_runtime->services.gpu_transport) {
        return;
    }
    size_t pinned = 0;
    // a pinned copy grows as a cache does (a layer without one streams from the drive): within the host budget less
    // its headroom, the expert caches giving room for it
    for (size_t bytes = homes->next_pin_bytes(); bytes; bytes = homes->next_pin_bytes()) {
        auto ticket = ssd_runtime->host->take(bytes, 0, ssd::host::requester::ram_cache);
        if (!ticket) {
            break;
        }
        if (!homes->pin_next()) {
            ticket.value.cancel();
            break;
        }
        ticket.value.commit();
        pinned += bytes;
    }
    // the graphs split before stream the matrices from where they were
    if (pinned && gf_res_prev) {
        gf_res_prev->reset();
    }
}

uint32_t llama_context::memory_n_pos() const {
    if (!memory) {
        return 0;
    }
    llama_pos pos_max = -1;
    for (llama_seq_id s = 0; s < (llama_seq_id) cparams.n_seq_max; ++s) {
        pos_max = std::max(pos_max, memory->seq_pos_max(s));
    }
    return (uint32_t) (pos_max + 1);
}

uint32_t llama_context::reserve_horizon_bucket(uint32_t n_pos) const {
    if (!reserve_horizon_enabled) {
        return 0;
    }
    uint64_t horizon = std::max<uint32_t>(1, reserve_horizon_min);
    while (horizon < n_pos && horizon < cparams.n_ctx) {
        horizon *= 2;
    }
    return horizon >= cparams.n_ctx ? 0 : (uint32_t) horizon;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = ssd_cpu_sink_reserve_tokens(cparams,
        cpu_sink_enabled && cpu_sink_decode_active, cpu_sink_decode_rows);
    if (n_tokens < std::min(cparams.n_ctx, cparams.n_ubatch)) {
        LLAMA_LOG_INFO("[ssd_cpu_sink_decode_reserve] tokens=%u configured_ubatch=%u\n",
            n_tokens, cparams.n_ubatch);
    }

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    make_scheduler(max_nodes);

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory_init_reserve();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
        memory_generation_reserved = memory->get_generation();
        if (reserve_horizon_enabled) {
            LLAMA_LOG_INFO("[reserve_horizon] n_ctx_reserve=%u n_ctx=%u n_tokens=%u\n",
                sched_reserve_n_ctx ? sched_reserve_n_ctx : cparams.n_ctx, cparams.n_ctx, n_tokens);
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // resolve automatic Flash Attention use
    if (cparams.auto_fa) {
        auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
        if (!gf) {
            throw std::runtime_error("failed to reserve graph for Flash Attention check");
        }

        const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FATTN) + 1;
        bool fa_device_mismatch = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * n = ggml_graph_node(gf, i);
            if (n->op != GGML_OP_FLASH_ATTN_EXT) {
                continue;
            }
            ggml_backend_dev_t device_fa = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

            // TODO: instead of the tensor names, use a map to keep track of which (FA) tensors belong to which layer
            GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FATTN "-", prefix_len) == 0);
            const int il = std::stoi(n->name + prefix_len);
            ggml_backend_dev_t device_kv = model.dev_layer(il);
            if (device_fa != device_kv) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the Flash Attention tensor "
                        "is assigned to device %s (usually due to missing support)\n",
                        __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_fa));
                // FIXME: fa_device_mismatch logic is wrong for --no-kv-offload, but this is broken anyways
                fa_device_mismatch = true;
                break;
            }
        }

        if (fa_device_mismatch) {
            cparams.flash_attn = false;
            LLAMA_LOG_WARN("%s: Flash Attention was auto, set to disabled\n", __func__);
        } else {
            cparams.flash_attn = true;
            LLAMA_LOG_INFO("%s: Flash Attention was auto, set to enabled\n", __func__);
        }

        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", __func__);

        if (model.arch == LLM_ARCH_DEEPSEEK41) {
            cparams.fused_gdn_ar = false;
            cparams.fused_gdn_ch = false;
        }

        if (cparams.fused_gdn_ar) {
            auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error("failed to reserve graph for fused Gated Delta Net check (autoregressive)");
            }

            const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FGDN_AR) + 1;
            bool gdn_device_mismatch = false;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                ggml_tensor * n = ggml_graph_node(gf, i);
                if (n->op != GGML_OP_GATED_DELTA_NET) {
                    continue;
                }
                ggml_backend_dev_t device_gdn = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

                GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FGDN_AR "-", prefix_len) == 0);
                const int il = std::stoi(n->name + prefix_len);
                ggml_backend_dev_t device_kv = model.dev_layer(il);
                if (device_gdn != device_kv) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the fused Gated Delta Net tensor "
                            "is assigned to device %s (usually due to missing support)\n",
                            __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_gdn));
                    gdn_device_mismatch = true;
                    break;
                }
            }

            if (gdn_device_mismatch) {
                cparams.fused_gdn_ar = false;
                LLAMA_LOG_WARN("%s: fused Gated Delta Net (autoregressive) not supported, set to disabled\n", __func__);
            } else {
                LLAMA_LOG_INFO("%s: fused Gated Delta Net (autoregressive) enabled\n", __func__);
            }
        }

        if (cparams.fused_gdn_ch) {
            // more than one token in the batch per sequence in order to take the chunked path
            // note: n_outputs must match n_tokens for embedding models with mean/rank pooling,
            // because build_pooling creates inp_mean with shape [n_tokens, n_seqs] and multiplies
            // it with t_embd which is reduced to [n_outputs, ...] via out_ids. if n_outputs != n_tokens,
            // the ggml_mul_mat assertion fails. this matches the pp reservation below (line ~553).
            const uint32_t n_tokens_ch = 16*n_seqs;
            auto * gf = graph_reserve(n_tokens_ch, n_seqs, n_tokens_ch, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error("failed to reserve graph for fused Gated Delta Net check (chunked)");
            }

            const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FGDN_CH) + 1;
            bool gdn_device_mismatch = false;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                ggml_tensor * n = ggml_graph_node(gf, i);
                if (n->op != GGML_OP_GATED_DELTA_NET) {
                    continue;
                }
                ggml_backend_dev_t device_gdn = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

                GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FGDN_CH "-", prefix_len) == 0);
                const int il = std::stoi(n->name + prefix_len);
                ggml_backend_dev_t device_kv = model.dev_layer(il);
                if (device_gdn != device_kv) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the fused Gated Delta Net tensor "
                            "is assigned to device %s (usually due to missing support)\n",
                            __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_gdn));
                    gdn_device_mismatch = true;
                    break;
                }
            }

            if (gdn_device_mismatch) {
                cparams.fused_gdn_ch = false;
                LLAMA_LOG_WARN("%s: fused Gated Delta Net (chunked) not supported, set to disabled\n", __func__);
            } else {
                LLAMA_LOG_INFO("%s: fused Gated Delta Net (chunked) enabled\n", __func__);
            }
        }

        cparams.auto_fgdn = false;
    }

    // A sampled prompt normally needs one output per sequence. Requests that
    // emit more outputs grow this reserve before building their next ubatch.
    // Pooled embeddings need all token outputs for their reduction graph.
    const uint32_t n_outputs_pp = cpu_prefill_output_sizing_enabled && !cparams.embeddings ?
        std::min(n_tokens, std::max({n_seqs, sched_reserve_n_outputs,
            cpu_sink_enabled && cpu_sink_decode_active ? cpu_sink_decode_rows : 0u})) : n_tokens;
    if (cpu_prefill_output_sizing_enabled) {
        LLAMA_LOG_INFO("[prefill_reserve_outputs] n_tokens=%u n_outputs=%u\n", n_tokens, n_outputs_pp);
    }

    // reserve worst-case graph
    int n_splits_pp = -1;
    int n_nodes_pp  = -1;

    int n_splits_tg = -1;
    int n_nodes_tg  = -1;

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
    if (ssd_runtime) { ssd_runtime->stream.attach(sched.get()); }
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp  = ggml_graph_n_nodes(gf);
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg  = ggml_graph_n_nodes(gf);
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: not sure if the following graph would be worst case for multi-stream KV caches:
        //
        // auto * gf = graph_reserve(n_tokens, 1, n_tokens, mctx.get());
        //
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }
    if (cpu_prefill_output_sizing_enabled) {
        sched_reserve_n_outputs = n_outputs_pp;
    }

    if (n_nodes_pp == n_nodes_tg) {
        LLAMA_LOG_INFO("%s: graph nodes  = %d\n", __func__, n_nodes_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph nodes  = %d (with bs=%d), %d (with bs=1)\n", __func__, n_nodes_pp, n_tokens, n_nodes_tg);
    }

    if (n_splits_pp == n_splits_tg) {
        LLAMA_LOG_INFO("%s: graph splits = %d\n", __func__, n_splits_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph splits = %d (with bs=%d), %d (with bs=1)\n", __func__, n_splits_pp, n_tokens, n_splits_tg);
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));

    dense_graph_cache_begin_phase(dense_gpu_prefill_phase_active ? 1 : 2);
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    const bool graph_profile = ssd_runtime && ssd_runtime->diagnostics.profile_enabled();
    const int  queued_tokens = n_queued_tokens;
    const int64_t t_sync_start_us = graph_profile ? ggml_time_us() : 0;
    ggml_backend_sched_synchronize(sched.get());
    if (graph_profile) {
        const auto published = ssd_runtime->diagnostics.graph(false,
            uint64_t(ggml_time_us() - t_sync_start_us), uint32_t(std::max(0, queued_tokens)), GGML_STATUS_SUCCESS);
        if (!published) { LLAMA_LOG_ERROR("%s: context telemetry failed: %s\n", __func__, published.error.c_str()); }
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

bool llama_context::host_reserve(size_t bytes) {
    return !cpu_sink_runtime || cpu_sink_runtime->primary().make_room(bytes);
}

ssd::result<ssd::host::allocation_ticket> llama_context::host_take(size_t bytes) {
    if (!cpu_sink_runtime) { return {}; }
    return cpu_sink_runtime->primary().take_room(bytes);
}

void llama_context::host_note_memory_change() noexcept {
    if (ssd_runtime && ssd_runtime->host) {
        (void) ssd_runtime->host->note_known_memory_change();
    }
}

bool llama_context::moe_prefill_phase_workspace(bool active, uint32_t requested_tokens, uint32_t prefill_tokens) {
    const int64_t transition_start_us = ggml_time_us();
    auto complete_vram_phase = [&](bool decode) {
        return !cpu_sink_runtime || !cpu_sink_runtime->primary().vram_budget || cpu_sink_runtime->phase_complete(decode);
    };
    // One line per request phase with the copies of the streamed weights: a request's start ends the
    // previous phase and begins its prefill, the prefill's end begins its decode, the request's end ends that
    {
        ggml_backend_sched_ssd_copy_stats now = {};
        ggml_backend_sched_ssd_copy_stats_get(sched.get(), &now);
        const bool decode_begins = !active && dense_stream.phase != nullptr &&
            std::strcmp(dense_stream.phase, "prefill") == 0;
        if (active || dense_stream.phase != nullptr) {
            const std::string line = dense_stream.end(now);
            if (!line.empty()) {
                LLAMA_LOG_INFO("%s\n", line.c_str());
            }
            dense_stream.phase = nullptr;
        }
        if (active || decode_begins) {
            dense_stream.begin(active ? "prefill" : "decode", now);
        }
    }
    // A prompt's graphs, its later batches' too, hold the memory pools; the decode reserve below gives back the rest.
    // From that reserve on the pools hold again: decode's steps differ in rows (a token, a draft's verification), and
    // a pool given back to a one-row step is memory the VRAM tier grows into before the next longer step needs it.
    dense_pool_hold(active);
    const auto decode_reserved = [&](bool ok) {
        if (!active) { dense_pool_hold(true); }
        return ok;
    };
    // This is the explicit request prefill boundary, including single-token
    // prompts. Release before every early return or prefill workspace reserve.
    if (active && cpu_sink_runtime) {
        if (sched) { synchronize(); }
        cpu_sink_runtime->begin_request();
        cpu_sink_cache_batch_decode = false;
    }
    // The prompt's cells come before its graph is reserved, while the expert caches can give room for both (a discrete
    // GPU's tier gives blocks back only until that reserve completes); the cells past them, which hold nothing (the
    // request starts a shorter conversation), go back to the expert caches.
    if (active && memory) {
        if (sched) { synchronize(); }
        const uint32_t generation = memory->get_generation();
        const bool fitted = memory->fit_cells(prefill_tokens);
        if (memory->get_generation() != generation) {
            host_note_memory_change();
        }
        if (!fitted) {
            LLAMA_LOG_ERROR("%s: no memory for the KV cache of %u more tokens\n", __func__, prefill_tokens);
            return false;
        }
        // the cells past the prompt gave their memory back: the GPU holds again the layers it has room for
        hold_dense_layers();
    }
    // Graphs reserved before were sized for the cache's old cells. A prompt's own graph is reserved from the cache as it
    // is now (actual-shape prefill), and the decode graph again as the prompt ends; otherwise decode() reserves them.
    if (active && memory && cpu_prefill_actual_shape_enabled) {
        memory_generation_reserved = memory->get_generation();
    }
    const bool graph_phase_gate_enabled = dense_gpu_phase_gate_enabled;
    const bool cpu_sink_phase_changed = cpu_sink_enabled &&
        cpu_sink_decode_active != !active;
    const bool phase_changed = cpu_sink_phase_changed || (graph_phase_gate_enabled &&
        dense_gpu_prefill_phase_active != active);
    if (graph_phase_gate_enabled) {
        dense_gpu_prefill_phase_active = active;
    }
    if (cpu_sink_enabled) {
        cpu_sink_decode_active = !active;
        if (cpu_sink_phase_changed) {
            LLAMA_LOG_INFO("[ssd_cpu_sink_phase] decode_active=%d\n", cpu_sink_decode_active ? 1 : 0);
        }
    }

    // A prefill graph covers the whole prompt it was sized for; the single-token
    // decode graph covers what the prefill left in memory and grows in decode().
    const uint32_t prefill_horizon = !reserve_horizon_enabled ? 0 :
        requested_tokens ? (GGML_PAD(requested_tokens, 256u) < cparams.n_ctx ? GGML_PAD(requested_tokens, 256u) : 0) :
        reserve_horizon_bucket(memory_n_pos() + reserve_horizon_min);
    auto reserve_ubatch = [&](uint32_t ubatch) {
        return reserve_graph_ubatch(ubatch, active && ubatch > 1 ? prefill_horizon :
            reserve_horizon_bucket(memory_n_pos() + 1));
    };

    if (cpu_prefill_actual_shape_enabled) {
        if (active) {
            if (cpu_prefill_actual_shape_active) {
                // A later batch of the prompt (the server reports the start of each): its first ubatch may need a
                // graph of another shape, reserved as the prompt's first was, so the tier's prefill phase completes
                // once that graph has its memory (process_ubatch), its reclaimer armed for the reserve.
                cpu_prefill_reserve_pending = true;
                return true;
            }
            const uint64_t requested = prefill_tokens ? prefill_tokens : cpu_prefill_configured_ubatch;
            const uint64_t rounded = ((requested + cpu_prefill_graph_granularity - 1) /
                cpu_prefill_graph_granularity) * cpu_prefill_graph_granularity;
            const uint32_t target = std::max<uint32_t>(1, std::min<uint64_t>(
                cpu_prefill_configured_ubatch, rounded));
            // The prompt's own graph is reserved once, by its first ubatch (process_ubatch): the graph built from the
            // prompt, after its input rows' reads are issued (llm_graph_input_i::prefetch). Until then the context
            // keeps the decode graph's scheduler. A graph that does not fit takes a smaller ubatch there, the batch
            // split again (prefill_refit).
            cparams.n_ubatch = target;
            sched_reserve_n_ctx = prefill_horizon;
            cpu_prefill_horizon = prefill_horizon;
            cpu_prefill_requested_tokens = prefill_tokens;
            // The scheduler holds the prompt's graph: where the decode graph's one holds fewer nodes than a graph of
            // the prompt's size may have (graph_max_nodes), a scheduler of that capacity, still unreserved.
            const size_t prompt_nodes = graph_max_nodes(target);
            if (!sched || sched_max_nodes < prompt_nodes) {
                drop_scheduler();
                make_scheduler(prompt_nodes);
                sched_need_reserve = false;
            } else {
                synchronize();
                dense_graph_cache_end_phase();
            }
            dense_graph_cache_begin_phase(1);
            cpu_prefill_actual_shape_active = true;
            cpu_prefill_selected_ubatch = target;
            cpu_prefill_reserve_pending = true;
            if (ssd_runtime && !ssd_runtime->diagnostics.prefill_graph(
                    prefill_tokens, cpu_prefill_configured_ubatch, target)) { return false; }
            LLAMA_LOG_INFO(
                "[ssd_cpu_prefill_graph] event=activate requested_tokens=%u selected_ubatch=%u "
                "configured_max=%u granularity=%u transition_ms=%.3f\n",
                prefill_tokens, target, cpu_prefill_configured_ubatch,
                cpu_prefill_graph_granularity,
                (ggml_time_us() - transition_start_us) / 1000.0);
            // the VRAM tier's prefill phase completes once the graph is reserved: completing it disarms the
            // reclaimer that gives the graph its device memory
            return true;
        }

        if (!cpu_prefill_actual_shape_active) {
            const bool reserved = !phase_changed || reserve_ubatch(1);
            const bool vram_complete = complete_vram_phase(reserved);
            return decode_reserved(reserved && vram_complete);
        }
        const uint32_t released = cpu_prefill_selected_ubatch;
        const bool graph_restored = reserve_ubatch(1);
        cpu_prefill_actual_shape_active = false;
        cpu_prefill_reserve_pending = false;
        cpu_prefill_selected_ubatch = 0;
        const bool vram_complete = complete_vram_phase(graph_restored);
        LLAMA_LOG_INFO(
            "[ssd_cpu_prefill_graph] event=release selected_ubatch=%u decode_graph_restored=%d "
            "transition_ms=%.3f\n",
            released, graph_restored ? 1 : 0,
            (ggml_time_us() - transition_start_us) / 1000.0);
        return decode_reserved(graph_restored && vram_complete);
    }

    const bool reserved = !phase_changed || reserve_ubatch(cparams.n_ubatch);
    const bool vram_complete = complete_vram_phase(reserved && !active);
    return decode_reserved(reserved && vram_complete);
}

void llama_context::make_scheduler(size_t max_nodes) {
    gf_res_prev.reset(new llm_graph_result(max_nodes));
    gf_res_reserve.reset(new llm_graph_result(max_nodes));

    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    if (ssd_runtime) { ssd_runtime->stream.attach(sched.get()); }
    sched_max_nodes = max_nodes;
}

void llama_context::drop_scheduler() {
    if (sched) {
        synchronize();
        dense_graph_cache_end_phase();
    }
    gf_res_prev.reset();
    gf_res_reserve.reset();
    sched.reset();
    sched_need_reserve = true;
}

bool llama_context::reserve_graph_ubatch(uint32_t ubatch, uint32_t horizon) {
    cparams.n_ubatch = ubatch;
    drop_scheduler();
    if (cpu_prefill_output_sizing_enabled) {
        sched_reserve_n_outputs = cparams.n_seq_max;
    }
    sched_reserve_n_ctx = horizon;
    try {
        sched_reserve();
        return true;
    } catch (const std::exception &err) {
        LLAMA_LOG_ERROR("%s: graph reserve failed for ubatch=%u: %s\n", __func__, ubatch, err.what());
    } catch (...) {
        LLAMA_LOG_ERROR("%s: graph reserve failed for ubatch=%u with unknown error\n", __func__, ubatch);
    }
    drop_scheduler();
    return false;
}

// The prompt's first ubatch could not reserve its graph: the largest smaller ubatch whose stand-in graph fits
// (llama_prefill_ubatch_search below the size that failed), the batch to be split again with it. Every pass of a smaller
// ubatch reads its layers' experts again. Each failure lowers the bound, so a prompt ends in a graph that fits or none.
bool llama_context::prefill_refit() {
    if (!cpu_prefill_actual_shape_active || !cpu_prefill_reserve_pending || cparams.n_ubatch <= 1) { return false; }
    const int64_t start_us = ggml_time_us();
    const uint32_t failed = cparams.n_ubatch;
    const uint32_t fallback = llama_prefill_ubatch_search(failed, cpu_prefill_graph_granularity, [&](uint32_t ubatch) {
        return ubatch < failed && reserve_graph_ubatch(ubatch, ubatch > 1 ? cpu_prefill_horizon :
            reserve_horizon_bucket(memory_n_pos() + 1));
    });
    if (!fallback) {
        LLAMA_LOG_ERROR("[ssd_cpu_prefill_graph] event=activate_failed requested_tokens=%u target_ubatch=%u "
            "transition_ms=%.3f\n", cpu_prefill_requested_tokens, failed, (ggml_time_us() - start_us) / 1000.0);
        return false;
    }
    cparams.n_ubatch = fallback;
    cpu_prefill_selected_ubatch = fallback;
    if (ssd_runtime && !ssd_runtime->diagnostics.prefill_graph(cpu_prefill_requested_tokens, 0, fallback)) { return false; }
    LLAMA_LOG_WARN("[ssd_cpu_prefill_graph] event=fallback requested_tokens=%u target_ubatch=%u selected_ubatch=%u "
        "transition_ms=%.3f\n", cpu_prefill_requested_tokens, failed, fallback, (ggml_time_us() - start_us) / 1000.0);
    return true;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        gf_res_prev->reset();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory_init_reserve();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = ssd_cpu_sink_reserve_tokens(cparams,
            cpu_sink_enabled && cpu_sink_decode_active, cpu_sink_decode_rows);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_tokens, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    if (ssd_runtime && !ssd_runtime->diagnostics.good()) {
        LLAMA_LOG_ERROR("%s: context telemetry previously failed\n", __func__);
        return nullptr;
    }

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        float * result = logits.data + j*model.vocab.n_tokens();
        if (ssd_runtime) {
            const auto published = ssd_runtime->diagnostics.logits(result, model.vocab.n_tokens(), i);
            if (!published) {
                LLAMA_LOG_ERROR("%s: context telemetry failed: %s\n", __func__, published.error.c_str());
                return nullptr;
            }
        }
        return result;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();
    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (!embd_nextn.has_data()) {
            throw std::runtime_error("no nextn embeddings");
        }
        const int64_t row = cparams.embeddings_nextn_masked ? output_resolve_row(i) :
            (i < 0 ? (int64_t) n_outputs + i : i);
        if (row < 0 || (size_t) row * model.hparams.n_embd_h() >= embd_nextn.size) {
            throw std::runtime_error("nextn embedding index out of range");
        }
        return embd_nextn.data + row * model.hparams.n_embd_h();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
        return nullptr;
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());
    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cpu_prefill_output_sizing_enabled && cparams.embeddings != value) {
        if (sched) {
            synchronize();
            dense_graph_cache_end_phase();
        }
        gf_res_prev.reset();
        gf_res_reserve.reset();
        sched.reset();
        sched_need_reserve = true;
        if (!value) {
            sched_reserve_n_outputs = cparams.n_seq_max;
        }
    }
    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;
    sched_need_reserve = true;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %u, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid < cparams.embeddings_layer_inp.size());
    cparams.embeddings_layer_inp[lid] = enable;
    sched_need_reserve = true;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    sched_need_reserve = true;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // A warmup routes every token to every expert, to page the weights in. The SSD sink reads the experts a pass
    // routes to from the drive and keeps them in its own caches: there a warmup is an ordinary pass.
    value = value && !cpu_sink_enabled;
    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    struct precompute_guard {
        ggml_backend_sched_t sched;
        llama_memory_context_i * memory;
        ~precompute_guard() {
            if (memory && !memory->precompute_submitted()) {
                // Input uploads and the preceding pipelined ubatch may still
                // borrow this metadata. Only failure paths add this fence.
                ggml_backend_sched_synchronize(sched);
                (void) memory->cancel_precompute();
            }
        }
    } memory_guard{sched.get(), mctx};
    if (mctx && !mctx->apply_precompute()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    ggml_backend_sched_ssd_set_dense_decode(
        sched.get(),
        !dense_gpu_phase_gate_enabled ||
            (!dense_gpu_prefill_phase_active && ubatch.n_seq_tokens == 1));

    auto * res = gf_res_prev.get();
    auto * gf  = res->get_gf();
    // a sequence that advances by more than one token: a prompt pass (a simple split counts each token a sequence
    // set, n_seqs, so the distinct sequences decide)
    const bool prompt_pass = ubatch.n_tokens > ubatch.n_seqs_unq && !cpu_sink_decode_active;

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);
    if (dense_stream.phase != nullptr) {
        dense_stream.add(ubatch.n_tokens);
    }
    if (!graph_reuse_disable && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);
        res->prefetch_inputs(&ubatch);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
    } else {
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        // The managed scheduler cannot grow implicitly. Reserve the real graph
        // under the same admission path used for worst-case load-time graphs.
        // The input rows' reads go out once the graph has its room and before its buffers are allocated: the rows
        // land in room the caches gave back, and the reads overlap the allocation.
        const auto prefetch = [&]() { res->prefetch_inputs(&ubatch); };
        bool allocated = false;
        if (cpu_sink_runtime) {
            allocated = reserve_compute_graph(gf, prompt_pass, prefetch,
                    prompt_pass && cpu_prefill_reserve_pending ? ubatch.n_tokens : 0) &&
                ggml_backend_sched_alloc_prepared(sched.get(), gf);
        } else {
            prefetch();
            allocated = ggml_backend_sched_alloc_graph(sched.get(), gf);
        }
        if (!allocated) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // A refused graph is still parameterized but has no valid storage.
            // Drain before dropping metadata and prevent same-shape reuse on a
            // later request after resource pressure has been relieved.
            ggml_backend_sched_synchronize(sched.get());
            ggml_backend_sched_reset(sched.get());
            res->reset();
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
    }
    if (prompt_pass && cpu_prefill_reserve_pending) {
        // the prompt pass's graph has its memory (reserved above, or the previous graph's): the VRAM tier's prefill
        // phase completes, and its reclaimer is disarmed
        cpu_prefill_reserve_pending = false;
        if (cpu_sink_runtime && !cpu_sink_runtime->phase_complete(false)) {
            LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after the prefill graph's reserve\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    // Phase/token tracking is also required by a VRAM-only tier and by
    // zero-cache profiling. The runtime skips this when all are disabled.
    if (cpu_sink_cache_batch_decode && cpu_sink_runtime) {
        // One begin per decode ubatch, on new and reused graphs: a token, or the rows a draft verification adds to
        // one sequence, named by its first position. Rows of several sequences decode without the caches' sequence.
        ggml_backend_sched_synchronize(sched.get());
        const bool cache_decode = cpu_sink_cache_batch_decode &&
            (gtype == LLM_GRAPH_TYPE_DECODER || gtype == LLM_GRAPH_TYPE_DECODER_MTP) &&
            (!res->cpu_sink_nodes.empty() || !res->metal_resolve_nodes.empty()) &&
            ubatch.n_seqs_unq == 1 && ubatch.n_seq_id[0] == 1 && ubatch.pos[0] >= 0;
        auto * registry = backend_cpu ? ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu)) : nullptr;
        cpu_sink_runtime->begin(registry, cache_decode ? static_cast<uint64_t>(ubatch.pos[0]) : 0,
            cache_decode, cache_decode ? ubatch.seq_id[0][0] : 0);
    }
    // a decode ubatch of several rows runs on the decode pool, the threads the sink's decode is sized for
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1 && !cpu_sink_decode_active, mctx);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        discard_failed_graph();
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch & batch_inp) {
    GGML_ASSERT((!batch_inp.token && batch_inp.embd) || (batch_inp.token && !batch_inp.embd)); // NOLINT

    cpu_sink_cache_batch_decode = false;
    if (cpu_sink_runtime) {
        if (sched) { synchronize(); }
        cpu_sink_runtime->begin(nullptr, 0, false);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    const int64_t n_embd  = hparams.n_embd_inp_enc();
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always pass the full sequence starting from pos = 0
    if (!balloc->init(batch_inp, model.vocab, nullptr, n_embd, cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const llm_graph_result * res = nullptr;
    try {
        res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);
    } catch (...) {
        cparams.causal_attn = causal_attn_org;
        throw;
    }

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits = res->get_logits();
    auto * t_embd = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    if (embd_nextn.data && t_h_nextn) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);
        GGML_ASSERT((size_t) n_tokens * hparams.n_embd <= embd_nextn.size);
        ggml_backend_tensor_get_async(
            backend_h, t_h_nextn, embd_nextn.data, 0,
            (size_t) n_tokens * hparams.n_embd * sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

static std::map<llama_seq_id, uint32_t> build_seq_to_output_row(const llama_ubatch & ubatch, uint32_t row_offset) {
    std::map<llama_seq_id, uint32_t> seq_to_row;
    // how many output tokens we have seen so far for this ubatch.
    uint32_t local = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        // skip tokens that are not output.
        if (!ubatch.output[i]) {
            continue;
        }

        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        // row_offset is the number of output tokens before this ubatch.
        seq_to_row[seq_id] = row_offset + local;
        ++local;
    }
    return seq_to_row;
}

static void copy_tensor_async_ints(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & sampled,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!sampled.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < sampled.size);

        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampled tokens tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        ggml_backend_tensor_get_async(backend, tensor, sampled.data + row, 0, sizeof(sampled.data[row]));
    }
}

static void copy_tensor_async_floats(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<float> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "logits/probs tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        float * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of logits/probabilities that were written for this row.
        counts[row] = ggml_nelements(tensor);
    }
}

static void copy_tensor_async_candidates(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "candidates tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        llama_token * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of candidates that were written.
        counts[row] = ggml_nelements(tensor);
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch & batch_inp) {
    GGML_ASSERT((!batch_inp.token && batch_inp.embd) || (batch_inp.token && !batch_inp.embd)); // NOLINT

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();
    const int64_t n_embd  = hparams.n_embd_inp();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    if (has_samplers && batch_inp.logits) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (batch_inp.logits[i] == 0) {
                continue;
            }

            const int ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;

            for (int32_t s = 0; s < ns; ++s) {
                const llama_seq_id seq_id = batch_inp.seq_id ? batch_inp.seq_id[i][s] : 0;

                seq_output_count[seq_id]++;
                if (seq_output_count[seq_id] > 1) {
                    LLAMA_LOG_ERROR("%s: backend sampling requires at most one output token per sequence (seq_id %d had %d)\n",
                            __func__, seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    // an MTP draft step's rows enter the MTP head's cache alone
    llama_memory_i * mem_batch = mtp_draft ? memory->get_mem_mtp() : memory.get();
    if (!mem_batch) {
        LLAMA_LOG_ERROR("%s: the model has no MTP head memory\n", __func__);
        return -1;
    }

    if (!balloc->init(batch_inp, vocab, mem_batch, n_embd, n_seq_max, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // Every batch between a prompt and the next request decodes: one token, or a token and the draft it verifies.
    cpu_sink_cache_batch_decode = cpu_sink_enabled && cpu_sink_decode_active;
    // A decode step of more rows than the decode graph's reserve holds (a longer draft than before) grows that reserve
    // the way a decode step that outgrows it does, the VRAM tier giving blocks back for it: from then on steps of one
    // row and of these rows alike fit what the reserve holds, and no step's graph needs device memory mid-decode.
    if (cpu_sink_cache_batch_decode && cpu_prefill_actual_shape_enabled && cparams.n_seq_max == 1 &&
            n_tokens_all > cpu_sink_decode_rows) {
        LLAMA_LOG_INFO("[ssd_cpu_sink_decode_reserve] event=grow rows_from=%u rows_to=%u\n", cpu_sink_decode_rows,
            n_tokens_all);
        cpu_sink_decode_rows = n_tokens_all;
        drop_scheduler();
    }
    const bool cpu_sink_non_decode_phase = !cpu_sink_cache_batch_decode && cpu_sink_runtime &&
        cpu_sink_runtime->has_cache();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();
    output_swaps.clear();

    // the KV cache's cells for n_cells more tokens, when given, come first: the graphs reserved next read them
    bool cells_refused = false;
    auto reserve_with_tier = [&](bool tier_phase, bool decode_phase, uint32_t n_cells = 0) {
        if (tier_phase) {
            if (sched) { synchronize(); }
            cpu_sink_runtime->begin(nullptr, 0, false);
        }
        if (n_cells && !memory->reserve_cells(n_cells)) {
            cells_refused = true;
        }
        sched_reserve();
        // a prefill whose graph is not reserved yet completes the tier's phase with that reserve (process_ubatch)
        return !tier_phase || cpu_prefill_reserve_pending || cpu_sink_runtime->phase_complete(decode_phase);
    };

    bool reserve_grown = false;
    if (sched_reserve_n_ctx != 0) {
        // the reserved graph covers sched_reserve_n_ctx positions; past that, reserve the next bucket
        uint32_t n_pos = memory_n_pos();
        const llama_batch & batch_all = balloc->get_batch();
        for (int32_t i = 0; i < batch_all.n_tokens; ++i) {
            n_pos = std::max<uint32_t>(n_pos, (uint32_t) batch_all.pos[i] + 1);
        }
        if (n_pos > sched_reserve_n_ctx) {
            const uint32_t prev = sched_reserve_n_ctx;
            drop_scheduler();
            sched_reserve_n_ctx = reserve_horizon_bucket(n_pos);
            reserve_grown = true;
            LLAMA_LOG_INFO("[reserve_horizon] grow n_pos=%u from=%u to=%u\n",
                n_pos, prev, sched_reserve_n_ctx ? sched_reserve_n_ctx : cparams.n_ctx);
        }
    }
    // The KV cache allocates its cells as they are used: the ones this batch needs come before it, with the graphs,
    // sized for the cells, reserved again for the larger cache. A cache whose cells changed since the last reserve (a
    // state restore grew it) has its graphs reserved again too.
    const bool cells_grow = memory->cells_short(n_tokens_all);
    if (cells_grow || memory->get_generation() != memory_generation_reserved) {
        drop_scheduler();
        reserve_grown = true;
    }
    // A decode step that outgrows the reserve takes the larger buffers the way a prefill does:
    // the VRAM tier yields blocks on demand while they are allocated and grows back afterwards.
    const bool reserve_grow_phase = (reserve_grown || sched_need_reserve) && cpu_sink_cache_batch_decode && cpu_sink_runtime &&
        cpu_sink_runtime->has_cache();
    if (!reserve_with_tier(cpu_sink_non_decode_phase || reserve_grow_phase, reserve_grow_phase,
            cells_grow ? n_tokens_all : 0)) {
        LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after scheduler reserve\n", __func__);
        return -1;
    }
    if (cells_refused) {
        LLAMA_LOG_WARN("%s: no memory for the KV cache of a batch of size %d\n", __func__, n_tokens_all);
        return 1;
    }

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // a prompt whose graph does not fit goes round again with a smaller ubatch (prefill_refit)
    for (;;) {
        bool refit = false;

        while (true) {
            // The decode graph is reserved for one token (n_ubatch), but a decode batch stays one ubatch: its rows
            // share each layer's dense weights and expert reads, and its graph takes its memory when it is built.
            const uint32_t n_ubatch_split = cpu_sink_decode_active && cpu_prefill_actual_shape_enabled ?
                std::max(cparams.n_ubatch, cpu_prefill_configured_ubatch) : cparams.n_ubatch;
            mctx = mem_batch->init_batch(*balloc, n_ubatch_split, output_all);
            if (!mctx) {
                return -2;
            }

            switch (mctx->get_status()) {
                case LLAMA_MEMORY_STATUS_SUCCESS:
                    {
                    } break;
                case LLAMA_MEMORY_STATUS_NO_UPDATE:
                    {
                        LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                        return -2;
                    }
                case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                    {
                        if (!did_optimize) {
                            did_optimize = true;

                            if (memory_update(true)) {
                                LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                                continue;
                            }
                        }

                        LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                        return 1;
                    }
                case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                    {
                        LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                        return -2;
                    }
            }

            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            return -2;
        };

        int64_t n_outputs_prev = 0;
        int64_t n_tokens_prev  = 0;

        do {
            const auto & ubatch = mctx->get_ubatch();

            // count the outputs in this ubatch
            {
                int32_t n_outputs_new = 0;

                if (n_outputs_all == n_tokens_all) {
                    n_outputs_new = ubatch.n_tokens;
                } else {
                    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                        n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                    }
                }

                // needs to happen before the graph is built
                n_outputs = n_outputs_new;
            }

            if (cpu_prefill_output_sizing_enabled && n_outputs > 0 &&
                    static_cast<uint32_t>(n_outputs) > sched_reserve_n_outputs) {
                const uint32_t previous = sched_reserve_n_outputs;
                drop_scheduler();
                sched_reserve_n_outputs = static_cast<uint32_t>(n_outputs);
                LLAMA_LOG_INFO("[prefill_reserve_outputs] event=grow from=%u to=%u ubatch_tokens=%u\n",
                    previous, sched_reserve_n_outputs, ubatch.n_tokens);

                const bool tier_phase = cpu_sink_runtime &&
                    cpu_sink_runtime->has_cache();
                if (!reserve_with_tier(tier_phase, cpu_sink_cache_batch_decode)) {
                    LLAMA_LOG_ERROR("%s: VRAM tier phase completion failed after output reserve grew\n", __func__);
                    return -1;
                }
            }

            ggml_status status = GGML_STATUS_FAILED;
            const llm_graph_result * res = nullptr;
            try {
                res = process_ubatch(ubatch, mtp_draft ? LLM_GRAPH_TYPE_DECODER_MTP : LLM_GRAPH_TYPE_DECODER, mctx.get(), status);
            } catch (const std::exception & error) {
                LLAMA_LOG_ERROR("%s: ubatch graph/runtime error: %s\n", __func__, error.what());
                status = GGML_STATUS_FAILED;
                discard_failed_graph();
            } catch (...) {
                LLAMA_LOG_ERROR("%s: unknown ubatch graph/runtime error\n", __func__);
                status = GGML_STATUS_FAILED;
                discard_failed_graph();
            }

            if (!res) {
                // Pre-submit cancellation already restores exact metadata, even
                // when capture failed before apply. A legacy suffix removal here
                // would delete valid restored positions for an overwriting batch.
                const bool restored = mctx->cancel_precompute();
                if (!restored) {
                    if (mctx->precompute_rollback_failed()) {
                        // An invariant failure may leave partial metadata indexes.
                        // Do not traverse them through seq_rm's stronger assertions.
                        LLAMA_LOG_ERROR("%s: metadata undo failed; clearing all memory, checkpoint/replay required\n", __func__);
                        memory->clear(true);
                    } else {
                        llama_pos pos_min[LLAMA_MAX_SEQ];
                        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                            pos_min[s] = std::numeric_limits<llama_pos>::max();
                        }

                        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                            for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                                const auto seq_id = ubatch.seq_id[i][j];
                                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
                            }
                        }

                        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                            if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                                continue;
                            }

                            LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                            if (!memory->seq_rm(s, pos_min[s], -1)) {
                                // A recurrent/compressed implementation may have no
                                // payload rollback after submit. Invalidate this sequence
                                // instead of exposing failed-token metadata as usable KV.
                                LLAMA_LOG_ERROR("%s: cannot roll back failed ubatch for seq_id=%d; clearing sequence, checkpoint/replay required\n", __func__, s);
                                if (!memory->seq_rm(s, -1, -1)) {
                                    LLAMA_LOG_ERROR("%s: sequence clear failed; clearing all memory\n", __func__);
                                    memory->clear(true);
                                }
                            }
                        }
                    }
                }

                // a prompt whose own graph does not fit: the batch split again with a smaller ubatch. Before submit
                // every memory type restores its metadata exactly, so this holds on every model; the removal above
                // runs only after a submit (or a failed restore), when the states may already be written.
                if (status == GGML_STATUS_ALLOC_FAILED && restored && n_tokens_prev == 0 && prefill_refit()) {
                    refit = true;
                    break;
                }

                switch (status) {
                    case GGML_STATUS_ABORTED:      return  2;
                    case GGML_STATUS_ALLOC_FAILED: return -2;
                    case GGML_STATUS_FAILED:       return -3;
                    case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
                }
            }

            // plot the computation graph in dot format (for debugging purposes)
            //if (n_past%100 == 0) {
            //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
            //}

            auto * t_logits = res->get_logits();
            auto * t_embd   = cparams.embeddings ? res->get_embd() : nullptr;
            auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

            extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

            if (t_embd && res->get_embd_pooled()) {
                t_embd = res->get_embd_pooled();
            }

            // extract logits
            if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
                ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
                GGML_ASSERT(backend_res != nullptr);
                GGML_ASSERT(logits.data != nullptr);

                float * logits_out = logits.data + n_outputs_prev*n_vocab;

                if (n_outputs) {
                    GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                    GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                }
            }

            // extract embeddings
            if (embd.data && t_embd && n_outputs > 0) {
                ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
                GGML_ASSERT(backend_embd != nullptr);

                switch (cparams.pooling_type) {
                    case LLAMA_POOLING_TYPE_NONE:
                        {
                            // extract token embeddings
                            GGML_ASSERT(embd.data != nullptr);
                            const uint32_t n_embd_out = hparams.n_embd_out();
                            float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                            if (n_outputs) {
                                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                                GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_MEAN:
                    case LLAMA_POOLING_TYPE_CLS:
                    case LLAMA_POOLING_TYPE_LAST:
                        {
                            // extract sequence embeddings (cleared before processing each batch)
                            auto & embd_seq_out = embd_seq;

                            // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                            // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                            const uint32_t n_embd_out = hparams.n_embd_out();

                            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                                const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                                const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                                embd_seq_out[seq_id].resize(n_embd_out);
                                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_RANK:
                        {
                            // extract the rerank score - n_cls_out floats per sequence
                            auto & embd_seq_out = embd_seq;

                            const uint32_t n_cls_out = hparams.n_cls_out;

                            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                                const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                                const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                                embd_seq_out[seq_id].resize(n_cls_out);
                                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_UNSPECIFIED:
                        {
                            GGML_ABORT("unknown pooling type");
                        }
                }
            }

            if (embd_nextn.data && t_h_nextn) {
                const size_t n_rows = cparams.embeddings_nextn_masked ? n_outputs : ubatch.n_tokens;
                const size_t row_offset = cparams.embeddings_nextn_masked ? n_outputs_prev : n_tokens_prev;
                if (n_rows > 0) {
                    const size_t n_embd_h = hparams.n_embd_h();
                    GGML_ASSERT((row_offset + n_rows) * n_embd_h <= embd_nextn.size);
                    ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                    GGML_ASSERT(backend_h != nullptr);
                    ggml_backend_tensor_get_async(
                        backend_h, t_h_nextn, embd_nextn.data + row_offset * n_embd_h,
                        0, n_rows * n_embd_h * sizeof(float));
                }
            }

            // Copy backend sampling output if this ubatch produced any sampling tensors.
            if (has_samplers && (!res->t_sampled.empty() || !res->t_sampled_probs.empty() || !res->t_sampled_logits.empty())) {
                const auto seq_to_output_row = build_seq_to_output_row(ubatch, n_outputs_prev);
                const auto stride = n_vocab;

                // async copy the sampling data from the backend to the host
                copy_tensor_async_ints(res->t_sampled, sampling.sampled, seq_to_output_row, sched.get());

                copy_tensor_async_floats    (res->t_sampled_logits, sampling.logits,     stride, sampling.logits_count,     seq_to_output_row, sched.get());
                copy_tensor_async_floats    (res->t_sampled_probs,  sampling.probs,      stride, sampling.probs_count,      seq_to_output_row, sched.get());
                copy_tensor_async_candidates(res->t_candidates,     sampling.candidates, stride, sampling.candidates_count, seq_to_output_row, sched.get());
            }

            n_outputs_prev += n_outputs;
            n_tokens_prev  += ubatch.n_tokens;
        } while (mctx->next());

        if (!refit) {
            break;
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    if (batch_inp.n_tokens > 1 && !cpu_sink_decode_active) {
        model.drop_expert_mmap_pages_after_prompt();
    }

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits = true;
    bool has_embd   = cparams.embeddings;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }


    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size = has_logits ? n_vocab*n_outputs_max : 0;
    embd.size   = has_embd ? n_embd_out*n_outputs_max : 0;
    // the masked rows are the outputs', else every row of a batch
    embd_nextn.size = cparams.embeddings_nextn ? (size_t) hparams.n_embd_h() *
        (cparams.embeddings_nextn_masked ? (size_t) n_outputs_max : (size_t) n_batch) : 0;

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                        backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();
            host_note_memory_change();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        auto admitted = host_take(new_size);
        if (!admitted) {
            LLAMA_LOG_ERROR("%s: output buffer host budget refused: %s\n", __func__, admitted.error.c_str());
            return 0;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
        admitted.value.commit();
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = cparams.embeddings_nextn ?
        buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{
                (float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = {nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    return n_outputs_max;
}

void llama_context::extract_layer_inputs(
        const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        GGML_ASSERT(embd_layer_inp[il].has_data());
        ggml_tensor * tensor = res->get_layer_inp((int) il);
        GGML_ASSERT(tensor != nullptr);
        GGML_ASSERT(n_tokens > 0 && ggml_nbytes(tensor) % n_tokens == 0);

        const size_t row_bytes = ggml_nbytes(tensor) / n_tokens;
        const size_t dst_offset = token_offset * row_bytes;
        GGML_ASSERT(dst_offset + ggml_nbytes(tensor) <= embd_layer_inp[il].size * sizeof(float));

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), tensor);
        GGML_ASSERT(backend != nullptr);
        ggml_backend_tensor_get_async(
            backend, tensor, (uint8_t *) embd_layer_inp[il].data + dst_offset, 0, ggml_nbytes(tensor));
    }
}

void llama_context::output_reorder() {
    const uint64_t n_vocab = model.vocab.n_tokens();
    const uint64_t n_embd  = model.hparams.n_embd;

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd; k++) {
                std::swap(embd.data[i0*n_embd + k], embd.data[i1*n_embd + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            const uint64_t n_embd_h = model.hparams.n_embd_h();
            for (uint64_t k = 0; k < n_embd_h; ++k) {
                std::swap(embd_nextn.data[i0*n_embd_h + k], embd_nextn.data[i1*n_embd_h + k]);
            }
        }

        for (auto & layer_inp : embd_layer_inp) {
            if (layer_inp.size > 0) {
                for (uint64_t k = 0; k < n_embd; ++k) {
                    std::swap(layer_inp.data[i0*n_embd + k], layer_inp.data[i1*n_embd + k]);
                }
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    if (model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_KIMI_LINEAR || model.arch == LLM_ARCH_KIMI_K3 ||
        model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP) {
        return std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    }
    if (model.arch == LLM_ARCH_DEEPSEEK41) {
        // same bound upstream uses for DeepSeek-V4.1
        return std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    }
    uint32_t res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }
    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

// Whether the scheduler runs node on the CPU or a CPU accelerator (BLAS).
static bool llama_sched_runs_on_host(ggml_backend_sched_t sched, ggml_tensor * node) {
    ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, node);
    if (!backend) {
        return false;
    }
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(ggml_backend_get_device(backend));
    return type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

bool llama_context::reserve_compute_graph(ggml_cgraph * graph, bool prefill, const std::function<void()> & admitted,
        uint32_t pass_tokens) {
    if (!cpu_sink_runtime) {
        if (admitted) { admitted(); }
        return ggml_backend_sched_reserve(sched.get(), graph);
    }
    ggml_backend_sched_set_auto_reserve(sched.get(), false);
    ggml_backend_sched_set_host_prefault(sched.get(), llama_host_page_size());
    // The existing size probe may release an undersized buffer. Invalidate
    // learning before that known free, including another context's interval.
    for (auto * backend : backend_ptrs) {
        if (ggml_backend_sched_get_buffer_size(sched.get(), backend)) {
            host_note_memory_change();
            break;
        }
    }
    std::vector<size_t> required(backend_ptrs.size(), 0);
    // A GPU backend refuses an op whose tensors outgrow what its kernels address. Where the op writes into that GPU's
    // own buffer (a state cache), it cannot move: the scheduler cannot place the graph, and the graph is refused here.
    if (!ggml_backend_sched_prepare_graph(sched.get(), graph, required.data())) { return false; }
    // Elsewhere the scheduler runs such an op on the CPU: for a long prompt in one ubatch, minutes a layer. So a
    // prompt's graph runs on the GPU what the decode graph runs there; one that would not is refused as well. A graph
    // refused either way is one that gets no memory: the batch is split again (prefill_refit) into ubatches whose ops
    // stay where decode runs them. A node is the same op in both graphs by the name the model gave it; ggml's names
    // for unnamed nodes are their positions, which in the other graph are other ops.
    if (!prefill) {
        std::unordered_set<std::string> gpu, host;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor * node = ggml_graph_node(graph, i);
            if (llama_node_name_is_given(node->name)) {
                (llama_sched_runs_on_host(sched.get(), node) ? host : gpu).insert(node->name);
            }
        }
        for (const auto & name : host) {
            gpu.erase(name);
        }
        decode_gpu_nodes = std::move(gpu);
    } else if (!decode_gpu_nodes.empty()) {
        int moved = 0;
        const char * first = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor * node = ggml_graph_node(graph, i);
            // a custom op (the CPU sink's experts) runs on the host by design: decode may compute the same name on the
            // GPU (SSDTEST_METAL_EXPERTS)
            if (node->op != GGML_OP_CUSTOM && llama_node_name_is_given(node->name) && decode_gpu_nodes.count(node->name) &&
                    llama_sched_runs_on_host(sched.get(), node)) {
                first = first ? first : node->name;
                ++moved;
            }
        }
        if (moved) {
            LLAMA_LOG_WARN("%s: the prompt graph would run %d nodes on the CPU that decode runs on the GPU, the first %s\n",
                __func__, moved, first);
            ggml_backend_sched_reset(sched.get());
            return false;
        }
    }
    // A prompt pass's executors take memory of their own besides the graph's (the CUDA tier's batched engine: input and
    // accumulator rows for each token). It is held now, with the tier still able to give blocks back, so the ubatch is
    // sized for both; taken at the pass's first layer, after the graph took what was free, it could find nothing left.
    // A pass that cannot have it refuses the graph, and the prompt takes a smaller ubatch (prefill_refit).
    if (prefill && pass_tokens > 1 && !cpu_sink_runtime->reserve_pass(pass_tokens)) {
        ggml_backend_sched_reset(sched.get());
        return false;
    }
    uint64_t host_bytes = 0, device_bytes = 0;
    std::map<ggml_backend_dev_t, uint64_t> shared_bytes; // the growth on each device that shares the host's memory
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        // Query AFTER the probe: it can have released chunks even when the
        // replacement's total bytes fit inside the previous aggregate size.
        if (required[i] > ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i])) {
            const bool host = ggml_backend_buft_is_host(backend_buft[i]);
            auto & bytes = host ? host_bytes : device_bytes;
            if (required[i] > UINT64_MAX - bytes) {
                ggml_backend_sched_reset(sched.get());
                return false;
            }
            bytes += required[i];
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
            if (!host && dev && ssd::gpu::shares_host_memory(dev)) {
                shared_bytes[dev] += required[i];
            }
        }
    }
    const uint64_t pages = prefill ? llama_host_gather_bytes(graph, llama_host_page_size(),
        [&](const ggml_tensor * tensor) { return model.file_mapped(tensor); }) : UINT64_MAX;
    auto room = cpu_sink_runtime->primary().take_room(host_bytes, device_bytes, pages);
    if (!room) {
        const auto & observed = room.value.observation();
        LLAMA_LOG_ERROR("%s: host budget refused the graph's %.1f MiB on the host and %.1f MiB on devices (%.1f MiB short "
                "of the limits, %.1f MiB left in the envelope): %s\n", __func__, host_bytes/1048576.0,
                device_bytes/1048576.0, observed.limits_shortage/1048576.0, observed.cgroup_surplus/1048576.0,
                room.error.c_str());
        ggml_backend_sched_reset(sched.get());
        return false;
    }
    // A device that shares the host's memory has a limit of its own beside the host's: Metal keeps at most its
    // recommended working set resident, and past it a command buffer fails when it runs, though the allocation went
    // through. So the graph's growth on such a device fits what the device reports free, once the host's room is taken
    // (where the GPU tier is on unified memory, it has given back its blocks by then); a graph that does not is
    // refused as one that gets no memory. A discrete device's allocation fails by itself when the device is full.
    for (const auto & [dev, bytes] : shared_bytes) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total > 0 && bytes > free) {
            LLAMA_LOG_ERROR("%s: %s refused: the graph needs %.1f MiB more of it, %.1f of %.1f MiB are free\n",
                __func__, ggml_backend_dev_name(dev), bytes / 1048576.0, free / 1048576.0, total / 1048576.0);
            ggml_backend_sched_reset(sched.get());
            return false;
        }
    }
    // the room is taken, the pages the graph gathers among it: what reads them may start
    if (admitted) { admitted(); }
    if (!ggml_backend_sched_reserve_prepared(sched.get(), graph)) { return false; }
    // New host COMPUTE chunks have already been touched by the allocator.
    room.value.commit();
    return true;
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        n_outputs = std::max(n_outputs, n_tokens);

        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    const bool reserve_tg = n_tokens == n_seqs;
    ggml_backend_sched_ssd_set_dense_decode(
        sched.get(),
        !dense_gpu_phase_gate_enabled ||
            (!dense_gpu_prefill_phase_active && reserve_tg));
    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse the old graph, so we reset the previous graph result to prevent that
    gf_res_prev->reset();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    struct restore_outputs {
        uint32_t & target;
        const uint32_t previous;
        ~restore_outputs() { target = previous; }
    } restore { this->n_outputs, this->n_outputs };

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    // set one output token per sequence in order to activate all backend samplers
    std::vector<llama_seq_id> seq_ids(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        seq_ids[i] = i;
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i] = &seq_ids[i];
        ubatch.output[i] = true;
    }

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, LLM_GRAPH_TYPE_DEFAULT);

    res->reset();

    auto * gf = model.build_graph(gparams);


    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            if (cpu_sink_runtime) { host_note_memory_change(); }
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!reserve_compute_graph(gf, n_tokens > n_seqs && !cpu_sink_decode_active, {},
            cpu_prefill_reserve_pending && !cpu_sink_decode_active ? n_tokens : 0)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }
    // This independent measure graph is not executed. Keep its reservation,
    // then retire its prepared metadata before a real graph is built.
    if (!split_only && cpu_sink_runtime) { ggml_backend_sched_reset(sched.get()); }

    return gf;
}

std::string llama_dense_stream_meter::end(const ggml_backend_sched_ssd_copy_stats & now) {
    const uint64_t tensors = now.dense_tensors - start.dense_tensors;
    if (phase == nullptr || tensors == 0) {
        return {};
    }
    char line[256];
    snprintf(line, sizeof(line), "[dense_stream] phase=%s tokens=%" PRIu64 " tensors=%" PRIu64 " bytes=%" PRIu64
        " issue_us=%" PRIu64 " ahead=%" PRIu64,
        phase, tokens, tensors, now.dense_bytes - start.dense_bytes, now.dense_read_us - start.dense_read_us,
        now.dense_readahead - start.dense_readahead);
    return line;
}

bool llama_context::ssd_preload() {
    if (!cpu_sink_runtime || !cpu_sink_runtime->has_cache()) {
        return true;
    }
    // The load ends as a request's prefill does: in the decode phase, the graph reserved for one token. The caches
    // then fill the memory a request leaves them between its prefills, and each prefill takes back what its own
    // graph needs (it reserves the graph for its prompt; the GPU tier gives blocks back on demand). Left with the
    // graph the context was made with (the configured ubatch, 8192 tokens: 4.5 GB on an RTX 5090), the tier grew
    // into what was left of the card and kept the 2.3 GB a 4,104-token prompt's graph does not use free all
    // through the first prefill.
    if (!moe_prefill_phase_workspace(false, 0, 0)) {
        LLAMA_LOG_WARN("%s: the decode graph could not be reserved before the preload\n", __func__);
    }
    synchronize();
    std::string error;
    if (!cpu_sink_runtime->preload(error)) {
        LLAMA_LOG_WARN("%s: SSD expert preload failed: %s\n", __func__, error.c_str());
        return false;
    }
    return true;
}

double llama_context::ssd_sink_time_us() const {
    return cpu_sink_runtime ? cpu_sink_runtime->total_us() : 0.0;
}

uint32_t llama_prefill_ubatch_search(uint32_t target, uint32_t granularity, const std::function<bool(uint32_t)> & reserve) {
    if (reserve(target)) {
        return target;
    }
    const uint32_t step = std::min<uint32_t>(std::max<uint32_t>(256, granularity), std::max<uint32_t>(1, target / 2));
    // the largest size in (0, target) that reserve accepts, and the smallest it refused
    uint32_t lo = 0, found = 0, failed = target;
    // whether the last reserve was the one of found: a refused probe after it left no graph
    bool holds_found = false;
    while (failed > lo + step) {
        uint32_t probe = lo + (failed - lo) / 2;
        probe = std::max(lo + step, probe - probe % step);
        if (probe >= failed) { break; }
        holds_found = reserve(probe);
        if (holds_found) {
            lo = found = probe;
        } else {
            failed = probe;
        }
    }
    if (found) {
        return holds_found || reserve(found) ? found : 0;
    }
    if (failed > 1 && reserve(1)) {
        return 1;
    }
    return 0;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    llm_graph_params params = {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cpu_sink_decode =*/ cpu_sink_enabled && cpu_sink_decode_active,
        /*.cpu_sink_prefill =*/ cpu_sink_enabled && !cpu_sink_decode_active,
        /*.cpu_sink_prefill_hint =*/ cpu_prefill_hint,
        /*.cpu_sink_runtime =*/ cpu_sink_runtime.get(),
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.n_ctx_reserve =*/ sched_reserve_n_ctx ? sched_reserve_n_ctx : cparams.n_ctx,
    };
    params.mtp_h = gtype == LLM_GRAPH_TYPE_DECODER_MTP ? &mtp_h : nullptr;
    // the GPU's imports of the RAM cache (SSDTEST_METAL_EXPERTS): a graph built on older ones is not reused. A prompt
    // pass computes no expert on the GPU, and while an import lives the slots the cache gives back for the prompt's room
    // keep their pages: it releases them all first, once the last graph has finished (decode imports them again).
    params.ssd_metal_imports = 0;
    if (cpu_sink_runtime && cpu_sink_enabled) {
        if (cpu_sink_decode_active) {
            params.ssd_metal_imports = cpu_sink_runtime->metal_refresh();
        } else if (cpu_sink_runtime->metal_holds()) {
            ggml_backend_sched_synchronize(sched.get());
            cpu_sink_runtime->metal_release();
        }
    }
    return params;
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched,
            llama_memory_context_i * mctx) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // The CPU threads of a graph with sink nodes are the compute participants
    // of their calls; the executor they join exists before the graph runs.
    if (gf_res_prev && gf_res_prev->get_gf() == gf &&
            (!gf_res_prev->cpu_sink_nodes.empty() || !gf_res_prev->metal_resolve_nodes.empty())) {
        GGML_ASSERT(cpu_sink_runtime && backend_cpu);
        try {
            cpu_sink_runtime->prepare_graph(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu)));
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: %s; no fallback\n", __func__, e.what());
            return GGML_STATUS_FAILED;
        }
        // Decode runs on the pool's threads that the machine's other work leaves a CPU each; the others wait.
        if (!batched) { n_threads = cpu_sink_runtime->primary().decode_threads(n_threads); }
        // A decode graph whose routed layers go to the GPU (SSDTEST_METAL_EXPERTS) computes no experts on the CPU
        // unless a layer falls back: its CPU splits (the resolvers, the embeddings' rows) run on
        // SSDTEST_METAL_CPU_THREADS threads (1), with no pool to wake.
        if (!batched && gf_res_prev->cpu_sink_nodes.empty() && !gf_res_prev->metal_resolve_nodes.empty()) {
            static const int metal_cpu_threads = [] {
                const char * v = std::getenv("SSDTEST_METAL_CPU_THREADS");
                return v ? std::max(1, std::atoi(v)) : 1;
            }();
            n_threads = std::min(n_threads, metal_cpu_threads);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    if (ssd_runtime && !ssd_runtime->diagnostics.good()) {
        LLAMA_LOG_ERROR("%s: context telemetry previously failed\n", __func__);
        return GGML_STATUS_FAILED;
    }
    const bool graph_profile = ssd_runtime && ssd_runtime->diagnostics.profile_enabled();
    const int64_t t_submit_start_us = graph_profile ? ggml_time_us() : 0;
    ggml_backend_sched_ssd_set_profile_phase(sched.get(), batched ? 1 : 2);
    if (mctx) { mctx->submit_precompute(); }
    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    ggml_backend_sched_ssd_set_profile_phase(sched.get(), 0);
    if (graph_profile) {
        const auto published = ssd_runtime->diagnostics.graph(true,
            uint64_t(ggml_time_us() - t_submit_start_us), 0, status);
        if (!published) {
            ggml_backend_sched_synchronize(sched.get());
            LLAMA_LOG_ERROR("%s: context telemetry failed: %s\n", __func__, published.error.c_str());
            return GGML_STATUS_FAILED;
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // Spilled tensors live in host mappings. Stage their readers back to the
        // model layer's original device instead of moving attention to the CPU.
        if (kv_spilled_caches && cparams.offload_kqv && il >= 0 && !cur->view_src) {
            const bool reads_spill = std::any_of(std::begin(cur->src), std::end(cur->src),
                    ggml_backend_tensor_is_ssd_kv);
            if (reads_spill) {
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == model.dev_layer(il) &&
                            ggml_backend_supports_op(backend.get(), cur)) {
                        ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        break;
                    }
                }
            }
        }

        // norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && strcmp(name, "norm") == 0) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy() = default;

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(const ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    size_t size_written = 0;
};

class llama_io_write_buffer : public llama_io_write_i {
public:
    llama_io_write_buffer(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ggml_backend_tensor_get(tensor, ptr, offset, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
};

class llama_io_read_buffer : public llama_io_read_i {
public:
    llama_io_read_buffer(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    const uint8_t * read(size_t size) override {
        const uint8_t * base_ptr = ptr;
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ptr += size;
        size_read += size;
        buf_size -= size;
        return base_ptr;
    }

    void read_to(void * dst, size_t size) override {
        memcpy(dst, read(size), size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read_to(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    const uint8_t * read(size_t size) override {
        temp_buffer.resize(size);
        read_to(temp_buffer.data(), size);
        return temp_buffer.data();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

// streams to and from a FILE * the caller positioned, e.g. inside a container file of its own
class llama_io_write_stdio : public llama_io_write_i {
public:
    llama_io_write_stdio(FILE * fp) : fp(fp) {}

    void write(const void * src, size_t size) override {
        if (size > 0 && std::fwrite(src, 1, size, fp) != size) {
            throw std::runtime_error("failed to write state");
        }
        size_written += size;
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    FILE * fp;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_stdio : public llama_io_read_i {
public:
    llama_io_read_stdio(FILE * fp) : fp(fp) {}

    void read_to(void * dst, size_t size) override {
        if (size > 0 && std::fread(dst, 1, size, fp) != size) {
            throw std::runtime_error("unexpectedly reached end of state");
        }
        size_read += size;
    }

    const uint8_t * read(size_t size) override {
        temp_buffer.resize(size);
        read_to(temp_buffer.data(), size);
        return temp_buffer.data();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    FILE * fp;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io;
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_buffer io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_buffer io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io;
    try {
        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    llama_io_write_buffer io(dst, size);
    try {
        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    llama_io_read_buffer io(src, size);
    try {
        return state_seq_read_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

uint32_t llama_context::state_seq_at_align() {
    return memory ? memory->state_write_at_align() : 0;
}

bool llama_context::state_seq_can_save_at(llama_seq_id seq_id, int32_t n_tokens) {
    return n_tokens < 0 || (memory && memory->state_can_write_at(seq_id, n_tokens));
}

llama_pos llama_context::state_seq_pos_min_at(llama_seq_id seq_id, int32_t n_tokens) {
    return memory ? memory->state_pos_min_at(seq_id, n_tokens) : n_tokens - 1;
}

size_t llama_context::state_seq_get_size_at(llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    llama_io_write_dummy io;
    try {
        return state_seq_write_data(io, seq_id, flags, n_tokens);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data_at(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, int32_t n_tokens) {
    llama_io_write_buffer io(dst, size);
    try {
        return state_seq_write_data(io, seq_id, flags, n_tokens);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_fwrite_at(llama_seq_id seq_id, FILE * fp, llama_state_seq_flags flags, int32_t n_tokens) {
    llama_io_write_stdio io(fp);
    try {
        return state_seq_write_data(io, seq_id, flags, n_tokens);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error writing state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_fread(llama_seq_id seq_id, FILE * fp, llama_state_seq_flags flags) {
    llama_io_read_stdio io(fp);
    try {
        return state_seq_read_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error reading state: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    GGML_UNUSED(seq_id);

    if (memory) {
        if (n_tokens < 0) {
            memory->state_write(io, seq_id, flags);
        } else {
            memory->state_write_at(io, seq_id, flags, n_tokens);
        }
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(seq_id);

    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        if (!balloc->init(batch, model.vocab, nullptr, model.hparams.n_embd_inp(), cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = gf_res_prev.get();

            const auto gparams = graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);

            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.ssd_options                 =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    char ssd_environment_error[1024] = {};
    if (!llama_ssd_check_environment(ssd_environment_error, sizeof(ssd_environment_error))) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, ssd_environment_error);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v)) {
            LLAMA_LOG_ERROR("%s: simultaneous use of SPLIT_MODE_TENSOR and KV cache quantization not implemented\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        LLAMA_LOG_ERROR("%s: V cache quantization requires flash_attn\n", __func__);
        return nullptr;
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    try {
        auto * ctx = new llama_context(*model, params);
        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

bool llama_ssd_prefill_phase(llama_context * ctx, bool active,
        uint32_t prompt_tokens, uint32_t prefill_tokens) {
    try { return ctx && ctx->moe_prefill_phase_workspace(active, prompt_tokens, prefill_tokens); }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("SSD phase transition failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("SSD phase transition failed\n"); }
    return false;
}

bool llama_ssd_preload(llama_context * ctx) {
    try { return ctx && ctx->ssd_preload(); }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("SSD expert preload failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("SSD expert preload failed\n"); }
    return false;
}

double llama_ssd_sink_time_us(const llama_context * ctx) {
    try { return ctx ? ctx->ssd_sink_time_us() : 0.0; }
    catch (const std::exception & failure) { LLAMA_LOG_ERROR("SSD sink time failed: %s\n", failure.what()); }
    catch (...) { LLAMA_LOG_ERROR("SSD sink time failed\n"); }
    return 0.0;
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();
    return ctx->get_embeddings_layer_inp(lid);
}

llama_context * llama_get_ctx_other(llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto * memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    return ctx->get_memory();
}

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}

size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

uint32_t llama_state_seq_at_align(llama_context * ctx) {
    return ctx->state_seq_at_align();
}

bool llama_state_seq_can_save_at(llama_context * ctx, llama_seq_id seq_id, int32_t n_tokens) {
    return ctx->state_seq_can_save_at(seq_id, n_tokens);
}

llama_pos llama_state_seq_pos_min_at(llama_context * ctx, llama_seq_id seq_id, int32_t n_tokens) {
    return ctx->state_seq_pos_min_at(seq_id, n_tokens);
}

bool llama_host_reserve(llama_context * ctx, size_t bytes) {
    return ctx->host_reserve(bytes);
}

llama_ssd_host_reservation * llama_ssd_host_reserve(
        llama_context * ctx, size_t bytes, char * error, size_t size) {
    if (error && size) { error[0] = '\0'; }
    try {
        if (!ctx) { throw std::invalid_argument("host reservation requires a context"); }
        auto reservation = std::make_unique<llama_ssd_host_reservation>();
        auto granted = ctx->host_take(bytes);
        if (!granted) {
            if (error && size) { std::snprintf(error, size, "%s", granted.error.c_str()); }
            return nullptr;
        }
        reservation->ticket = std::move(granted.value);
        return reservation.release();
    } catch (const std::exception & exception) {
        if (error && size) { std::snprintf(error, size, "%s", exception.what()); }
    } catch (...) {
        if (error && size) { std::snprintf(error, size, "host reservation failed"); }
    }
    return nullptr;
}

void llama_ssd_host_reservation_finish(llama_ssd_host_reservation * reservation, bool materialized) {
    if (!reservation) { return; }
    if (materialized) { reservation->ticket.commit(); }
    else { reservation->ticket.cancel(); }
    delete reservation;
}

void llama_ssd_host_note_memory_change(llama_context * ctx) {
    if (ctx) { ctx->host_note_memory_change(); }
}

size_t llama_state_seq_get_size_at(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    return ctx->state_seq_get_size_at(seq_id, flags, n_tokens);
}

size_t llama_state_seq_get_data_at(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    ctx->synchronize();

    return ctx->state_seq_get_data_at(seq_id, dst, size, flags, n_tokens);
}

size_t llama_state_seq_fwrite_at(llama_context * ctx, FILE * fp, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens) {
    ctx->synchronize();

    return ctx->state_seq_fwrite_at(seq_id, fp, flags, n_tokens);
}

size_t llama_state_seq_fread_ext(llama_context * ctx, FILE * fp, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_fread(seq_id, fp, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

///

void llama_context::discard_failed_graph() noexcept {
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
        ggml_backend_sched_reset(sched.get());
    }
    if (gf_res_prev) { gf_res_prev->reset(); }
    if (gf_res_reserve) { gf_res_reserve->reset(); }
    sched_need_reserve = true;
}

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    int ret = -3;
    try {
        ret = ctx->encode(batch);
    } catch (const std::exception & error) {
        LLAMA_LOG_ERROR("%s: graph/runtime error: %s\n", __func__, error.what());
        ctx->discard_failed_graph();
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown graph/runtime error\n", __func__);
        ctx->discard_failed_graph();
    }
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int llama_context::decode_mtp(const llama_batch & batch_inp, const float * h) {
    if (model.hparams.n_mtp == 0 || h == nullptr || batch_inp.token == nullptr) {
        LLAMA_LOG_ERROR("%s: an MTP draft step needs a model with an MTP head, tokens and their hidden states\n", __func__);
        return -1;
    }
    mtp_h.assign(h, h + size_t(batch_inp.n_tokens) * model.hparams.n_embd_h());
    struct reset { bool & flag; ~reset() { flag = false; } } guard{mtp_draft};
    mtp_draft = true;
    return decode(batch_inp);
}

bool llama_model_has_mtp(const llama_model * model) {
    return model->hparams.n_mtp > 0;
}

int32_t llama_model_n_embd_h(const llama_model * model) {
    return (int32_t) model->hparams.n_embd_h();
}

int32_t llama_decode_mtp(llama_context * ctx, llama_batch batch, const float * h) {
    int ret = -3;
    try {
        ret = ctx->decode_mtp(batch, h);
    } catch (const std::exception & error) {
        LLAMA_LOG_ERROR("%s: graph/runtime error: %s\n", __func__, error.what());
        ctx->discard_failed_graph();
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown graph/runtime error\n", __func__);
        ctx->discard_failed_graph();
    }
    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    int ret = -3;
    try {
        ret = ctx->decode(batch);
    } catch (const std::exception & error) {
        LLAMA_LOG_ERROR("%s: graph/runtime error: %s\n", __func__, error.what());
        ctx->discard_failed_graph();
    } catch (...) {
        LLAMA_LOG_ERROR("%s: unknown graph/runtime error\n", __func__);
        ctx->discard_failed_graph();
    }
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}
