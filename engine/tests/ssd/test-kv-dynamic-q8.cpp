// Tests runtime dynamic VRAM F16 -> VRAM Q8_0 (+Hadamard) KV cache compression and 4-tier hierarchy:
// 1. Exact mathematical equivalence between dynamic F16 -> Hadamard -> Q8_0 conversion and
//    ggml_gen_hadamard + ggml_mul_mat + ggml_cpy(Q8_0) across head_dim = 64, 128, 256.
// 2. Mixed-layer state (layer 0 = F16 with null rot, layer 1 = Q8_0 with non-null rot) and
//    end-to-end ggml_flash_attn_ext output accuracy vs pure F16 reference.
// 3. Full 4-tier progression on a discrete GPU (VRAM F16 -> VRAM Q8_0 -> Host RAM Q8_0 -> SSD Q8_0),
//    verifying ~47% VRAM savings before any Host/SSD spill, Q8_0 Host/SSD transfer size, promotion
//    back, and reactive compression on commit() refusal / spill_one_device_layer().
// 4. clear() and seq_rm() + trim_cells() restore dynamically compressed layers cleanly back to F16,
//    release attn_rot, restore exact budget accounting, and bump generation.
// 5. state_write() / state_check() / state_read() checkpoint round-trips across F16 <-> Q8_0 layers.
// 6. Eligibility guards (head_dim != 64/128/256, non-square heads, MLA, v_trans, already quantized,
//    LLAMA_KV_DYNAMIC_Q8=0, LLAMA_ATTN_ROT_DISABLE=1, budget->dynamic_q8=false) and end-to-end
//    llama_context::fit_context dynamic Q8_0 admission + numeric 4096 unaffected check.

#include "llama-batch.h"
#include "llama-cpp.h"
#include "llama-context.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama-model-saver.h"
#include "llama-ssd.h"
#include "llama-vocab.h"
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

bool require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
    return ok;
}

void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

struct scoped_env {
    std::string key;
    bool        had_prev = false;
    std::string prev;

    scoped_env(const char * k, const char * val) : key(k) {
        if (const char * cur = std::getenv(k)) {
            had_prev = true;
            prev     = cur;
        }
        set_env_var(k, val);
    }

    ~scoped_env() {
        set_env_var(key.c_str(), had_prev ? prev.c_str() : nullptr);
    }
};

// Deterministic pseudo-random signal with realistic scale plus occasional channel outliers so
// Hadamard rotation is exercised meaningfully.
float det_signal(int64_t idx) {
    uint64_t x = static_cast<uint64_t>(idx) * 6364136223846793005ULL + 1442695040888963407ULL;
    x ^= x >> 33;
    float v = (static_cast<float>(x & 0xFFFFu) / 32767.5f) - 1.0f;
    if ((idx % 29) == 0) {
        v *= 6.0f;
    }
    return v;
}

std::unique_ptr<llama_model> make_model(uint32_t layers_count, uint32_t n_head_kv, uint32_t head_dim_k, uint32_t head_dim_v) {
    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer            = layers_count;
    model->hparams.n_embd             = n_head_kv * head_dim_k;
    model->hparams.n_ctx_train        = 4096;
    model->hparams.n_embd_head_k_full = head_dim_k;
    model->hparams.n_embd_head_v_full = head_dim_v;
    for (uint32_t il = 0; il < layers_count; ++il) {
        model->hparams.n_head_arr[il]    = n_head_kv;
        model->hparams.n_head_kv_arr[il] = n_head_kv;
    }
    return model;
}

ggml_tensor * mul_mat_aux(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * rot) {
    const int64_t n = rot->ne[0];
    ggml_tensor * res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur) / n);
    res = ggml_mul_mat(ctx, rot, res);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
    return res;
}

void fwht_orthonormal_ref(float * x, int64_t n) {
    for (int64_t len = 1; len < n; len <<= 1) {
        const int64_t step = len << 1;
        for (int64_t i = 0; i < n; i += step) {
            for (int64_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(float(n));
    for (int64_t i = 0; i < n; ++i) {
        x[i] *= scale;
    }
}

std::vector<float> dequant_layer_to_unrotated_f32(
        const llama_kv_cache & kv, int kind, int32_t il, uint32_t n_cells, int64_t row_ne0) {
    ggml_context_ptr vctx(ggml_init({ ggml_tensor_overhead() * 16, nullptr, true }));
    const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
    ggml_tensor * t = kind == 0 ? kv.get_k(vctx.get(), il, n_cells, sinfo)
                                : kv.get_v(vctx.get(), il, n_cells, sinfo);

    std::vector<float> out(size_t(row_ne0) * n_cells, 0.0f);
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> raw(size_t(row_ne0) * n_cells);
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size() * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(raw.data(), out.data(), int64_t(raw.size()));
        return out;
    }

    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, row_ne0);
    std::vector<uint8_t> raw(q8_row * n_cells);
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    ggml_tensor * rot = kind == 0 ? kv.get_k_rot(il) : kv.get_v_rot(il);
    const int64_t nrot = rot ? rot->ne[0] : 0;

    for (uint32_t c = 0; c < n_cells; ++c) {
        float * dst = out.data() + size_t(c) * size_t(row_ne0);
        traits->to_float(raw.data() + size_t(c) * q8_row, dst, row_ne0);
        if (nrot > 0) {
            for (int64_t off = 0; off < row_ne0; off += nrot) {
                fwht_orthonormal_ref(dst + off, nrot);
            }
        }
    }
    return out;
}

void write_f16_layer_rows(
        const llama_kv_cache & kv, int kind, int32_t il, uint32_t from, uint32_t to,
        int64_t row_ne0, const std::vector<ggml_fp16_t> & data) {
    ggml_context_ptr vctx(ggml_init({ ggml_tensor_overhead() * 16, nullptr, true }));
    const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
    ggml_tensor * t = kind == 0 ? kv.get_k(vctx.get(), il, to, sinfo)
                                : kv.get_v(vctx.get(), il, to, sinfo);
    const size_t row_bytes = size_t(row_ne0) * sizeof(ggml_fp16_t);
    ggml_backend_tensor_set(t, data.data(), size_t(from) * row_bytes, size_t(to - from) * row_bytes);
}

struct io_vector final : llama_io_write_i {
    std::vector<uint8_t> data;
    void write(const void * src, size_t size) override {
        const auto * p = static_cast<const uint8_t *>(src);
        data.insert(data.end(), p, p + size);
    }
    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        std::vector<uint8_t> tmp(size);
        ggml_backend_tensor_get(tensor, tmp.data(), offset, size);
        write(tmp.data(), size);
    }
    size_t n_bytes() override { return data.size(); }
};

struct io_reader final : llama_io_read_i {
    const std::vector<uint8_t> & data;
    size_t pos = 0;
    explicit io_reader(const std::vector<uint8_t> & data) : data(data) {}
    const uint8_t * read(size_t size) override {
        if (pos + size > data.size()) {
            throw std::runtime_error("state read past end");
        }
        const uint8_t * p = data.data() + pos;
        pos += size;
        return p;
    }
    void read_to(void * dst, size_t size) override {
        std::memcpy(dst, read(size), size);
    }
    size_t n_bytes() override { return pos; }
};

// Fake discrete GPU backed by CPU growable buffers, matching test-kv-spill.cpp.
struct fake_gpu_growable {
    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};
    ggml_backend             backend       = {};

    static ggml_backend_buffer_type * s_buft;
    static ggml_backend_buffer_type * s_growable_buft;
    static ggml_backend_buffer_type_t s_cpu_growable;
    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);
    static void (*s_cpu_get_memory)(ggml_backend_dev_t, size_t *, size_t *);
    static bool   s_fail_commit;
    static int    s_commit_calls;
    static bool   s_use_mock_mem;
    static size_t s_mock_free;
    static size_t s_mock_total;

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t) { return s_buft; }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
    static const char * dev_name(ggml_backend_dev_t) { return "FakeDynQ8GPU"; }
    static void dev_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
        if (s_use_mock_mem) {
            *free  = s_mock_free;
            *total = s_mock_total;
            return;
        }
        s_cpu_get_memory(dev, free, total);
    }
    static bool supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) {
        return b == s_buft || b == s_growable_buft;
    }
    static ggml_backend_buffer_type_t get_growable(ggml_backend_dev_t) { return s_growable_buft; }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        ++s_commit_calls;
        if (s_fail_commit && bytes > 0) {
            return false;
        }
        return s_cpu_set_committed(buf, bytes);
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        return s_cpu_get_committed(buf);
    }
    static void * get_proc_address(ggml_backend_reg_t, const char * name) {
        if (std::strcmp(name, "ggml_backend_dev_buffer_type_growable") == 0) {
            return reinterpret_cast<void *>(&get_growable);
        }
        if (std::strcmp(name, "ggml_backend_buffer_set_committed") == 0) {
            return reinterpret_cast<void *>(&set_committed);
        }
        if (std::strcmp(name, "ggml_backend_buffer_get_committed") == 0) {
            return reinterpret_cast<void *>(&get_committed);
        }
        return nullptr;
    }

    explicit fake_gpu_growable(ggml_backend_t cpu) {
        ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
        ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        s_cpu_growable = llama_kv_growable_buft(cpu_dev);
        s_cpu_set_committed = reinterpret_cast<bool (*)(ggml_backend_buffer_t, size_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_set_committed"));
        s_cpu_get_committed = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_get_committed"));

        buft = *ggml_backend_cpu_buffer_type();
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *s_cpu_growable;
        growable_buft.iface.is_host = is_host_false;
        growable_buft.device = &device;

        reg = *cpu_reg;
        reg.iface.get_proc_address = get_proc_address;

        device = *cpu_dev;
        s_cpu_get_memory = cpu_dev->iface.get_memory;
        device.reg = &reg;
        device.iface.get_name = dev_name;
        device.iface.get_type = dev_type;
        device.iface.get_memory = dev_get_memory;
        device.iface.get_buffer_type = get_buft;
        device.iface.supports_buft = supports_buft;

        backend = *cpu;
        backend.device = &device;

        s_buft = &buft;
        s_growable_buft = &growable_buft;
    }
};

ggml_backend_buffer_type * fake_gpu_growable::s_buft = nullptr;
ggml_backend_buffer_type * fake_gpu_growable::s_growable_buft = nullptr;
ggml_backend_buffer_type_t fake_gpu_growable::s_cpu_growable = nullptr;
bool (*fake_gpu_growable::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_gpu_growable::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;
void (*fake_gpu_growable::s_cpu_get_memory)(ggml_backend_dev_t, size_t *, size_t *) = nullptr;
bool   fake_gpu_growable::s_fail_commit  = false;
int    fake_gpu_growable::s_commit_calls = 0;
bool   fake_gpu_growable::s_use_mock_mem = false;
size_t fake_gpu_growable::s_mock_free    = 0;
size_t fake_gpu_growable::s_mock_total   = 0;

// Fake unified GPU device for end-to-end llama_context::fit_context dynamic Q8_0 tests.
struct fake_fit_gpu {
    std::string name;
    enum ggml_backend_dev_type type = GGML_BACKEND_DEVICE_TYPE_IGPU;
    size_t free_vram  = size_t(26) << 20;
    size_t total_vram = size_t(256) << 20;
    int64_t max_mul_mat_tokens = 0;

    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};

    ggml_backend_dev_t cpu_dev = nullptr;
    ggml_backend_reg_t cpu_reg = nullptr;

    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);

    static fake_fit_gpu * from_dev(ggml_backend_dev_t dev) { return static_cast<fake_fit_gpu *>(dev->context); }
    static fake_fit_gpu * from_reg(ggml_backend_reg_t reg) { return static_cast<fake_fit_gpu *>(reg->context); }

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static const char * dev_name(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static const char * dev_desc(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t dev) { return from_dev(dev)->type; }
    static void dev_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
        auto * self = from_dev(dev);
        *free  = self->free_vram;
        *total = self->total_vram;
    }
    static void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        *props = {};
        props->name        = dev_name(dev);
        props->description = dev_desc(dev);
        props->type        = dev_type(dev);
        dev_memory(dev, &props->memory_free, &props->memory_total);
    }
    static ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char *) {
        ggml_backend_t b = ggml_backend_cpu_init();
        if (b) { b->device = dev; }
        return b;
    }
    static ggml_backend_buffer_type_t dev_get_buft(ggml_backend_dev_t dev) { return &from_dev(dev)->buft; }
    static bool dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) {
        auto * self = from_dev(dev);
        return b == &self->buft || b == &self->growable_buft;
    }
    static bool dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
        auto * self = from_dev(dev);
        if (self->max_mul_mat_tokens > 0 && op->op == GGML_OP_MUL_MAT &&
                op->src[1] && op->src[1]->ne[1] > self->max_mul_mat_tokens) {
            return false;
        }
        return self->cpu_dev->iface.supports_op(self->cpu_dev, op);
    }
    static bool dev_offload_op(ggml_backend_dev_t, const ggml_tensor *) { return true; }
    static size_t reg_dev_count(ggml_backend_reg_t) { return 1; }
    static ggml_backend_dev_t reg_dev_get(ggml_backend_reg_t reg, size_t idx) {
        return idx == 0 ? &from_reg(reg)->device : nullptr;
    }
    static const char * reg_name(ggml_backend_reg_t reg) { return from_reg(reg)->name.c_str(); }
    static ggml_backend_buffer_type_t get_growable_buft(ggml_backend_dev_t dev) {
        return &from_dev(dev)->growable_buft;
    }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        return s_cpu_set_committed ? s_cpu_set_committed(buf, bytes) : false;
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        return s_cpu_get_committed ? s_cpu_get_committed(buf) : 0;
    }
    static void * reg_get_proc_address(ggml_backend_reg_t, const char * proc) {
        if (std::strcmp(proc, "ggml_backend_dev_buffer_type_growable") == 0) {
            return reinterpret_cast<void *>(&get_growable_buft);
        }
        if (std::strcmp(proc, "ggml_backend_buffer_set_committed") == 0) {
            return reinterpret_cast<void *>(&set_committed);
        }
        if (std::strcmp(proc, "ggml_backend_buffer_get_committed") == 0) {
            return reinterpret_cast<void *>(&get_committed);
        }
        return nullptr;
    }

    fake_fit_gpu(std::string dev_name_in, enum ggml_backend_dev_type dev_type_in, size_t free_bytes, size_t total_bytes)
        : name(std::move(dev_name_in)), type(dev_type_in), free_vram(free_bytes), total_vram(total_bytes) {
        cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        ggml_backend_buffer_type_t cpu_growable = llama_kv_growable_buft(cpu_dev);
        if (cpu_growable && !s_cpu_set_committed) {
            s_cpu_set_committed = reinterpret_cast<bool (*)(ggml_backend_buffer_t, size_t)>(
                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_set_committed"));
            s_cpu_get_committed = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_get_committed"));
        }

        buft = *ggml_backend_cpu_buffer_type();
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *cpu_growable;
        growable_buft.iface.is_host = is_host_false;
        growable_buft.device = &device;

        reg = *cpu_reg;
        reg.iface.get_name         = reg_name;
        reg.iface.get_device_count = reg_dev_count;
        reg.iface.get_device       = reg_dev_get;
        reg.iface.get_proc_address = reg_get_proc_address;
        reg.context = this;

        device = *cpu_dev;
        device.reg                   = &reg;
        device.context               = this;
        device.iface.get_name        = dev_name;
        device.iface.get_description = dev_desc;
        device.iface.get_memory      = dev_memory;
        device.iface.get_type        = dev_type;
        device.iface.get_props       = dev_props;
        device.iface.init_backend    = dev_init_backend;
        device.iface.get_buffer_type = dev_get_buft;
        device.iface.supports_buft   = dev_supports_buft;
        device.iface.supports_op     = dev_supports_op;
        device.iface.offload_op      = dev_offload_op;
    }
};

bool (*fake_fit_gpu::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_fit_gpu::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;

void zero_init_tensor(ggml_tensor * t, void *) {
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> zeros(nbytes, 0);
    ggml_backend_tensor_set(t, zeros.data(), 0, nbytes);
}

std::unique_ptr<llama_model, decltype(&llama_model_free)> make_real_tiny_llama(
        ggml_backend_dev_t dev, uint32_t layers_count, uint32_t n_ctx_train) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 layers_count);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = 999;

    return std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams),
        llama_model_free);
}

// Commit tokens [p0, p0 + n_tokens) into a single stream via init_batch/apply.
bool apply_tokens(llama_memory_i & memory, const llama_vocab & vocab, uint32_t n_embd, llama_pos p0, int32_t n_tokens) {
    std::vector<float> embd(size_t(n_tokens) * n_embd, 0.0f);
    std::vector<llama_pos> pos(static_cast<size_t>(n_tokens));
    std::vector<int32_t> n_seq_id(size_t(n_tokens), 1);
    llama_seq_id seq0 = 0;
    std::vector<llama_seq_id *> seq_id(size_t(n_tokens) + 1, &seq0);
    seq_id[size_t(n_tokens)] = nullptr;
    std::vector<int8_t> output(size_t(n_tokens), 0);
    for (int32_t i = 0; i < n_tokens; ++i) {
        pos[size_t(i)] = p0 + i;
    }
    llama_batch batch = { n_tokens, nullptr, embd.data(), pos.data(), n_seq_id.data(), seq_id.data(), output.data() };
    llama_batch_allocr balloc(1);
    if (!balloc.init(batch, vocab, &memory, int32_t(n_embd), 1, false)) {
        return false;
    }
    auto mctx = memory.init_batch(balloc, uint32_t(n_tokens), false);
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        return false;
    }
    do {
        if (!mctx->apply()) {
            return false;
        }
    } while (mctx->next());
    return true;
}

// Test 1: Exact mathematical equivalence between dynamic F16 -> FWHT -> Q8_0 conversion and
// ggml_gen_hadamard + ggml_mul_mat + ggml_cpy(Q8_0) for head_dim = 64, 128, 256.
bool test_hadamard_conversion_equivalence(ggml_backend_t cpu) {
    bool ok = true;
    constexpr uint32_t n_layer = 2;
    constexpr uint32_t n_head  = 2;
    constexpr uint32_t grow    = 16;
    constexpr uint32_t kv_size = 32;

    for (uint32_t head_dim : { 64u, 128u, 256u }) {
        const int64_t row = int64_t(n_head) * int64_t(head_dim);
        const size_t f16_layer_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
        const size_t q8_layer_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row);

        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->dynamic_q8 = true;
        // At n=32: 2 F16 layers exceed host_limit, while 1 F16 + 1 Q8_0 layer fits cleanly -> only layer 1 compresses.
        budget->host_limit = (f16_layer_row + q8_layer_row) * (2 * grow) + 256;
        budget->synchronize = [](int32_t) {};

        ok = require(kv.set_kv_spill(budget), "eq: budget accepted") && ok;
        ok = require(kv.get_can_dynamic_q8(), "eq: dynamic Q8 eligible") && ok;
        ok = require(kv.get_k_rot(0) == nullptr && kv.get_k_rot(1) == nullptr,
                     "eq: no rotation tensors before dynamic compression") && ok;

        std::vector<ggml_fp16_t> orig_k(size_t(row) * grow);
        std::vector<ggml_fp16_t> orig_v(size_t(row) * grow);
        for (size_t i = 0; i < orig_k.size(); ++i) {
            orig_k[i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + int64_t(head_dim) * 101));
            orig_v[i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + int64_t(head_dim) * 307 + 19));
        }
        write_f16_layer_rows(kv, 0, 0, 0, grow, row, orig_k);
        write_f16_layer_rows(kv, 1, 0, 0, grow, row, orig_v);
        write_f16_layer_rows(kv, 0, 1, 0, grow, row, orig_k);
        write_f16_layer_rows(kv, 1, 1, 0, grow, row, orig_v);

        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "eq: grew to 32") && ok;
        ok = require(!kv.is_layer_quantized(0) && kv.is_layer_quantized(1),
                     "eq: layer 0 stayed F16, layer 1 compressed to Q8_0") && ok;
        ok = require(kv.get_layer_type_k(0) == GGML_TYPE_F16 && kv.get_layer_type_v(0) == GGML_TYPE_F16,
                     "eq: layer 0 types remain F16") && ok;
        ok = require(kv.get_layer_type_k(1) == GGML_TYPE_Q8_0 && kv.get_layer_type_v(1) == GGML_TYPE_Q8_0,
                     "eq: layer 1 types transitioned to Q8_0") && ok;
        ok = require(kv.get_k_rot(0) == nullptr && kv.get_v_rot(0) == nullptr,
                     "eq: F16 layer 0 returns null rotation tensors") && ok;

        ggml_tensor * k_rot = kv.get_k_rot(1);
        ggml_tensor * v_rot = kv.get_v_rot(1);
        ok = require(k_rot != nullptr && k_rot->ne[0] == int64_t(head_dim),
                     "eq: Q8_0 layer 1 k_rot has expected block size") && ok;
        ok = require(v_rot != nullptr && v_rot->ne[0] == 64,
                     "eq: Q8_0 layer 1 v_rot has block size 64") && ok;

        if (!ok) {
            return false;
        }

        const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        const size_t q8_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, row);

        for (int kind = 0; kind < 2; ++kind) {
            const auto & orig_f16 = kind == 0 ? orig_k : orig_v;
            ggml_tensor * rot_src = kind == 0 ? k_rot : v_rot;
            const int64_t nrot    = rot_src->ne[0];

            // Reference graph: F16 -> cast(F32) -> mul_mat(ggml_gen_hadamard) -> cpy(Q8_0).
            ggml_context_ptr gctx(ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
            ggml_tensor * in_f16  = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F16, row, grow);
            ggml_tensor * rot_t   = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, nrot, nrot);
            ggml_tensor * out_q8  = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_Q8_0, row, grow);
            ggml_tensor * in_f32  = ggml_cast(gctx.get(), in_f16, GGML_TYPE_F32);
            ggml_tensor * rot_f32 = mul_mat_aux(gctx.get(), in_f32, rot_t);
            ggml_tensor * cpy     = ggml_cpy(gctx.get(), rot_f32, out_q8);
            ggml_cgraph * gf      = ggml_new_graph(gctx.get());
            ggml_build_forward_expand(gf, cpy);

            ggml_backend_buffer_ptr gbuf(ggml_backend_alloc_ctx_tensors(gctx.get(), cpu));
            ok = require(gbuf != nullptr, "eq: reference graph buffer allocated") && ok;

            std::vector<float> rot_data(size_t(nrot) * size_t(nrot));
            ggml_backend_tensor_get(rot_src, rot_data.data(), 0, rot_data.size() * sizeof(float));
            ggml_backend_tensor_set(rot_t, rot_data.data(), 0, ggml_nbytes(rot_t));
            ggml_backend_tensor_set(in_f16, orig_f16.data(), 0, ggml_nbytes(in_f16));
            ok = require(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS,
                         "eq: reference Hadamard+Q8_0 graph computed") && ok;

            // First verify pure FP32 FWHT equivalence vs ggml_mul_mat(ggml_gen_hadamard) (< 1e-5f).
            std::vector<float> ref_rot_f32(size_t(row) * grow);
            ggml_backend_tensor_get(rot_f32, ref_rot_f32.data(), 0, ggml_nbytes(rot_f32));
            std::vector<float> fwht_f32(size_t(row) * grow);
            ggml_fp16_to_fp32_row(orig_f16.data(), fwht_f32.data(), int64_t(orig_f16.size()));
            for (uint32_t c = 0; c < grow; ++c) {
                for (int64_t off = 0; off < row; off += nrot) {
                    fwht_orthonormal_ref(fwht_f32.data() + size_t(c) * size_t(row) + size_t(off), nrot);
                }
            }
            float max_fp32_diff = 0.0f;
            for (size_t i = 0; i < ref_rot_f32.size(); ++i) {
                max_fp32_diff = std::max(max_fp32_diff, std::fabs(ref_rot_f32[i] - fwht_f32[i]));
            }
            if (max_fp32_diff >= 1e-5f) {
                std::fprintf(stderr, "FAIL: eq head_dim=%u %s FP32 Hadamard max_diff=%g (>= 1e-5)\n",
                        head_dim, kind == 0 ? "K" : "V", max_fp32_diff);
                ok = false;
            }

            std::vector<uint8_t> ref_q8(q8_row_bytes * grow);
            ggml_backend_tensor_get(out_q8, ref_q8.data(), 0, ref_q8.size());

            // Read live dynamically compressed Q8_0 data from layer 1.
            ggml_context_ptr vctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
            const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
            ggml_tensor * live_t = kind == 0 ? kv.get_k(vctx.get(), 1, grow, sinfo)
                                             : kv.get_v(vctx.get(), 1, grow, sinfo);
            std::vector<uint8_t> live_q8(q8_row_bytes * grow);
            ggml_backend_tensor_get(live_t, live_q8.data(), 0, live_q8.size());

            std::vector<float> ref_f32(size_t(row) * grow);
            std::vector<float> live_f32(size_t(row) * grow);
            for (uint32_t c = 0; c < grow; ++c) {
                traits->to_float(ref_q8.data()  + size_t(c) * q8_row_bytes, ref_f32.data()  + size_t(c) * size_t(row), row);
                traits->to_float(live_q8.data() + size_t(c) * q8_row_bytes, live_f32.data() + size_t(c) * size_t(row), row);
            }

            // Two independent FMA/butterfly FP32 reductions before Q8_0 rounding agree bit-for-bit
            // everywhere except possible +/-1 int8 step on an exact half-integer tie.
            double sum_sq = 0.0;
            size_t n_exact = 0;
            float max_diff = 0.0f;
            for (size_t i = 0; i < ref_f32.size(); ++i) {
                const float d = std::fabs(ref_f32[i] - live_f32[i]);
                max_diff = std::max(max_diff, d);
                sum_sq += double(d) * double(d);
                if (d < 1e-4f) {
                    ++n_exact;
                }
            }
            const double rms_diff = std::sqrt(sum_sq / double(ref_f32.size()));
            const double exact_frac = double(n_exact) / double(ref_f32.size());
            if (exact_frac < 0.995 || rms_diff >= 2e-3 || max_diff >= 0.05f) {
                std::fprintf(stderr, "FAIL: eq head_dim=%u %s exact=%.4f rms=%g max_diff=%g\n",
                        head_dim, kind == 0 ? "K" : "V", exact_frac, rms_diff, max_diff);
                ok = false;
            }
        }
    }
    return ok;
}

// Test 2: Mixed-layer state (layer 0 = F16, layer 1 = Q8_0+Hadamard) and end-to-end
// ggml_flash_attn_ext accuracy vs pure F16 reference across both converted and newly appended tokens.
bool test_mixed_layer_attention_accuracy(ggml_backend_t cpu) {
    bool ok = true;
    constexpr uint32_t n_layer  = 2;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 128;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 32;
    constexpr uint32_t n_append = 8;
    constexpr uint32_t n_used   = grow + n_append;
    constexpr uint32_t n_q      = 4;

    const size_t f16_layer_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
    const size_t q8_layer_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row);

    auto model = make_model(n_layer, n_head, head_dim, head_dim);
    llama_kv_cache kv_ref(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
            LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);
    llama_kv_cache kv_mix(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
            LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->dynamic_q8 = true;
    budget->host_limit = (f16_layer_row + q8_layer_row) * kv_size + 256;
    budget->synchronize = [](int32_t) {};
    ok = require(kv_mix.set_kv_spill(budget), "mix: budget accepted") && ok;

    // Populate prefix [0..grow) identically in both caches.
    for (int32_t il = 0; il < int32_t(n_layer); ++il) {
        std::vector<ggml_fp16_t> k_data(size_t(row) * grow);
        std::vector<ggml_fp16_t> v_data(size_t(row) * grow);
        for (size_t i = 0; i < k_data.size(); ++i) {
            k_data[i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 100003 + 11) * 0.4f);
            v_data[i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 200003 + 37) * 0.4f);
        }
        write_f16_layer_rows(kv_ref, 0, il, 0, grow, row, k_data);
        write_f16_layer_rows(kv_ref, 1, il, 0, grow, row, v_data);
        write_f16_layer_rows(kv_mix, 0, il, 0, grow, row, k_data);
        write_f16_layer_rows(kv_mix, 1, il, 0, grow, row, v_data);
    }

    // Grow both to 32: kv_ref stays F16/F16, kv_mix becomes layer 0 = F16, layer 1 = Q8_0+Hadamard.
    ok = require(kv_ref.grow_cells(kv_size) && kv_mix.grow_cells(kv_size), "mix: both caches grew to 32") && ok;
    ok = require(!kv_mix.is_layer_quantized(0) && kv_mix.is_layer_quantized(1),
                 "mix: layer 0 F16, layer 1 Q8_0") && ok;
    ok = require(kv_mix.get_k_rot(0) == nullptr && kv_mix.get_v_rot(0) == nullptr &&
                 kv_mix.get_k_rot(1) != nullptr && kv_mix.get_v_rot(1) != nullptr,
                 "mix: per-layer rotation pointers match layer quantization state") && ok;

    // Append new tokens [grow..n_used) via cpy_k/cpy_v (with per-layer Hadamard rotation in kv_mix),
    // mirroring llama-graph.cpp:build_attn for post-compression decoding.
    auto append_tokens = [&](const llama_kv_cache & kv, int32_t il,
                             const std::vector<float> & k_new, const std::vector<float> & v_new) {
        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, 128, false, false);
        ggml_context_ptr ctx(ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));

        ggml_tensor * k_cur = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, head_dim, n_head, n_append);
        ggml_tensor * v_cur = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, head_dim, n_head, n_append);
        ggml_tensor * idxs  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, n_append);
        ggml_set_input(k_cur);
        ggml_set_input(v_cur);
        ggml_set_input(idxs);

        ggml_tensor * k_in = k_cur;
        ggml_tensor * v_in = v_cur;
        if (ggml_tensor * kr = kv.get_k_rot(il)) {
            k_in = mul_mat_aux(ctx.get(), k_in, kr);
        }
        if (ggml_tensor * vr = kv.get_v_rot(il)) {
            v_in = mul_mat_aux(ctx.get(), v_in, vr);
        }

        const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
        ggml_tensor * ck = kv.cpy_k(ctx.get(), k_in, idxs, il, sinfo);
        ggml_tensor * cv = kv.cpy_v(ctx.get(), v_in, idxs, il, sinfo);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, ck);
        ggml_build_forward_expand(gf, cv);

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "mix: append graph allocated") && ok;
        std::vector<int64_t> idx_vals(n_append);
        for (uint32_t i = 0; i < n_append; ++i) {
            idx_vals[i] = int64_t(grow + i);
        }
        ggml_backend_tensor_set(k_cur, k_new.data(), 0, ggml_nbytes(k_cur));
        ggml_backend_tensor_set(v_cur, v_new.data(), 0, ggml_nbytes(v_cur));
        ggml_backend_tensor_set(idxs,  idx_vals.data(), 0, ggml_nbytes(idxs));
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                     "mix: append graph computed") && ok;
        ggml_backend_sched_free(sched);
    };

    for (int32_t il = 0; il < int32_t(n_layer); ++il) {
        std::vector<float> k_new(size_t(row) * n_append);
        std::vector<float> v_new(size_t(row) * n_append);
        for (size_t i = 0; i < k_new.size(); ++i) {
            k_new[i] = det_signal(int64_t(i) + il * 300007 + 71) * 0.4f;
            v_new[i] = det_signal(int64_t(i) + il * 400009 + 97) * 0.4f;
        }
        append_tokens(kv_ref, il, k_new, v_new);
        append_tokens(kv_mix, il, k_new, v_new);
    }

    // Run ggml_flash_attn_ext over [0..n_used) for each layer in both kv_ref and kv_mix.
    const float kq_scale = 1.0f / std::sqrt(float(head_dim));
    std::vector<ggml_fp16_t> mask_data(size_t(kv_size) * n_q, ggml_fp32_to_fp16(-INFINITY));
    for (uint32_t q_i = 0; q_i < n_q; ++q_i) {
        for (uint32_t c = 0; c < n_used; ++c) {
            mask_data[size_t(q_i) * kv_size + c] = ggml_fp32_to_fp16(0.0f);
        }
    }

    auto eval_layer_attn = [&](const llama_kv_cache & kv, int32_t il,
                               const std::vector<float> & q_data) -> std::vector<float> {
        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, 128, false, false);
        ggml_context_ptr ctx(ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));

        ggml_tensor * q_in = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, head_dim, n_head, n_q, 1);
        ggml_tensor * mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, kv_size, n_q, 1, 1);
        ggml_set_input(q_in);
        ggml_set_input(mask);

        ggml_tensor * q = q_in;
        if (ggml_tensor * kr = kv.get_k_rot(il)) {
            q = mul_mat_aux(ctx.get(), q, kr);
        }
        const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
        ggml_tensor * k = kv.get_k(ctx.get(), il, kv_size, sinfo);
        ggml_tensor * v = kv.get_v(ctx.get(), il, kv_size, sinfo);

        q = ggml_permute(ctx.get(), q, 0, 2, 1, 3);
        k = ggml_permute(ctx.get(), k, 0, 2, 1, 3);
        v = ggml_permute(ctx.get(), v, 0, 2, 1, 3);

        ggml_tensor * cur = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
        cur = ggml_reshape_2d(ctx.get(), cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
        if (ggml_tensor * vr = kv.get_v_rot(il)) {
            cur = mul_mat_aux(ctx.get(), cur, vr);
        }
        ggml_set_output(cur);

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, cur);
        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "mix: FA graph allocated") && ok;

        ggml_backend_tensor_set(q_in, q_data.data(), 0, ggml_nbytes(q_in));
        ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                     "mix: FA graph computed") && ok;

        std::vector<float> out(size_t(row) * n_q);
        ggml_backend_tensor_get(cur, out.data(), 0, ggml_nbytes(cur));
        ggml_backend_sched_free(sched);
        return out;
    };

    for (int32_t il = 0; il < int32_t(n_layer); ++il) {
        std::vector<float> q_data(size_t(row) * n_q);
        for (size_t i = 0; i < q_data.size(); ++i) {
            q_data[i] = det_signal(int64_t(i) + il * 500009 + 131) * 0.5f;
        }
        const auto ref_out = eval_layer_attn(kv_ref, il, q_data);
        const auto mix_out = eval_layer_attn(kv_mix, il, q_data);

        float max_diff = 0.0f;
        double dot = 0.0, n_ref = 0.0, n_mix = 0.0;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ref_out[i] - mix_out[i]));
            dot   += double(ref_out[i]) * double(mix_out[i]);
            n_ref += double(ref_out[i]) * double(ref_out[i]);
            n_mix += double(mix_out[i]) * double(mix_out[i]);
        }
        const double cosine = dot / (std::sqrt(n_ref) * std::sqrt(n_mix));
        if (il == 0) {
            if (max_diff != 0.0f) {
                std::fprintf(stderr, "FAIL: mix layer 0 (F16) max_diff=%g (expected 0)\n", max_diff);
                ok = false;
            }
        } else {
            if (max_diff >= 1.5e-2f || cosine <= 0.999) {
                std::fprintf(stderr, "FAIL: mix layer 1 (Q8_0+Hadamard) max_diff=%g cosine=%.8f\n",
                        max_diff, cosine);
                ok = false;
            }
        }
    }
    return ok;
}

// Test 3: Full 4-tier progression (VRAM F16 -> VRAM Q8_0 -> Host RAM Q8_0 -> SSD Q8_0 -> VRAM Q8_0)
// plus reactive dynamic Q8_0 compression on commit() refusal and spill_one_device_layer().
bool test_four_tier_progression(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim); // 128
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;

    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);  // 512 B/cell/layer
    const size_t q8_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row); // 272 B/cell/layer (~53.1% of F16)

    using T = llama_kv_cache::kv_tier;

    // 3a. Budget-driven 4-tier progression.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        budget->resident_cells  = grow;
        // VRAM limit = 40,960 B:
        //  - n=16: 4 F16 = 32,768 B <= 40,960 -> 4 RESIDENT F16 (0 Q8_0, 0 spilled)
        //  - n=32: 4 F16 = 65,536 B > 40,960, 4 Q8_0 = 34,816 B <= 40,960 -> 4 RESIDENT Q8_0 (0 spilled!)
        //  - n=64: stage_res = 33,024 -> cap = 7,936 < 17,408 -> all 4 Q8_0 layers spill off VRAM
        budget->device_limit[&gpu.device]  = 40960;
        budget->device_shared[&gpu.device] = false;
        // Host limit = 38,000 B:
        //  - n=64: mask = 256 -> cap = 37,744 -> 2 Q8_0 layers (34,816 B) fit in HOST, 2 Q8_0 layers in SSD!
        //    (F16 layers at 32,768 B each could only fit 1 in HOST.)
        budget->host_limit  = 38000;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "4tier: budget accepted") && ok;
        ok = require(budget->device_used[&gpu.device] == n_layer * grow * f16_row,
                     "4tier: initial VRAM matches 4 F16 layers") && ok;

        std::vector<std::vector<ggml_fp16_t>> orig_k(n_layer, std::vector<ggml_fp16_t>(size_t(row) * grow));
        std::vector<std::vector<ggml_fp16_t>> orig_v(n_layer, std::vector<ggml_fp16_t>(size_t(row) * grow));
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (size_t i = 0; i < orig_k[il].size(); ++i) {
                orig_k[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 40009 + 3));
                orig_v[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 50021 + 7));
            }
            write_f16_layer_rows(kv, 0, int32_t(il), 0, grow, row, orig_k[il]);
            write_f16_layer_rows(kv, 1, int32_t(il), 0, grow, row, orig_v[il]);
        }

        // Tier 1 -> Tier 2: grow 16 -> 32 compresses VRAM F16 -> VRAM Q8_0 with ZERO Host/SSD spill.
        const uint32_t gen0 = kv.get_generation();
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "4tier: grew 16 -> 32") && ok;
        ok = require(kv.get_generation() > gen0, "4tier: generation bumped on F16 -> Q8_0") && ok;
        ok = require(kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == n_layer &&
                     spilled_count == 0 && budget->host_used == 0 && !kv.has_ssd_backing(),
                     "4tier: all 4 layers stayed RESIDENT on GPU in Q8_0 with zero Host/SSD spill") && ok;
        ok = require(budget->device_used[&gpu.device] == n_layer * (2 * grow) * q8_row,
                     "4tier: VRAM accounting dropped ~47% to exact Q8_0 bytes") && ok;

        auto verify_prefix_values = [&](const char * label) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const auto k_rec = dequant_layer_to_unrotated_f32(kv, 0, int32_t(il), grow, row);
                const auto v_rec = dequant_layer_to_unrotated_f32(kv, 1, int32_t(il), grow, row);
                float max_err = 0.0f;
                for (size_t i = 0; i < k_rec.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(k_rec[i] - ggml_fp16_to_fp32(orig_k[il][i])));
                    max_err = std::max(max_err, std::fabs(v_rec[i] - ggml_fp16_to_fp32(orig_v[il][i])));
                }
                if (max_err >= 0.05f) {
                    std::fprintf(stderr, "FAIL: 4tier %s layer %u max_err=%g\n", label, il, max_err);
                    ok = false;
                }
            }
        };
        verify_prefix_values("after VRAM F16->Q8_0");

        // Tier 2 -> Tier 3 & 4: grow 32 -> 64 spills Q8_0 layers to Host RAM (2 layers) and SSD (2 layers).
        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "4tier: grew 32 -> 64") && ok;
        ok = require(kv.get_layer_tier(0) == T::HOST && kv.get_layer_tier(1) == T::HOST &&
                     kv.get_layer_tier(2) == T::SSD  && kv.get_layer_tier(3) == T::SSD,
                     "4tier: monotonic HOST(0,1) + SSD(2,3) tier placement") && ok;
        ok = require(kv.get_n_layers_quantized() == n_layer &&
                     kv.get_layer_type_k(0) == GGML_TYPE_Q8_0 && kv.get_layer_type_k(3) == GGML_TYPE_Q8_0,
                     "4tier: HOST and SSD layers stay Q8_0") && ok;
        ok = require(budget->device_used[&gpu.device] == 0 &&
                     budget->host_used == 2 * (4 * grow) * q8_row &&
                     kv.has_ssd_backing() && spilled_count == int32_t(n_layer),
                     "4tier: HOST uses Q8_0 bytes and SSD backing active") && ok;
        verify_prefix_values("after Q8_0 -> HOST/SSD");

        // Trim 64 -> 32: all 4 Q8_0 layers promote back to RESIDENT on GPU, SSD backing released.
        kv.trim_cells(2 * grow);
        ok = require(kv.get_size() == 2 * grow &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == n_layer &&
                     spilled_count == 0 && budget->host_used == 0 && !kv.has_ssd_backing(),
                     "4tier: trim 64 -> 32 promoted all 4 Q8_0 layers back to VRAM and released SSD") && ok;
        ok = require(budget->device_used[&gpu.device] == n_layer * (2 * grow) * q8_row,
                     "4tier: VRAM accounting accurate after promotion") && ok;
        verify_prefix_values("after trim 64->32 promote");
    }

    // 3b. Reactive dynamic Q8_0 compression on commit() refusal and spill_one_device_layer()
    //     compresses RESIDENT F16 -> RESIDENT Q8_0 BEFORE spilling any layer to Host RAM.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        // Live commit cap allows 4 Q8_0 layers growing by 16 cells (4 * 16 * 272 = 17,408 B),
        // but refuses 4 F16 layers growing by 16 cells (4 * 16 * 512 = 32,768 B).
        const size_t live_delta_cap = n_layer * grow * q8_row + 512;
        int refusals = 0;
        kv.set_commit([&](size_t /*host_b*/, size_t dev_b, bool /*restoring*/, const std::function<bool()> & alloc) {
            if (dev_b > live_delta_cap) {
                ++refusals;
                return false;
            }
            return alloc();
        });

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill = true;
        budget->host_buft  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8 = true;
        budget->device_limit[&gpu.device]  = size_t(1) << 20;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit = size_t(1) << 20;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "reactive: budget accepted") && ok;
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow,
                     "reactive: growth rescued by dynamic Q8_0 compression") && ok;
        ok = require(refusals >= 1 && kv.get_n_layers_quantized() == n_layer &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer && spilled_count == 0,
                     "reactive: compressed all 4 layers to RESIDENT Q8_0 without spilling to Host") && ok;

        // Now all 4 layers are already Q8_0 -> spill_one_device_layer() spills layer 3 to HOST Q8_0.
        ok = require(kv.spill_one_device_layer(), "reactive: spill_one_device_layer succeeded") && ok;
        ok = require(kv.get_layer_tier(3) == T::HOST && kv.is_layer_quantized(3) && spilled_count == 1,
                     "reactive: spill_one_device_layer spilled Q8_0 layer 3 to HOST") && ok;
    }

    return ok;
}

// Test 4: clear() and seq_rm() + trim_cells() restore dynamically compressed layers cleanly to F16.
bool test_clear_and_seq_rm_restore(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;

    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
    using T = llama_kv_cache::kv_tier;

    auto model = make_model(n_layer, n_head, head_dim, head_dim);
    llama_vocab vocab;
    llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
            LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->dynamic_q8      = true;
    budget->device_limit[&gpu.device]  = 40960;
    budget->device_shared[&gpu.device] = false;
    budget->host_limit  = 38000;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    ok = require(kv.set_kv_spill(budget), "restore: budget accepted") && ok;

    // Part A: grow to 64 (HOST+SSD Q8_0), call clear(true), then trim_cells(grow).
    ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(grow)), "restore A: applied initial tokens") && ok;
    ok = require(kv.grow_cells(4 * grow), "restore A: grew to 64 (HOST+SSD Q8_0)") && ok;
    ok = require(kv.get_n_layers_quantized() == n_layer, "restore A: all 4 layers quantized") && ok;

    const uint32_t gen_before_clear = kv.get_generation();
    kv.clear(true);
    // clear() must never shrink get_size() (keeps trim_cells explicit for prefill/hybrid-idx sync).
    ok = require(kv.get_size() == 4 * grow, "restore A: clear() preserved cell capacity before trim_cells") && ok;
    kv.trim_cells(grow);
    ok = require(kv.get_size() == grow &&
                 kv.get_n_layers_quantized() == 0 &&
                 kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                 spilled_count == 0 && !kv.has_ssd_backing(),
                 "restore A: clear() + trim_cells() restored all 4 layers to RESIDENT F16") && ok;
    ok = require(kv.get_generation() > gen_before_clear, "restore A: generation bumped") && ok;
    ok = require(budget->device_used[&gpu.device] == n_layer * grow * f16_row && budget->host_used == 0,
                 "restore A: budget accounting matches 4 F16 layers at grow") && ok;
    for (uint32_t il = 0; il < n_layer; ++il) {
        ok = require(kv.get_layer_type_k(int32_t(il)) == GGML_TYPE_F16 &&
                     kv.get_layer_type_v(int32_t(il)) == GGML_TYPE_F16 &&
                     kv.get_k_rot(int32_t(il)) == nullptr && kv.get_v_rot(int32_t(il)) == nullptr,
                     "restore A: layer restored to F16 with null rotation tensors") && ok;
    }

    // Part B: direct clear(true) when cur_n fits F16 immediately (e.g., trim_cells first or generous room).
    ok = require(kv.grow_cells(2 * grow) && kv.get_n_layers_quantized() == n_layer,
                 "restore B: grew to 32 (RESIDENT Q8_0)") && ok;
    kv.trim_cells(grow); // still Q8_0 because cache was not cleared yet (cells_emptied == false)
    ok = require(kv.get_n_layers_quantized() == n_layer,
                 "restore B: trim_cells without clear keeps Q8_0 intact") && ok;
    const uint32_t gen_b = kv.get_generation();
    kv.clear(true);
    ok = require(kv.get_n_layers_quantized() == 0 && kv.get_generation() > gen_b &&
                 kv.get_k_rot(0) == nullptr && kv.get_v_rot(0) == nullptr &&
                 budget->device_used[&gpu.device] == n_layer * grow * f16_row,
                 "restore B: clear(true) at grow immediately restored all layers to RESIDENT F16") && ok;

    // Part C: llama-server slot reuse flow (apply_tokens -> grow -> seq_rm(0, -1, -1) -> trim_cells).
    ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(grow)), "restore C: applied tokens") && ok;
    ok = require(kv.grow_cells(2 * grow) && kv.get_n_layers_quantized() == n_layer,
                 "restore C: compressed to RESIDENT Q8_0 at 32") && ok;
    ok = require(kv.seq_rm(0, -1, -1), "restore C: seq_rm emptied sequence") && ok;
    kv.trim_cells(grow);
    ok = require(kv.get_size() == grow && kv.get_n_layers_quantized() == 0 &&
                 kv.get_k_rot(0) == nullptr && kv.get_v_rot(0) == nullptr &&
                 budget->device_used[&gpu.device] == n_layer * grow * f16_row,
                 "restore C: seq_rm to empty + trim_cells restored all layers to RESIDENT F16") && ok;

    return ok;
}

// Test 5: state_write / state_check / state_read checkpoint round-trips across dynamic Q8_0 <-> F16.
bool test_state_checkpoint_roundtrip() {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 128;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 32;
    constexpr uint32_t n_tokens = 12;

    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
    const size_t q8_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row);

    auto model = make_model(n_layer, n_head, head_dim, head_dim);
    llama_vocab vocab;
    llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
            LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->dynamic_q8 = true;
    // At n=32: 2 F16 + 2 Q8_0 layers fit -> layers 0,1 stay F16, layers 2,3 compress to Q8_0!
    budget->host_limit = (2 * f16_row + 2 * q8_row) * kv_size + 512;
    budget->synchronize = [](int32_t) {};
    ok = require(kv.set_kv_spill(budget), "state: budget accepted") && ok;

    ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(n_tokens)), "state: applied 12 tokens") && ok;

    std::vector<std::vector<ggml_fp16_t>> orig_k(n_layer, std::vector<ggml_fp16_t>(size_t(row) * n_tokens));
    std::vector<std::vector<ggml_fp16_t>> orig_v(n_layer, std::vector<ggml_fp16_t>(size_t(row) * n_tokens));
    for (uint32_t il = 0; il < n_layer; ++il) {
        for (size_t i = 0; i < orig_k[il].size(); ++i) {
            orig_k[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 70001 + 5));
            orig_v[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 80021 + 9));
        }
        write_f16_layer_rows(kv, 0, int32_t(il), 0, n_tokens, row, orig_k[il]);
        write_f16_layer_rows(kv, 1, int32_t(il), 0, n_tokens, row, orig_v[il]);
    }

    // Save pure-F16 checkpoint first.
    io_vector saved_f16;
    kv.state_write(saved_f16, 0, 0);

    // Grow to 32 -> layers 0,1 stay F16, layers 2,3 become Q8_0+Hadamard.
    ok = require(kv.grow_cells(kv_size), "state: grew to 32") && ok;
    ok = require(!kv.is_layer_quantized(0) && !kv.is_layer_quantized(1) &&
                 kv.is_layer_quantized(2)  && kv.is_layer_quantized(3),
                 "state: mixed 2 F16 + 2 Q8_0 layers") && ok;

    // Save mixed F16+Q8_0 checkpoint.
    io_vector saved_mixed;
    kv.state_write(saved_mixed, 0, 0);
    ok = require(saved_mixed.data.size() < saved_f16.data.size(),
                 "state: mixed Q8_0 checkpoint is smaller than pure F16 checkpoint") && ok;

    // Direction A: clear + trim back to pure F16, then state_check + state_read the mixed checkpoint!
    kv.clear(true);
    kv.trim_cells(grow);
    ok = require(kv.get_n_layers_quantized() == 0, "state A: cache restored to pure F16") && ok;

    {
        llama_state_rows rows;
        llama_state_format_reader checker(nullptr, saved_mixed.data.size(), saved_mixed.data.data(), &rows);
        kv.state_check(checker, 0);
        ok = require(checker.n_bytes() == saved_mixed.data.size() && rows[&kv] == n_tokens,
                     "state A: state_check accepted mixed checkpoint into pure F16 cache") && ok;
    }
    {
        io_reader reader(saved_mixed.data);
        kv.state_read(reader, 0, 0);
        ok = require(reader.n_bytes() == saved_mixed.data.size(), "state A: consumed entire mixed checkpoint") && ok;
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto k_rec = dequant_layer_to_unrotated_f32(kv, 0, int32_t(il), n_tokens, row);
        const auto v_rec = dequant_layer_to_unrotated_f32(kv, 1, int32_t(il), n_tokens, row);
        float max_err = 0.0f;
        for (size_t i = 0; i < k_rec.size(); ++i) {
            max_err = std::max(max_err, std::fabs(k_rec[i] - ggml_fp16_to_fp32(orig_k[il][i])));
            max_err = std::max(max_err, std::fabs(v_rec[i] - ggml_fp16_to_fp32(orig_v[il][i])));
        }
        if (il < 2) {
            ok = require(max_err == 0.0f, "state A: F16 layers round-tripped bitwise") && ok;
        } else if (max_err >= 0.05f) {
            std::fprintf(stderr, "FAIL: state A layer %u Q8_0->F16 max_err=%g\n", il, max_err);
            ok = false;
        }
    }

    // Direction B: grow to 32 (now mixed 2 F16 + 2 Q8_0), then state_check + state_read the pure F16 checkpoint!
    ok = require(kv.grow_cells(kv_size) && kv.get_n_layers_quantized() == 2,
                 "state B: cache in mixed 2 F16 + 2 Q8_0 state") && ok;
    {
        llama_state_rows rows;
        llama_state_format_reader checker(nullptr, saved_f16.data.size(), saved_f16.data.data(), &rows);
        kv.state_check(checker, 0);
        ok = require(checker.n_bytes() == saved_f16.data.size() && rows[&kv] == n_tokens,
                     "state B: state_check accepted pure F16 checkpoint into mixed cache") && ok;
    }
    {
        io_reader reader(saved_f16.data);
        kv.state_read(reader, 0, 0);
        ok = require(reader.n_bytes() == saved_f16.data.size(), "state B: consumed entire F16 checkpoint") && ok;
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto k_rec = dequant_layer_to_unrotated_f32(kv, 0, int32_t(il), n_tokens, row);
        const auto v_rec = dequant_layer_to_unrotated_f32(kv, 1, int32_t(il), n_tokens, row);
        float max_err = 0.0f;
        for (size_t i = 0; i < k_rec.size(); ++i) {
            max_err = std::max(max_err, std::fabs(k_rec[i] - ggml_fp16_to_fp32(orig_k[il][i])));
            max_err = std::max(max_err, std::fabs(v_rec[i] - ggml_fp16_to_fp32(orig_v[il][i])));
        }
        if (il < 2) {
            ok = require(max_err == 0.0f, "state B: F16 layers exact") && ok;
        } else if (max_err >= 0.05f) {
            std::fprintf(stderr, "FAIL: state B layer %u F16->Q8_0 max_err=%g\n", il, max_err);
            ok = false;
        }
    }

    return ok;
}

// Test 6: Conservative eligibility guards, opt-out knobs, memory_breakdown_dynamic_q8,
// and end-to-end llama_context::fit_context dynamic Q8_0 admission + numeric 4096 unaffected check.
bool test_ineligible_caches_and_fit_context() {
    bool ok = true;
    constexpr uint32_t grow    = 16;
    constexpr uint32_t kv_size = 32;

    auto make_budget = [](bool dyn_q8 = true) {
        auto b = std::make_shared<llama_kv_spill_budget>();
        b->dynamic_q8 = dyn_q8;
        b->host_limit = 1024;
        b->synchronize = [](int32_t) {};
        return b;
    };

    auto check_ineligible = [&](const char * label, uint32_t hdk, uint32_t hdv,
                                ggml_type tk, ggml_type tv, bool v_trans, bool is_mla,
                                bool budget_dyn_q8 = true) {
        auto model = make_model(2, 2, hdk, hdv);
        if (is_mla) {
            model->hparams.n_embd_head_k_mla_impl = hdk;
            model->hparams.n_embd_head_v_mla_impl = hdv;
        }
        llama_kv_cache kv(*model, tk, tv, v_trans, /*offload*/ false, /*unified*/ true,
                kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);
        auto b = make_budget(budget_dyn_q8);
        (void) kv.set_kv_spill(b);
        if (kv.get_can_dynamic_q8()) {
            std::fprintf(stderr, "FAIL: ineligible case '%s' reported get_can_dynamic_q8() == true\n", label);
            ok = false;
        }
        if (budget_dyn_q8 && !kv.memory_breakdown_dynamic_q8().empty()) {
            std::fprintf(stderr, "FAIL: ineligible case '%s' returned non-empty memory_breakdown_dynamic_q8\n", label);
            ok = false;
        }
    };

    check_ineligible("head_dim=80 (not multiple of 64)",  80,  80, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false);
    check_ineligible("head_dim=192 (unsupported CUDA FA)", 192, 192, GGML_TYPE_F16, GGML_TYPE_F16, false, false);
    check_ineligible("head_dim=512 (> 256)",             512, 512, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false);
    check_ineligible("non-square head_dim (128 vs 64)",  128,  64, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false);
    check_ineligible("v_trans=true (non-FA)",             64,  64, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  false);
    check_ineligible("already quantized Q8_0",            64,  64, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false);
    check_ineligible("F32 KV cache",                      64,  64, GGML_TYPE_F32,  GGML_TYPE_F32,  false, false);
    check_ineligible("MLA (no V store)",                  64,  64, GGML_TYPE_F16,  GGML_TYPE_F16,  false, true);
    check_ineligible("budget->dynamic_q8=false",          64,  64, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false, false);

    // Env opt-out: LLAMA_KV_DYNAMIC_Q8=0.
    {
        scoped_env env("LLAMA_KV_DYNAMIC_Q8", "0");
        check_ineligible("LLAMA_KV_DYNAMIC_Q8=0", 64, 64, GGML_TYPE_F16, GGML_TYPE_F16, false, false);
    }

    // Env opt-out: LLAMA_ATTN_ROT_DISABLE=1.
    {
        scoped_env env("LLAMA_ATTN_ROT_DISABLE", "1");
        check_ineligible("LLAMA_ATTN_ROT_DISABLE=1", 64, 64, GGML_TYPE_F16, GGML_TYPE_F16, false, false);
    }

    // Eligible cache returns ~53% size in memory_breakdown_dynamic_q8().
    // Use 256 cells (128 KiB F16 per store) so committed sizes match exact tensor sizes on 4/16/64 KiB OS pages.
    {
        auto model = make_model(2, 2, 128, 128);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, /*kv_size*/ 256, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", /*n_grow*/ 256);
        const auto mb_f16 = kv.memory_breakdown();
        const auto mb_q8  = kv.memory_breakdown_dynamic_q8();
        size_t sum_f16 = 0, sum_q8 = 0;
        for (const auto & [b, s] : mb_f16) { (void) b; sum_f16 += s; }
        for (const auto & [b, s] : mb_q8)  { (void) b; sum_q8  += s; }
        ok = require(sum_q8 > 0 && sum_q8 * 100 < sum_f16 * 56 && sum_q8 * 100 > sum_f16 * 50,
                     "elig: memory_breakdown_dynamic_q8 is ~53% of F16") && ok;
    }

    // End-to-end llama_context::fit_context with fake unified GPU (24 MiB free):
    //   - 4 layers, head_dim=64, n_head_kv=2, F16:
    //     8192 F16 = 16 MiB (fits), 16384 F16 = 32 MiB (does NOT fit),
    //     16384 Q8_0 = 17 MiB (fits!), 24576 Q8_0 = 25.5 MiB (does NOT fit).
    //   - With n_ctx=0 and NO spill_directory: fit_context must admit 16384 via dynamic Q8_0,
    //     start 100% lossless in F16 at 4096 cells, and compress to RESIDENT Q8_0 when grown to 16384.
    //   - With explicit n_ctx=4096 (numeric benchmark case): stays 100% lossless F16 with no spill budget.
    {
        constexpr uint32_t n_train = 32768;
        fake_fit_gpu igpu("FakeDynQ8UnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(24) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&igpu.device, 4, n_train);
        char err[256] = {};
        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
            llama_ssd_options_create(nullptr, nullptr, 0, nullptr, err, sizeof(err)),
            llama_ssd_options_free);

        ok = require(model != nullptr && opts != nullptr, "fit: tiny llama and SSD options created") && ok;
        if (model && opts) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 512;
            cp.n_ubatch        = 512;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "fit: context created for dynamic Q8_0 admission") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == 16384,
                             "fit: admitted 16384 cells (2x F16 capacity) purely via dynamic Q8_0") && ok;
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr && kv->get_can_dynamic_q8() && kv->get_n_layers_quantized() == 0,
                             "fit: starts 100% lossless F16 before exceeding VRAM F16 capacity") && ok;
                if (kv) {
                    ok = require(kv->grow_cells(16384) && kv->get_size() == 16384,
                                 "fit: grew to 16384 cells") && ok;
                    ok = require(kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 4 &&
                                 kv->get_n_layers_quantized() > 0 && !kv->has_ssd_backing(),
                                 "fit: dynamically compressed layers in-place to RESIDENT Q8_0 with zero spill") && ok;
                }
            }

            // Short context (4096, numeric benchmark): completely unaffected, no spill budget armed.
            cp.n_ctx = 4096;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_short(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx_short != nullptr, "fit: 4096 context created") && ok;
            if (ctx_short) {
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx_short->get_memory());
                ok = require(kv != nullptr && !kv->get_can_dynamic_q8() && kv->get_n_layers_quantized() == 0,
                             "fit: 4096 context stays pure F16 with dynamic Q8_0 un-armed") && ok;
            }
        }
    }

    return ok;
}

// Test 7: KV <-> expert-cache VRAM/host quota coordination:
//   7a. llama_kv_soft_q8_limit formula invariants (dense, full-fit, partial-fit, tight held, monotonicity).
//   7b. Proactive device_q8_limit on discrete GPU compresses F16 -> Q8_0 in-place with zero premature spill.
//   7c. Proactive host_q8_limit on shared-memory / UMA GPU compresses F16 -> Q8_0 before cannibalizing RAM cache.
//   7d. compress_one_device_f16_layer() and defer_homes_evict protocol protect homed experts before eviction.
bool test_quota_coordination_and_proactive_q8(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;

    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);  // 512 B/cell/layer
    const size_t q8_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row); // 272 B/cell/layer
    using T = llama_kv_cache::kv_tier;

    // 7a. Formula invariants for llama_kv_soft_q8_limit.
    {
        constexpr size_t GiB = size_t(1) << 30;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 0, 0) == SIZE_MAX,
                     "7a: dense non-streaming (demand=0, held=0) returns SIZE_MAX") && ok;
        ok = require(llama_kv_soft_q8_limit(SIZE_MAX, 40 * GiB, 10 * GiB) == SIZE_MAX,
                     "7a: unlimited hard_limit returns SIZE_MAX") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 8 * GiB, 8 * GiB) == 8 * GiB,
                     "7a: full-fit surplus protects all 8 GiB held") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 40 * GiB, 0) == 4 * GiB,
                     "7a: partial-fit MoE protects 75% (12 GiB) for vram-tier/cache, leaving 4 GiB soft F16 cap") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 14 * GiB, 14 * GiB) == 2 * GiB,
                     "7a: tight full-fit held weights protect all 14 GiB held (> 75%)") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 20 * GiB, 18 * GiB) == 0,
                     "7a: held > hard clamps safely to 0 without underflow") && ok;

        // Monotonically non-increasing in demand (at fixed held=0) and in held (at fixed demand=10 GiB).
        size_t prev = 16 * GiB;
        for (size_t d = 1; d <= 32; ++d) {
            const size_t cur = llama_kv_soft_q8_limit(16 * GiB, d * GiB, 0);
            ok = require(cur <= prev, "7a: soft limit monotonically non-increasing in demand") && ok;
            prev = cur;
        }
        prev = 16 * GiB;
        for (size_t h = 0; h <= 20; ++h) {
            const size_t cur = llama_kv_soft_q8_limit(16 * GiB, 10 * GiB, h * GiB);
            ok = require(cur <= prev, "7a: soft limit monotonically non-increasing in held") && ok;
            prev = cur;
        }
    }

    // 7b. Proactive device_q8_limit on discrete GPU:
    //     hard device_limit = 80,000 B; soft device_q8_limit = 40,000 B (protecting 40,000 B for hot experts).
    //     - n=16: 4 F16 = 32,768 <= 40,000 -> lossless F16.
    //     - n=32: 4 F16 = 65,536 > 40,000 (yet <= 80,000 hard) -> proactive VRAM F16 -> VRAM Q8_0 (34,816 B), 0 spill!
    //     - n=64: 4 Q8  = 69,632 > 40,000 (yet <= 80,000 hard) -> stays 100% RESIDENT Q8_0, 0 premature HOST/SSD spill!
    //     - clear() at n=64: 131,072 > 40,000 -> no thrash back to F16; trim_cells(16) -> restores lossless F16!
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        budget->device_limit[&gpu.device]    = 80000;
        budget->device_q8_limit[&gpu.device] = 40000;
        budget->device_shared[&gpu.device]   = false;
        budget->host_limit                   = 200000;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "7b: discrete soft-quota budget accepted") && ok;
        ok = require(kv.get_n_layers_quantized() == 0, "7b: starts pure F16 at n=16 <= soft") && ok;

        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "7b: grew 16 -> 32") && ok;
        ok = require(kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == n_layer &&
                     spilled_count == 0 && budget->host_used == 0 && !kv.has_ssd_backing() &&
                     budget->device_used[&gpu.device] == n_layer * (2 * grow) * q8_row,
                     "7b: soft quota proactively compressed F16 -> Q8_0 in-place with zero spill") && ok;

        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "7b: grew 32 -> 64") && ok;
        ok = require(kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == n_layer &&
                     spilled_count == 0 && budget->host_used == 0 && !kv.has_ssd_backing(),
                     "7b: above soft but <= hard stays RESIDENT Q8_0 with zero premature Host/SSD spill") && ok;

        kv.clear(true);
        ok = require(kv.get_n_layers_quantized() == n_layer,
                     "7b: clear() at n=64 does not thrash back to F16 above soft limit") && ok;
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow && kv.get_n_layers_quantized() == 0 &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     budget->device_used[&gpu.device] == n_layer * grow * f16_row,
                     "7b: trim_cells(16) restored lossless RESIDENT F16 once below soft limit") && ok;
    }

    // 7c. Proactive host_q8_limit on shared-memory / UMA GPU (device_limit == SIZE_MAX).
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = false;
        budget->dynamic_q8                 = true;
        budget->device_limit[&gpu.device]  = SIZE_MAX;
        budget->device_shared[&gpu.device] = true;
        budget->host_limit                 = 80000;
        budget->host_q8_limit              = 40000;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "7c: UMA soft-quota budget accepted") && ok;
        ok = require(kv.grow_cells(2 * grow) && kv.get_n_layers_quantized() == n_layer &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer && spilled_count == 0 && !kv.has_ssd_backing(),
                     "7c: UMA host_q8_limit compressed F16 -> Q8_0 in-place with zero SSD spill") && ok;
        ok = require(kv.grow_cells(4 * grow) && kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     spilled_count == 0 && !kv.has_ssd_backing(),
                     "7c: UMA above host_q8_limit but <= host_limit stays RESIDENT Q8_0") && ok;
        kv.clear(true);
        ok = require(kv.get_n_layers_quantized() == n_layer, "7c: UMA clear() at n=64 does not thrash F16") && ok;
        kv.trim_cells(grow);
        ok = require(kv.get_n_layers_quantized() == 0 && budget->host_used == n_layer * grow * f16_row,
                     "7c: UMA trim_cells(16) cleanly restored lossless F16") && ok;
    }

    // 7d. compress_one_device_f16_layer() order and defer_homes_evict protocol.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = true;
        budget->device_limit[&gpu.device]  = size_t(1) << 20;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = size_t(1) << 20;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "7d: budget accepted") && ok;
        ok = require(kv.has_compressible_device_f16_layers(), "7d: has compressible F16 layers") && ok;
        for (int32_t expected_il = int32_t(n_layer) - 1; expected_il >= 0; --expected_il) {
            ok = require(kv.compress_one_device_f16_layer(), "7d: compress_one_device_f16_layer succeeded") && ok;
            ok = require(kv.is_layer_quantized(expected_il) && kv.get_layer_tier(expected_il) == T::RESIDENT,
                         "7d: compressed highest-index F16 layer in-place") && ok;
        }
        ok = require(!kv.has_compressible_device_f16_layers() && !kv.compress_one_device_f16_layer() && spilled_count == 0,
                     "7d: stops cleanly when 0 F16 layers remain without spilling off GPU") && ok;
    }

    {
        // Simulate commit_cb with GPU-homed experts: grow 16->32 fails under F16 delta (32,768 B)
        // when live_cap = 20,000 B; commit_cb checks budget->defer_homes_evict and refuses WITHOUT
        // evicting homed experts -> grow_cells compresses to Q8_0 (17,408 B <= 20,000 B) with 0 evictions!
        // Then grow 32->64 (34,816 B > 20,000 B): defer_homes_evict is false (0 F16 left), so commit_cb
        // evicts one homed expert layer (raising live_cap by 20,000 B) and growth succeeds!
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = true;
        budget->device_limit[&gpu.device]  = size_t(1) << 20;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = size_t(1) << 20;

        size_t live_cap = 20000;
        int homed_experts = 2;
        int deferred_calls = 0;
        kv.set_commit([&](size_t /*h*/, size_t d, bool /*r*/, const std::function<bool()> & alloc) {
            if (d <= live_cap) {
                return alloc();
            }
            if (d > 0 && budget->defer_homes_evict) {
                ++deferred_calls;
                return false;
            }
            while (homed_experts > 0 && d > live_cap) {
                --homed_experts;
                live_cap += 20000;
            }
            return d <= live_cap ? alloc() : false;
        });

        ok = require(kv.set_kv_spill(budget), "7d-defer: budget accepted") && ok;
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "7d-defer: grew 16 -> 32") && ok;
        ok = require(deferred_calls >= 1 && homed_experts == 2 && !budget->defer_homes_evict &&
                     kv.get_n_layers_quantized() == n_layer && kv.get_n_layers_in_tier(T::RESIDENT) == n_layer,
                     "7d-defer: compressed KV to Q8_0 with ZERO homed expert evictions") && ok;

        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "7d-defer: grew 32 -> 64") && ok;
        ok = require(homed_experts == 1 && !budget->defer_homes_evict &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer,
                     "7d-defer: once 0 F16 layers remain, evicted 1 homed expert to keep Q8_0 KV resident") && ok;
    }

    return ok;
}

// Test 8: Back-to-back SSD Q8_0 retention across empty-cache reset, in-place spilled F16 -> Q8_0
// compression during growth and recovery, and spill_one_device_layer() stopping at RESIDENT == 0.
bool test_ssd_q8_retention_and_recovery(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;
    using T = llama_kv_cache::kv_tier;

    // 8a + 8d: seq_rm + fit_cells(same size) and clear(true) at large cur_n keep SSD layers Q8_0,
    // and spill_one_device_layer() does not churn HOST -> SSD once RESIDENT == 0.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_vocab vocab;
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        budget->device_limit[&gpu.device]  = 40960;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 38000;
        ok = require(kv.set_kv_spill(budget), "8a: budget accepted") && ok;

        ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(grow)), "8a: applied tokens") && ok;
        ok = require(kv.grow_cells(4 * grow), "8a: grew to 64 (HOST+SSD Q8_0)") && ok;
        ok = require(kv.get_n_layers_in_tier(T::RESIDENT) == 0 &&
                     kv.get_n_layers_in_tier(T::HOST) == 2 &&
                     kv.get_n_layers_in_tier(T::SSD) == 2 &&
                     kv.get_n_layers_quantized() == n_layer,
                     "8a: expected 0/2/2 Q8_0 tiers at 64") && ok;

        // 8d: spill_one_device_layer() must return false when RESIDENT == 0 instead of evicting HOST -> SSD.
        ok = require(!kv.spill_one_device_layer(), "8d: spill_one_device_layer returns false at RESIDENT==0") && ok;
        ok = require(kv.get_n_layers_in_tier(T::HOST) == 2 && kv.get_n_layers_in_tier(T::SSD) == 2,
                     "8d: HOST layers untouched when RESIDENT==0") && ok;

        // Back-to-back large prompt (cache_prompt=false): seq_rm [0, end) + fit_cells(64).
        ok = require(kv.seq_rm(0, -1, -1), "8a: seq_rm emptied") && ok;
        ok = require(kv.fit_cells(4 * grow), "8a: fit_cells(64) succeeded") && ok;
        ok = require(kv.get_n_layers_in_tier(T::SSD) == 2 && kv.get_n_layers_quantized() == n_layer,
                     "8a: SSD and HOST layers remained Q8_0 on same-size fit_cells (no F16 staging inflation)") && ok;

        // clear(true) at 64 also must not decompress SSD layers back to F16.
        kv.clear(true);
        ok = require(kv.get_n_layers_in_tier(T::SSD) == 2 && kv.get_n_layers_quantized() == n_layer,
                     "8a: clear(true) at 64 kept SSD layers Q8_0") && ok;

        // Shrinking to 16 promotes all layers (including SSD Q8_0) cleanly back to RESIDENT F16.
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == 0 &&
                     !kv.has_ssd_backing(),
                     "8a: trim_cells(16) promoted SSD Q8_0 directly to RESIDENT F16") && ok;
    }

    // 8b: Partial trim_cells where lower layers restore to RESIDENT F16 and remaining SSD layers stay Q8_0.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_vocab vocab;
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        const size_t f16_layer_16 = grow * 2 * ggml_row_size(GGML_TYPE_F16, row); // 8192 B
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        // At n=16: room for 2 RESIDENT F16 (16384 B); 2 remaining layers must stay SSD Q8_0.
        budget->device_limit[&gpu.device]  = 2 * f16_layer_16;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        ok = require(kv.set_kv_spill(budget), "8b: budget accepted") && ok;

        ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(grow)), "8b: applied tokens") && ok;
        ok = require(kv.grow_cells(4 * grow), "8b: grew to 64") && ok;
        ok = require(kv.get_n_layers_quantized() == n_layer, "8b: all Q8_0 at 64") && ok;

        ok = require(kv.seq_rm(0, -1, -1), "8b: seq_rm emptied") && ok;
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow && kv.get_n_layers_in_tier(T::SSD) > 0, "8b: partial SSD remains at 16") && ok;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (kv.get_layer_tier(int32_t(il)) == T::SSD) {
                ok = require(kv.is_layer_quantized(int32_t(il)),
                             "8b: unpromoted SSD layer remained Q8_0 after partial trim") && ok;
            }
        }
        // Re-grow to 64 (r3_933 -> r4_27k_after_933 sequence): zero F16 stragglers.
        ok = require(kv.grow_cells(4 * grow), "8b: re-grew to 64") && ok;
        ok = require(kv.get_n_layers_quantized() == n_layer,
                     "8b: all layers Q8_0 after partial trim + re-grow") && ok;
    }

    // 8c: Pre-existing SSD F16 and HOST F16 layers compress in place with live data preserved via both
    // plan_and_apply_spills() and compress_one_device_f16_layer().
    for (int mode = 0; mode < 2; ++mode) {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_vocab vocab;
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        const size_t f16_layer_32 = (2 * grow) * 2 * ggml_row_size(GGML_TYPE_F16, row); // 16384 B
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = false; // seed F16 spilled layers first
        budget->device_limit[&gpu.device]  = 2 * f16_layer_32; // at n=32: 1 RESIDENT + 1 stage -> spills 3
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = f16_layer_32 + 1024; // 1 HOST F16 + 2 SSD F16
        ok = require(kv.set_kv_spill(budget), "8c: budget accepted") && ok;

        constexpr uint32_t n_live = 12;
        std::vector<std::vector<ggml_fp16_t>> ref_k(n_layer, std::vector<ggml_fp16_t>(size_t(row) * n_live));
        std::vector<std::vector<ggml_fp16_t>> ref_v(n_layer, std::vector<ggml_fp16_t>(size_t(row) * n_live));
        ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(n_live)), "8c: applied live tokens") && ok;
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (size_t i = 0; i < ref_k[il].size(); ++i) {
                ref_k[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 13001 + mode * 97 + 3));
                ref_v[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 29009 + mode * 53 + 7));
            }
            write_f16_layer_rows(kv, 0, int32_t(il), 0, n_live, row, ref_k[il]);
            write_f16_layer_rows(kv, 1, int32_t(il), 0, n_live, row, ref_v[il]);
        }

        ok = require(kv.grow_cells(2 * grow), "8c: grew to 32 with F16 spills") && ok;
        ok = require(kv.get_n_layers_in_tier(T::SSD) >= 1 &&
                     kv.get_n_layers_in_tier(T::HOST) >= 1 &&
                     kv.get_n_layers_quantized() == 0,
                     "8c: seeded uncompressed HOST+SSD F16 layers") && ok;

        budget->dynamic_q8 = true;
        if (mode == 0) {
            ok = require(kv.grow_cells(4 * grow), "8c-grow: grew to 64 with dynamic_q8") && ok;
            ok = require(kv.get_n_layers_quantized() == n_layer,
                         "8c-grow: plan_and_apply_spills compressed pre-existing HOST/SSD F16 layers to Q8_0") && ok;
        } else {
            uint32_t compressed = 0;
            while (kv.compress_one_device_f16_layer()) {
                ++compressed;
                if (compressed > n_layer) {
                    break;
                }
            }
            ok = require(compressed == n_layer && kv.get_n_layers_quantized() == n_layer,
                         "8c-recover: compress_one_device_f16_layer compressed RESIDENT, SSD, and HOST F16 layers") && ok;
        }

        for (uint32_t il = 0; il < n_layer && ok; ++il) {
            for (int kind = 0; kind < 2 && ok; ++kind) {
                const auto got = dequant_layer_to_unrotated_f32(kv, kind, int32_t(il), n_live, row);
                const auto & ref = (kind == 0) ? ref_k[il] : ref_v[il];
                float max_err = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(got[i] - ggml_fp16_to_fp32(ref[i])));
                }
                if (max_err > 0.15f) {
                    std::fprintf(stderr, "FAIL: 8c[mode=%d] layer=%u kind=%d max_err=%g\n",
                                 mode, il, kind, max_err);
                    ok = false;
                }
            }
        }
    }

    return ok;
}

// A routed prompt should be admitted a physical pass at a time. Use the same generated
// GGUF on the CPU so admission observes real growable KV without reserving a device.
bool test_prefill_pass_kv(const std::filesystem::path & model_path, const llama_ssd_options * opts) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t devs[] = { nullptr };
    mp.devices = devs;
    llama_model_ptr model(llama_model_load_from_file(model_path.string().c_str(), mp));
    if (!require(bool(model), "load CPU model for prompt admission")) { return false; }

    const uint32_t prompt = 16384;
    bool ok = true;
    for (uint32_t pass : {512u, prompt}) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 32768;
        cp.n_batch = prompt;
        cp.n_ubatch = pass;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.ssd_options = opts;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!require(bool(ctx), "create growable CPU context for prompt admission")) { return false; }
        auto * memory = ctx->get_memory();
        if (!require(memory && memory->cells_short(prompt), "fixture must start below 16384 committed cells")) {
            return false;
        }
        const uint32_t admitted = llama_ssd_prefill_begin_batch(ctx.get(), prompt, prompt, prompt);
        ok = require(admitted == pass, "admit the configured pass, including one larger than the KV increment") && ok;
        ok = require(!memory->cells_short(pass), "commit the KV for the admitted pass") && ok;
        ok = require(memory->cells_short(prompt) == (pass < prompt),
                "a short physical pass must leave the rest of the logical prompt uncommitted") && ok;
        if (pass == 512) {
            // Leave sixteen free rows after prefix reuse, then refuse the next KV commitment.
            // A fitting append must reuse those rows, a larger append must refit to them.
            constexpr uint32_t prefix = 8192 - 16;
            if (!require(llama_ssd_prefill_phase(ctx.get(), false, 0, 0) &&
                        apply_tokens(*memory, model->vocab, model->hparams.n_embd, 0, prefix),
                        "prepare a cached prefix for pass admission")) { return false; }
            unsigned refused = 0;
            memory->set_commit([&](size_t, size_t, bool, const std::function<bool()> &) {
                ++refused;
                return false;
            });
            ok = require(llama_ssd_prefill_begin_batch(ctx.get(), prefix + 16, 16, 16) == 16 && !refused,
                    "a cached prefix must not be charged again when the append already fits") && ok;
            ok = require(llama_ssd_prefill_phase(ctx.get(), false, 0, 0), "end the fitting append") && ok;
            const uint32_t smaller = llama_ssd_prefill_begin_batch(ctx.get(), prefix + 32, 32, 32);
            memory->set_commit({});
            ok = require(refused > 0 && smaller > 0 && smaller <= 16 && !memory->cells_short(smaller),
                    "a refused KV growth must retry a physical pass that fits") && ok;
            ok = require(memory->seq_pos_max(0) == prefix - 1, "refit must preserve the cached prefix") && ok;
        }
    }
    return ok;
}

bool test_cpu_fallback_guard_survives_kv_q8(const std::filesystem::path & moe_path, const llama_ssd_options * opts);
bool test_prompt_passes_leave_ram_cache(const std::filesystem::path & moe_path, const llama_ssd_options * opts);

bool test_ssd_moe_admission(const std::filesystem::path & directory) {
    const auto moe_path = directory / "tiny-moe-refit.gguf";
    {
        constexpr uint32_t n_embd   = 256;
        constexpr uint32_t n_ff     = 256;
        constexpr uint32_t n_head   = 4;
        constexpr uint32_t n_kv     = 2;
        constexpr uint32_t head_dim = n_embd / n_head; // 64 (multiple of 64 for dynamic Q8_0)
        constexpr uint32_t n_layer  = 4;
        constexpr uint32_t n_expert = 2;
        constexpr uint32_t n_used   = 1;
        constexpr uint32_t n_vocab  = 64;
        constexpr uint32_t n_train  = 32768;
        const int32_t rope_sections[4] = { 11, 11, 10, 0 };

        gguf_context_ptr gguf(gguf_init_empty());
        gguf_set_val_str(gguf.get(), "general.architecture", "qwen35moe");
        gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "no_vocab");
        gguf_set_val_u32(gguf.get(), "qwen35moe.vocab_size", n_vocab);
        gguf_set_val_u32(gguf.get(), "qwen35moe.context_length", n_train);
        gguf_set_val_u32(gguf.get(), "qwen35moe.embedding_length", n_embd);
        gguf_set_val_u32(gguf.get(), "qwen35moe.block_count", n_layer);
        gguf_set_val_u32(gguf.get(), "qwen35moe.feed_forward_length", n_ff);
        gguf_set_val_u32(gguf.get(), "qwen35moe.expert_feed_forward_length", n_ff);
        gguf_set_val_u32(gguf.get(), "qwen35moe.expert_shared_feed_forward_length", n_ff);
        gguf_set_val_u32(gguf.get(), "qwen35moe.attention.head_count", n_head);
        gguf_set_val_u32(gguf.get(), "qwen35moe.attention.head_count_kv", n_kv);
        gguf_set_val_u32(gguf.get(), "qwen35moe.attention.key_length", head_dim);
        gguf_set_val_u32(gguf.get(), "qwen35moe.attention.value_length", head_dim);
        gguf_set_val_f32(gguf.get(), "qwen35moe.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(gguf.get(), "qwen35moe.rope.dimension_count", head_dim);
        gguf_set_arr_data(gguf.get(), "qwen35moe.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
        gguf_set_val_u32(gguf.get(), "qwen35moe.expert_count", n_expert);
        gguf_set_val_u32(gguf.get(), "qwen35moe.expert_used_count", n_used);
        gguf_set_val_u32(gguf.get(), "qwen35moe.full_attention_interval", 2);
        gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.conv_kernel", 4);
        gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.inner_size", n_embd);
        gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.state_size", head_dim);
        gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.time_step_rank", n_head);
        gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.group_count", n_kv);

        const size_t ctx_bytes = size_t(32) << 20;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> w(ggml_init({ ctx_bytes, nullptr, false }), ggml_free);
        if (!require(w != nullptr, "8: alloc tiny moe ggml context")) {
            return false;
        }
        const auto add1 = [&](const std::string & name, int64_t ne0) {
            auto * t = ggml_new_tensor_1d(w.get(), GGML_TYPE_F32, ne0);
            ggml_set_name(t, name.c_str());
            std::memset(t->data, 0, ggml_nbytes(t));
            gguf_add_tensor(gguf.get(), t);
        };
        const auto add2 = [&](const std::string & name, int64_t ne0, int64_t ne1) {
            auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_F32, ne0, ne1);
            ggml_set_name(t, name.c_str());
            std::memset(t->data, 0, ggml_nbytes(t));
            gguf_add_tensor(gguf.get(), t);
        };
        const auto add3_q4k = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2) {
            auto * t = ggml_new_tensor_3d(w.get(), GGML_TYPE_Q4_K, ne0, ne1, ne2);
            ggml_set_name(t, name.c_str());
            std::memset(t->data, 0, ggml_nbytes(t));
            gguf_add_tensor(gguf.get(), t);
        };
        add2("token_embd.weight", n_embd, n_vocab);
        add1("output_norm.weight", n_embd);
        add2("output.weight", n_embd, n_vocab);
        for (uint32_t il = 0; il < n_layer; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            add1(p + "attn_norm.weight", n_embd);
            add1(p + "post_attention_norm.weight", n_embd);
            if (il % 2 == 0) {
                const int64_t conv_dim = 2 * n_kv * head_dim + n_embd;
                add2(p + "attn_qkv.weight", n_embd, conv_dim);
                add2(p + "attn_gate.weight", n_embd, n_embd);
                add2(p + "ssm_conv1d.weight", 4, conv_dim);
                add1(p + "ssm_dt.bias", n_head);
                add1(p + "ssm_a", n_head);
                add2(p + "ssm_beta.weight", n_embd, n_head);
                add2(p + "ssm_alpha.weight", n_embd, n_head);
                add1(p + "ssm_norm.weight", head_dim);
                add2(p + "ssm_out.weight", n_embd, n_embd);
            } else {
                add2(p + "attn_q.weight", n_embd, head_dim * n_head * 2);
                add2(p + "attn_k.weight", n_embd, n_kv * head_dim);
                add2(p + "attn_v.weight", n_embd, n_kv * head_dim);
                add2(p + "attn_output.weight", head_dim * n_head, n_embd);
                add1(p + "attn_q_norm.weight", head_dim);
                add1(p + "attn_k_norm.weight", head_dim);
            }
            add2(p + "ffn_gate_inp.weight", n_embd, n_expert);
            add3_q4k(p + "ffn_gate_exps.weight", n_embd, n_ff, n_expert);
            add3_q4k(p + "ffn_up_exps.weight", n_embd, n_ff, n_expert);
            add3_q4k(p + "ffn_down_exps.weight", n_ff, n_embd, n_expert);
            add1(p + "ffn_gate_inp_shexp.weight", n_embd);
            add2(p + "ffn_gate_shexp.weight", n_embd, n_ff);
            add2(p + "ffn_up_shexp.weight", n_embd, n_ff);
            add2(p + "ffn_down_shexp.weight", n_ff, n_embd);
        }
        if (!require(gguf_write_to_file(gguf.get(), moe_path.string().c_str(), false), "8: write tiny moe gguf")) {
            return false;
        }
    }

    std::string escaped;
    for (char c : moe_path.string()) {
        if (c == '\\' || c == '"') { escaped.push_back('\\'); }
        escaped.push_back(c);
    }
    const std::string expert_src = "[\"" + escaped + "\"]";
    const llama_ssd_override ovs[] = {
        { "expert.source", expert_src.c_str() },
        { "place.costs", "drive_gbps=10" }, // a machine profile's drive, for the passes of a long prompt
    };
    char err[256] = {};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
        llama_ssd_options_create(nullptr, ovs, 2, nullptr, err, sizeof(err)),
        llama_ssd_options_free);
    if (!require(bool(opts), err)) { return false; }
    const bool pass_kv = test_prefill_pass_kv(moe_path, opts.get());
    const bool ram_cache = test_prompt_passes_leave_ram_cache(moe_path, opts.get());
    return test_cpu_fallback_guard_survives_kv_q8(moe_path, opts.get()) && pass_kv && ram_cache;
}

// Test 9: Regression for report c45b7fc3 (Root Cause B):
//   When a prompt graph moves decode-GPU ops onto the CPU (e.g. Vulkan storage-buffer/op limit at large ubatch),
//   reserve_with_recovery() must NOT invoke compress_one_device_f16_layer() (which clears decode_gpu_nodes via
//   spill_budget->synchronize and previously masked the CPU-fallback guard). Even after an independent KV Q8
//   compression clears decode_gpu_nodes, the next prompt graph_reserve() must refresh decode_gpu_nodes from a
//   split-only decode graph and still refuse the CPU-fallback ubatch while accepting a GPU-clean ubatch.
bool test_cpu_fallback_guard_survives_kv_q8(const std::filesystem::path & moe_path, const llama_ssd_options * opts) {
    bool ok = true;
    fake_fit_gpu igpu("FakeRefitUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(24) << 20, size_t(256) << 20);
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
    mp.devices      = devs;
    mp.n_gpu_layers = 999;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
    ok = require(model != nullptr, "8: loaded tiny moe model on fake unified GPU") && ok;
    if (!model) { return false; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 0;
    cp.n_batch         = 64;
    cp.n_ubatch        = 16;
    cp.type_k          = GGML_TYPE_F16;
    cp.type_v          = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;
    cp.ssd_options     = opts;

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    ok = require(ctx != nullptr, "8: created SSD MoE context with dynamic Q8 KV") && ok;
    if (!ctx) { return false; }

    auto * mem = ctx->get_memory();
    auto * kv  = dynamic_cast<llama_kv_cache *>(mem);
    if (!kv) {
        if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
            kv = hyb->get_mem_attn();
        }
    }
    ok = require(kv != nullptr && kv->get_can_dynamic_q8() && kv->get_n_layers_quantized() == 0,
                 "8: dynamic Q8 KV armed and initially pure F16") && ok;
    if (!kv) { return false; }

    // Simulate backend op limit above 16 tokens: decode (bs=1) and prompt (bs<=16) stay on GPU,
    // while prompt bs=32 pushes MUL_MAT ops onto CPU.
    igpu.max_mul_mat_tokens = 16;
    ok = require(ctx->reserve_graph_ubatch(16, 256),
                 "8: GPU-clean ubatch=16 succeeds") && ok;
    ok = require(!ctx->reserve_graph_ubatch(32, 256),
                 "8: CPU-fallback ubatch=32 must be refused instead of bypassed via KV Q8 compression") && ok;
    ok = require(kv->get_n_layers_quantized() == 0,
                 "8: CPU-fallback refusal must not compress any F16 KV layer to Q8_0") && ok;

    // Force an independent KV Q8 compression (clearing decode_gpu_nodes via spill_budget->synchronize)
    // and verify the very next prompt reserve refreshes decode_gpu_nodes and still refuses ubatch=32.
    ok = require(kv->compress_one_device_f16_layer() && kv->get_n_layers_quantized() == 1,
                 "8: manual compress_one_device_f16_layer quantized 1 layer (invalidated decode_gpu_nodes)") && ok;
    ok = require(!ctx->reserve_graph_ubatch(32, 256),
                 "8: after decode_gpu_nodes invalidation, ubatch=32 is still refused via split-only tg refresh") && ok;
    ok = require(kv->get_n_layers_quantized() == 1,
                 "8: refused ubatch=32 after invalidation did not trigger cascading KV Q8 compressions") && ok;
    ok = require(!ctx->reserve_graph_ubatch(16, 256) && kv->get_n_layers_quantized() == 1,
                 "8: post-Q8 ubatch=16 catches newly-introduced v_rot MUL_MAT (n_head*16=64 > 16) without extra Q8") && ok;
    ok = require(ctx->reserve_graph_ubatch(4, 256),
                 "8: GPU-clean ubatch=4 (n_head*4=16 <= 16) succeeds after KV Q8 compression") && ok;

    // The op limit refuses the actual 32-row graph. The caller must be able to retry
    // at the same position and all smaller submissions must reuse the four-row prefix.
    ctx.reset();
    cp.n_ubatch = 32;
    ctx.reset(llama_init_from_model(model.get(), cp));
    if (!require(bool(ctx), "create context for an actual prompt graph refusal")) { return false; }
    constexpr int prefix = 4, append = 32;
    std::vector<llama_token> tokens(prefix + append, 1);
    std::vector<llama_pos> positions(tokens.size());
    std::iota(positions.begin(), positions.end(), 0);
    const auto decode = [&](int offset, int count, bool auto_position = false) {
        auto batch = llama_batch_get_one(tokens.data() + offset, count);
        batch.pos = auto_position ? nullptr : positions.data() + offset;
        return llama_decode(ctx.get(), batch);
    };

    if (!require(llama_ssd_prefill_begin_batch(ctx.get(), prefix, prefix, prefix) == prefix && decode(0, prefix) == 0 &&
                llama_ssd_prefill_phase(ctx.get(), false, 0, 0), "evaluate the prefix before a graph refusal")) {
        return false;
    }
    const int baseline = llama_perf_context(ctx.get()).n_p_eval;
    if (!require(llama_ssd_prefill_begin_batch(ctx.get(), prefix + append, append, append) == append,
                "initial KV pass should admit all 32 new rows")) { return false; }
    const int rc = decode(prefix, append);
    const uint32_t limit = llama_n_ubatch(ctx.get());
    if (!require(rc == 1 && limit > 0 && limit <= 16 &&
                llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == prefix - 1,
                "a refused prompt graph must leave the prefix and all new rows available for retry")) {
        return false;
    }
    ok = require(llama_perf_context(ctx.get()).n_p_eval == baseline,
            "a refused prompt graph must not be counted as evaluated") && ok;
    for (int offset = 0; offset < append; ) {
        const auto n = std::min<int>(limit, append - offset);
        // Native callers can continue from memory with implicit positions after a retry.
        if (!require(decode(prefix + offset, n, offset != 0) == 0, "retry each admitted prompt graph")) { return false; }
        offset += n;
    }
    llama_synchronize(ctx.get());
    ok = require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == prefix + append - 1 &&
                llama_perf_context(ctx.get()).n_p_eval == baseline + append,
                "split retries must publish and count the 32 appended rows once") && ok;
    return ok;
}

// On a Mac a long prompt goes in equal passes beside the experts' RAM cache, each a batch of its own up to where the
// caller's rows end (a prefix it saves). One not much longer than such a pass goes whole, as does any on another GPU or
// from a caller without batches.
bool test_prompt_passes_leave_ram_cache(const std::filesystem::path & moe_path, const llama_ssd_options * opts) {
    fake_fit_gpu igpu("MTLFake", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(4) << 30, size_t(8) << 30);
    // its own name: the loader tells buffer types apart by it, and the weights belong on this device
    igpu.buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "MTLFake"; };
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
    mp.devices      = devs;
    mp.n_gpu_layers = 999;
    llama_model_ptr model(llama_model_load_from_file(moe_path.string().c_str(), mp));
    if (!require(bool(model), "prompt passes: load the tiny moe model")) { return false; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 0;
    cp.n_batch         = cp.n_ubatch = 32768;
    cp.type_k          = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads       = cp.n_threads_batch = 4;
    cp.ssd_options     = opts;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!require(bool(ctx), "prompt passes: create the context")) { return false; }
    auto * mem = ctx->get_memory();
    auto * kv  = dynamic_cast<llama_kv_cache *>(mem);
    if (!kv) {
        if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) { kv = hyb->get_mem_attn(); }
    }
    if (!require(kv != nullptr && kv->get_can_dynamic_q8(), "prompt passes: dynamic Q8 KV armed")) { return false; }

    std::vector<llama_token> tokens(size_t(1) << 15, 1);
    // the pass a prompt's rows from `at` up to `end` begin with
    const auto admit = [&](uint32_t prompt, uint32_t at, uint32_t end) {
        return llama_ssd_prefill_begin_batch(ctx.get(), prompt, prompt - at, end - at);
    };
    const auto decode = [&](uint32_t at, uint32_t count) {
        auto batch = llama_batch_get_one(tokens.data() + at, int32_t(count));
        std::vector<llama_pos> positions(count);
        std::iota(positions.begin(), positions.end(), llama_pos(at));
        batch.pos = positions.data();
        return llama_decode(ctx.get(), batch);
    };
    const auto finish = [&] {
        const bool ended = llama_ssd_prefill_phase(ctx.get(), false, 0, 0);
        llama_memory_seq_rm(mem, 0, -1, -1);
        return ended;
    };
    const auto & share = ctx->prefill_cache_share();
    bool ok = require(admit(16, 0, 16) == 16 && decode(0, 16) == 0 && finish(),
        "prompt passes: a short prompt, which fills the RAM cache");

    // Beside a cache this small a pass has at most 8192 tokens, a twentieth less to leave room: two equal ones here.
    constexpr uint32_t prompt = 14000, pass = 7040;
    ok = require(admit(prompt, 0, prompt) == pass, "prompt passes: the first of two") && ok;
    ok = require(share.cache_bytes > 0 && share.read_bytes == 0, "prompt passes: every expert is in the cache") && ok;
    ok = require(share.token_us == 0, "prompt passes: a short pass must not time the long ones") && ok;
    ok = require(!mem->cells_short(pass) && mem->cells_short(prompt), "prompt passes: cells for the pass alone") && ok;
    const double stand_in = share.graph_token_bytes;
    ok = require(decode(0, pass) == 0, "prompt passes: run the first") && ok;
    double graph = 0;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(ctx->get_sched()); ++i) {
        graph += double(ggml_backend_sched_get_buffer_size(ctx->get_sched(), ggml_backend_sched_get_backend(ctx->get_sched(), i)));
    }
    ok = require(std::fabs(share.graph_token_bytes * pass / graph - 1) < 0.01, "prompt passes: a long pass must price the next") && ok;
    ok = require(std::fabs(stand_in * pass / graph - 1) < 0.01, "prompt passes: before one, a stand-in must price them alike") && ok;
    ok = require(share.token_us > 0, "prompt passes: a long pass must time the next prompt's") && ok;
    ok = require(admit(prompt, pass, prompt) == prompt - pass && decode(pass, prompt - pass) == 0, "prompt passes: the second") && ok;
    ok = require(kv->get_n_layers_quantized() == 0, "prompt passes: they must not compress the KV") && ok;
    ok = require(finish(), "prompt passes: end the prompt") && ok;

    ok = require(admit(10000, 0, 10000) == 10000 && finish(), "prompt passes: one little longer than a pass must go whole") && ok;

    // a prefix of 13000 tokens the caller saves, and 14000 more
    constexpr uint32_t prefix = 13000, whole = prefix + prompt;
    ok = require(admit(whole, 0, prefix) == 6528, "prompt passes: the prefix in equal passes of its own") && ok;
    ok = require(admit(whole, 6528, prefix) == prefix - 6528, "prompt passes: the prefix's last pass must end where it does") && ok;
    ok = require(admit(whole, prefix, whole) == pass && admit(whole, prefix + pass, whole) == prompt - pass,
        "prompt passes: the rows past the prefix in equal passes") && ok;
    ok = require(finish() && admit(whole, 0, 12000) == 12000 && finish(), "prompt passes: a short prefix must go whole") && ok;
    // four passes, though the rows of the last two would go in one by themselves
    ok = require(admit(24600, 0, 24600) == 6208 && admit(24600, 6208, 24600) == 6208 && admit(24600, 12416, 24600) == 6208 &&
            admit(24600, 18624, 24600) == 5976 && finish(), "prompt passes: equal ones to the end") && ok;

    // a pass whose graph is refused all the same gets shorter, and the rest of the prompt keeps to that
    ok = require(admit(prompt, 0, prompt) == pass, "prompt passes: before a refusal") && ok;
    igpu.max_mul_mat_tokens = 4096;
    const int rc = decode(0, pass);
    const uint32_t fitted = llama_n_ubatch(ctx.get());
    ok = require(rc == 1 && fitted > 0 && fitted <= 4096 && decode(0, fitted) == 0 && admit(prompt, fitted, prompt) == fitted,
        "prompt passes: a refused one must be split") && ok;
    igpu.max_mul_mat_tokens = 0;
    ok = require(finish(), "prompt passes: end the refused prompt") && ok;

    ok = require(llama_ssd_prefill_phase(ctx.get(), true, prompt, prompt) && llama_n_ubatch(ctx.get()) == prompt && finish(),
        "prompt passes: a caller without batches keeps one pass") && ok;
    igpu.name = "VulkanFake";
    ok = require(admit(prompt, 0, prompt) == prompt && finish(), "prompt passes: another GPU keeps one pass") && ok;
    return ok;
}

// 9: restore_dynamic_q8_layers() guards against destructive device/host rollback failure when live
// memory tightens right after releasing old Q8_0 buffers (e.g. Vulkan WDDM memory budget dips).
bool test_q8_restore_rollback_fallback(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    struct reset_hooks {
        ~reset_hooks() {
            fake_gpu_growable::s_fail_commit  = false;
            fake_gpu_growable::s_commit_calls = 0;
            fake_gpu_growable::s_use_mock_mem = false;
            fake_gpu_growable::s_mock_free    = 0;
            fake_gpu_growable::s_mock_total   = 0;
        }
    } guard;

    constexpr uint32_t n_layer  = 1;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;
    const size_t q8_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row);
    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
    using T = llama_kv_cache::kv_tier;

    auto make_resident_q8_case = [&](std::unique_ptr<llama_model> & model,
                                     std::unique_ptr<llama_kv_cache> & kv,
                                     std::shared_ptr<llama_kv_spill_budget> & budget,
                                     int32_t & spilled_count,
                                     ggml_backend_buffer_type_t host_buft,
                                     size_t init_dev_limit,
                                     size_t init_host_limit) -> bool {
        kv.reset();
        model.reset();
        spilled_count = 0;
        model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_vocab vocab;
        kv.reset(new llama_kv_cache(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false,
                /*offload*/ false, /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device));
        budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = host_buft;
        budget->dynamic_q8                 = true;
        budget->device_limit[&gpu.device]  = init_dev_limit;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = init_host_limit;
        budget->synchronize                = [&](int32_t delta) { spilled_count += delta; };
        return kv->set_kv_spill(budget) &&
               apply_tokens(*kv, vocab, uint32_t(row), 0, int32_t(grow)) &&
               kv->grow_cells(2 * grow);
    };

    const uint32_t cells = 2 * grow;
    const size_t q8_only_limit = q8_row * cells + 64;
    const size_t ample_limit   = f16_row * kv_size * 4;
    ggml_backend_buffer_type_t cpu_growable = llama_kv_growable_buft(ggml_backend_get_device(cpu));

    // 9a: Live device memory pre-check keeps RESIDENT Q8_0 in place without touching set_committed.
    {
        std::unique_ptr<llama_model> model;
        std::unique_ptr<llama_kv_cache> kv;
        std::shared_ptr<llama_kv_spill_budget> budget;
        int32_t spilled = 0;
        ok = require(make_resident_q8_case(model, kv, budget, spilled, cpu_growable, q8_only_limit, ample_limit),
                     "9a: setup resident Q8_0") && ok;
        ok = require(kv->get_n_layers_in_tier(T::RESIDENT) == 1 && kv->get_n_layers_quantized() == 1,
                     "9a: layer compressed to RESIDENT Q8_0") && ok;
        budget->device_limit[&gpu.device] = ample_limit;
        fake_gpu_growable::s_use_mock_mem = true;
        fake_gpu_growable::s_mock_total   = ample_limit;
        fake_gpu_growable::s_mock_free    = 0; // old_dev (q8) + 0 < new_dev (f16)
        fake_gpu_growable::s_commit_calls = 0;
        kv->clear(true);
        ok = require(kv->get_n_layers_in_tier(T::RESIDENT) == 1 && kv->get_n_layers_quantized() == 1 &&
                     fake_gpu_growable::s_commit_calls == 0 && spilled == 0,
                     "9a: tight live device memory kept RESIDENT Q8_0 without freeing/reallocating") && ok;
        fake_gpu_growable::s_use_mock_mem = false;
    }

    // 9b: Failed RESIDENT F16 upgrade + failed RESIDENT Q8_0 rollback demotes cleanly to HOST Q8_0.
    {
        std::unique_ptr<llama_model> model;
        std::unique_ptr<llama_kv_cache> kv;
        std::shared_ptr<llama_kv_spill_budget> budget;
        int32_t spilled = 0;
        ok = require(make_resident_q8_case(model, kv, budget, spilled, cpu_growable, q8_only_limit, ample_limit),
                     "9b: setup resident Q8_0") && ok;
        budget->device_limit[&gpu.device] = ample_limit;
        fake_gpu_growable::s_fail_commit  = true;
        kv->clear(true);
        fake_gpu_growable::s_fail_commit  = false;
        ok = require(kv->get_n_layers_in_tier(T::HOST) == 1 && kv->get_n_layers_quantized() == 1 &&
                     spilled == 1 && budget->device_used[&gpu.device] == 0 &&
                     budget->host_used == q8_row * cells,
                     "9b: RESIDENT Q8 rollback failure demoted cleanly to HOST Q8_0 with exact accounting") && ok;
        llama_vocab vocab;
        ok = require(apply_tokens(*kv, vocab, uint32_t(row), 0, 4),
                     "9b: cache remained usable after demotion to HOST Q8_0") && ok;
    }

    // 9c: Same RESIDENT rollback failure with host_limit = 0 demotes straight to SSD Q8_0.
    {
        std::unique_ptr<llama_model> model;
        std::unique_ptr<llama_kv_cache> kv;
        std::shared_ptr<llama_kv_spill_budget> budget;
        int32_t spilled = 0;
        ok = require(make_resident_q8_case(model, kv, budget, spilled, cpu_growable, q8_only_limit, 0),
                     "9c: setup resident Q8_0 with host_limit=0") && ok;
        budget->device_limit[&gpu.device] = ample_limit;
        fake_gpu_growable::s_fail_commit  = true;
        kv->clear(true);
        fake_gpu_growable::s_fail_commit  = false;
        ok = require(kv->get_n_layers_in_tier(T::SSD) == 1 && kv->get_n_layers_quantized() == 1 &&
                     spilled == 1 && budget->device_used[&gpu.device] == 0 &&
                     budget->host_used == 0 && kv->has_ssd_backing(),
                     "9c: RESIDENT Q8 rollback failure with host_limit=0 demoted cleanly to SSD Q8_0") && ok;
    }

    // 9d: Failed HOST F16 upgrade + failed HOST Q8_0 rollback demotes cleanly to SSD Q8_0.
    {
        static bool s_fail_host_commit = false;
        static bool (*s_real_set_committed)(ggml_backend_buffer_t, size_t) = fake_gpu_growable::s_cpu_set_committed;
        static size_t (*s_real_get_committed)(ggml_backend_buffer_t)       = fake_gpu_growable::s_cpu_get_committed;
        s_fail_host_commit = false;
        ggml_backend_reg host_reg = *ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
        host_reg.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (std::strcmp(name, "ggml_backend_buffer_set_committed") == 0) {
                return reinterpret_cast<void *>(+[](ggml_backend_buffer_t buf, size_t bytes) -> bool {
                    return (s_fail_host_commit && bytes > 0) ? false : s_real_set_committed(buf, bytes);
                });
            }
            if (std::strcmp(name, "ggml_backend_buffer_get_committed") == 0) {
                return reinterpret_cast<void *>(s_real_get_committed);
            }
            return nullptr;
        };
        ggml_backend_device host_dev = *ggml_backend_get_device(cpu);
        host_dev.reg = &host_reg;
        ggml_backend_buffer_type host_buft = *cpu_growable;
        host_buft.device = &host_dev;

        std::unique_ptr<llama_model> model;
        std::unique_ptr<llama_kv_cache> kv;
        std::shared_ptr<llama_kv_spill_budget> budget;
        int32_t spilled = 0;
        ok = require(make_resident_q8_case(model, kv, budget, spilled, &host_buft, 0, ample_limit),
                     "9d: setup HOST Q8_0") && ok;
        // Compress on device first if HOST layer started unquantized by shrinking device_limit from q8_only -> 0.
        if (kv->get_n_layers_quantized() == 0) {
            ok = require(make_resident_q8_case(model, kv, budget, spilled, &host_buft, q8_only_limit, ample_limit),
                         "9d: setup resident Q8_0 before moving to HOST") && ok;
            budget->device_limit[&gpu.device] = 0;
            ok = require(kv->grow_cells(2 * grow + grow), "9d: spilled Q8_0 layer to HOST") && ok;
        }
        ok = require(kv->get_n_layers_in_tier(T::HOST) == 1 && kv->get_n_layers_quantized() == 1 && spilled == 1,
                     "9d: layer placed in HOST Q8_0") && ok;
        s_fail_host_commit = true;
        kv->clear(true);
        s_fail_host_commit = false;
        ok = require(kv->get_n_layers_in_tier(T::SSD) == 1 && kv->get_n_layers_quantized() == 1 &&
                     spilled == 1 && budget->host_used == 0 && kv->has_ssd_backing(),
                     "9d: HOST Q8 rollback failure demoted cleanly to SSD Q8_0 without changing spilled delta") && ok;
    }

    return ok;
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!llama_kv_growable_buft(ggml_backend_get_device(cpu))) {
        std::printf("kv_dynamic_q8: skipped, the CPU's cache does not grow here\n");
        ggml_backend_free(cpu);
        return 0;
    }

    std::error_code error;
    const auto directory = std::filesystem::temp_directory_path() /
        ("inferssd-kv-dynamic-q8-test-" + std::to_string(std::rand()));
    std::filesystem::create_directories(directory, error);

    fake_gpu_growable gpu(cpu);

    bool ok = require(!error, "temp spill directory created");
    if (ok) {
        ok = test_hadamard_conversion_equivalence(cpu) && ok;
        ok = test_mixed_layer_attention_accuracy(cpu) && ok;
        ok = test_four_tier_progression(cpu, gpu, directory) && ok;
        ok = test_clear_and_seq_rm_restore(cpu, gpu, directory) && ok;
        ok = test_state_checkpoint_roundtrip() && ok;
        ok = test_ineligible_caches_and_fit_context() && ok;
        ok = test_quota_coordination_and_proactive_q8(cpu, gpu, directory) && ok;
        ok = test_ssd_q8_retention_and_recovery(cpu, gpu, directory) && ok;
        ok = test_ssd_moe_admission(directory) && ok;
        ok = test_q8_restore_rollback_fallback(cpu, gpu, directory) && ok;
    }

    std::filesystem::remove_all(directory, error);
    ggml_backend_free(cpu);
    if (ok) {
        std::printf("kv_dynamic_q8: ok\n");
    }
    return ok ? 0 : 1;
}
