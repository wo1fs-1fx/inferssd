#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// The GPU's expert lookup (SSDTEST_METAL_GATE=1, a local test build). The SSD runtime's resolver node is a custom op
// whose CPU function resolves a decode layer's routed experts in the RAM cache (where each lies in the layer's import
// of it, reading the ones not cached). A backend that can look the experts up itself (Metal, which then records a decode
// step in indirect command buffers, one execution range a routed layer) runs that node as a gate instead: the routes'
// offsets from a table the runtime keeps of the cache, and when an expert is not there, a stop at that layer, where the
// backend calls the op's own CPU function and then runs the rest of the step. The gate's sources, in this order:
// the layer's input, the routes' experts, their weights, the table, the weights the GPU uses, the CPU's part, the
// usage log. Its userdata starts with ggml_ssd_gate_info.
#define GGML_SSD_GATE_MAGIC 0x53534447 // "SSDG"

struct ggml_ssd_gate_info {
    int32_t magic;        // GGML_SSD_GATE_MAGIC
    int32_t layer;        // the model layer
    int32_t n_expert;     // the table's rows a layer (its experts)
    int32_t table_layer;  // the layer's place in the table and in the usage log
    int32_t usage_stride; // the usage log's entries a layer: the routes it logged, then their experts
};

// The custom op function that is a gate (the runtime's resolver), or NULL.
GGML_API void             ggml_ssd_gate_set_fun(ggml_custom_op_t fun);
GGML_API ggml_custom_op_t ggml_ssd_gate_fun(void);

// Whether the GPU expert lookup is on (SSDTEST_METAL_GATE=1).
GGML_API bool ggml_ssd_gate_wanted(void);

// Whether a node is a gate: a custom op of the gate function with a gate's userdata.
GGML_API bool ggml_ssd_gate_is(const struct ggml_tensor * node);

#ifdef __cplusplus
}
#endif
