#pragma once

#include "ggml.h"

// Keep the CPU plugin loadable with a base predating the public query.
// Both targets must use the same private context layout and size checks.
struct ggml_context {
    size_t mem_size;
    void * mem_buffer;
    bool   mem_buffer_owned;
    bool   no_alloc;

    int    n_objects;

    struct ggml_object * objects_begin;
    struct ggml_object * objects_end;

    enum ggml_type compute_type;
};

static inline bool ggml_context_requirements_impl(
        struct ggml_init_params params,
        struct ggml_context_allocation_requirements_v1 * requirements) {
    if (requirements == NULL || requirements->struct_size < sizeof(*requirements)) {
        return false;
    }
    const size_t requested = params.mem_size == 0 ? GGML_MEM_ALIGN : params.mem_size;
    if (params.mem_buffer == NULL && requested > SIZE_MAX - (GGML_MEM_ALIGN - 1)) {
        return false;
    }
    const size_t aligned = params.mem_buffer == NULL
        ? GGML_PAD(requested, GGML_MEM_ALIGN)
        : requested;
    const size_t allocated_buffer = params.mem_buffer == NULL ? aligned : 0;
    if (allocated_buffer > SIZE_MAX - sizeof(struct ggml_context)) {
        return false;
    }
    const struct ggml_context_allocation_requirements_v1 result = {
        sizeof(result), 0, sizeof(struct ggml_context), aligned, allocated_buffer,
        sizeof(struct ggml_context) + allocated_buffer,
    };
    *requirements = result;
    return true;
}
