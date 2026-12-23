#include "ggml.h"
#include "ggml-impl.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    const size_t sizes[] = {0, 1, GGML_MEM_ALIGN - 1, GGML_MEM_ALIGN, GGML_MEM_ALIGN + 1, 1048576};
    for (size_t i = 0; i < sizeof(sizes)/sizeof(sizes[0]); ++i) {
        struct ggml_init_params params = { .mem_size = sizes[i], .mem_buffer = NULL, .no_alloc = true };
        struct ggml_context_allocation_requirements_v1 req = { .struct_size = sizeof(req) };
        assert(ggml_context_allocation_requirements_v1(params, &req));
        assert(req.context_bytes > 0);
        assert(req.allocated_buffer_bytes == req.aligned_buffer_size);
        assert(req.total_requested_bytes == req.context_bytes + req.allocated_buffer_bytes);
        struct ggml_context * ctx = ggml_try_init(params);
        assert(ctx != NULL);
        assert(ggml_get_compute_type(ctx) == GGML_TYPE_F32);
        ggml_set_compute_type(ctx, GGML_TYPE_BF16);
        assert(ggml_get_compute_type(ctx) == GGML_TYPE_BF16);
        assert(ggml_get_mem_size(ctx) == req.aligned_buffer_size);
        ggml_free(ctx);
    }
    _Alignas(GGML_MEM_ALIGN) unsigned char external[GGML_MEM_ALIGN * 2];
    struct ggml_init_params external_params = { .mem_size = sizeof(external), .mem_buffer = external, .no_alloc = true };
    struct ggml_context_allocation_requirements_v1 external_req = { .struct_size = sizeof(external_req) };
    assert(ggml_context_allocation_requirements_v1(external_params, &external_req));
    assert(external_req.aligned_buffer_size == sizeof(external));
    assert(external_req.allocated_buffer_bytes == 0);
    assert(external_req.total_requested_bytes == external_req.context_bytes);
    struct ggml_context * external_ctx = ggml_try_init(external_params);
    assert(external_ctx != NULL);
    assert(ggml_get_mem_buffer(external_ctx) == external);
    ggml_free(external_ctx);

    struct ggml_init_params overflow = { .mem_size = SIZE_MAX, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context_allocation_requirements_v1 unchanged = { .struct_size = sizeof(unchanged), .context_bytes = 123 };
    struct ggml_context_allocation_requirements_v1 before = unchanged;
    assert(!ggml_context_allocation_requirements_v1(overflow, &unchanged));
    assert(unchanged.struct_size == before.struct_size);
    assert(unchanged.context_bytes == before.context_bytes);
    assert(unchanged.aligned_buffer_size == before.aligned_buffer_size);
    assert(unchanged.allocated_buffer_bytes == before.allocated_buffer_bytes);
    assert(unchanged.total_requested_bytes == before.total_requested_bytes);
    assert(ggml_try_init(overflow) == NULL);
    unchanged.struct_size = 0;
    assert(!ggml_context_allocation_requirements_v1(external_params, &unchanged));
    assert(!ggml_context_allocation_requirements_v1(external_params, NULL));
    return 0;
}
