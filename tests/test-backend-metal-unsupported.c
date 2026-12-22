#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <stdio.h>
static bool never_abort(void * data) { (void) data; return false; }

int main(void) {
    struct ggml_init_params params = { .mem_size = 2 * 1024 * 1024, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context * ctx = ggml_init(params);
    ggml_backend_t backend = ggml_backend_metal_init();
    if (!ctx) return 2;
    if (!backend) { ggml_free(ctx); return 0; }
    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 576, 1, 8, 1);
    struct ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 576, 113, 1, 1);
    struct ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 512, 113, 1, 1);
    struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 128, 1, 1, 1);
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
    if (!out || !ggml_prec_set_acc(out, GGML_PREC_F32)) {
        ggml_backend_free(backend);
        ggml_free(ctx);
        return 2;
    }
    if (ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out)) {
        ggml_backend_free(backend);
        ggml_free(ctx);
        return 0; // The device has enough threadgroup memory for this shape.
    }
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) return 2;
    enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    printf("direct oversized graph status: %d\n", status);
    struct ggml_backend_graph_cancel_capability capability = {0};
    enum ggml_status abort_status = ggml_backend_graph_compute_with_abort(
        backend, graph, never_abort, NULL, &capability);
    printf("direct oversized graph with abort callback status: %d\n", abort_status);
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return status == GGML_STATUS_SUCCESS || abort_status == GGML_STATUS_SUCCESS ? 1 : 0;
}
