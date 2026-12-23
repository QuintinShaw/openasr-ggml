#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <assert.h>
#include <string.h>

int main(void) {
    struct ggml_backend_cpu_init_requirements_v1 init = { .struct_size = sizeof(init) };
    assert(ggml_backend_cpu_init_requirements_v1(&init));
    assert(init.backend_context_bytes > 0 && init.backend_object_bytes > 0);
    assert(init.retained_requested_bytes == init.backend_context_bytes + init.backend_object_bytes);
    assert(init.peak_requested_bytes >= init.retained_requested_bytes);
    struct ggml_context_allocation_requirements_v1 temporary = { .struct_size = sizeof(temporary) };
    const struct ggml_init_params zero = { .mem_size = 0, .mem_buffer = NULL, .no_alloc = false };
    assert(ggml_context_allocation_requirements_v1(zero, &temporary));
    assert(init.cpu_init_temporary_bytes == temporary.total_requested_bytes);

    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    assert(reg != NULL);
    const char * capability = GGML_BACKEND_CPU_BUFFER_FAILURE_ATOMIC_V1_PROC;
    ggml_backend_cpu_buffer_failure_atomic_v1_t rollback = (ggml_backend_cpu_buffer_failure_atomic_v1_t)
        ggml_backend_reg_get_proc_address(NULL, capability);
    assert(rollback && rollback());
    assert(!ggml_backend_reg_get_proc_address(reg, capability));
    assert(!ggml_backend_reg_get_proc_address(NULL, GGML_CPU_BUFFER_CONTROL_BYTES_V1_PROC));
    assert(!ggml_backend_reg_get_proc_address(NULL, NULL));
    ggml_backend_cpu_init_requirements_v1_t init_proc =
        (ggml_backend_cpu_init_requirements_v1_t) ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_CPU_INIT_REQUIREMENTS_V1_PROC);
    ggml_cpu_threadpool_requirements_v1_t pool_proc =
        (ggml_cpu_threadpool_requirements_v1_t) ggml_backend_reg_get_proc_address(reg, GGML_CPU_THREADPOOL_REQUIREMENTS_V1_PROC);
    assert(init_proc != NULL && pool_proc != NULL);
    struct ggml_backend_cpu_init_requirements_v1 via_proc = { .struct_size = sizeof(via_proc) };
    assert(init_proc(&via_proc));
    assert(via_proc.retained_requested_bytes == init.retained_requested_bytes);
    ggml_backend_t backend = ggml_backend_cpu_init();
    assert(backend != NULL);
    ggml_backend_cpu_graph_requirements_v1_t graph_proc =
        (ggml_backend_cpu_graph_requirements_v1_t) ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_CPU_GRAPH_REQUIREMENTS_V1_PROC);
    assert(graph_proc != NULL);
    struct ggml_init_params graph_params = { .mem_size = 1024 * 1024, .mem_buffer = NULL, .no_alloc = false };
    struct ggml_context * ctx = ggml_init(graph_params);
    assert(ctx != NULL);
    struct ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
    assert(input != NULL);
    ggml_set_zero(input);
    struct ggml_tensor * output = ggml_soft_max(ctx, input);
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, false);
    assert(output != NULL && graph != NULL);
    ggml_build_forward_expand(graph, output);
    struct ggml_backend_cpu_graph_requirements_v1 graph_first = { .struct_size = sizeof(graph_first) };
    assert(!graph_proc(NULL, graph, &graph_first));
    assert(!graph_proc(backend, NULL, &graph_first));
    assert(!graph_proc(backend, graph, NULL));
    assert(graph_proc(backend, graph, &graph_first));
    assert(graph_first.workspace_before_bytes == 0);
    assert(graph_first.workspace_after_bytes > 0);
    assert(graph_first.workspace_replacement_peak_extra_bytes == graph_first.workspace_after_bytes);
    assert(graph_first.disposable_threadpool_bytes > 0);
    assert(graph_first.execution_transient_peak_bytes >= graph_first.disposable_threadpool_bytes);
    assert(graph_first.incremental_peak_bytes >= graph_first.workspace_replacement_peak_extra_bytes);
    ggml_backend_memory_get_api_v1_t get_api =
        (ggml_backend_memory_get_api_v1_t) ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_MEMORY_API_V1_PROC);
    assert(get_api != NULL);
    const struct ggml_backend_memory_api_v1 * memory_api = get_api();
    assert(memory_api != NULL);
    struct ggml_backend_memory_request_v1 request = {0};
    request.struct_size = sizeof(request);
    request.kind = GGML_BACKEND_MEMORY_REQUEST_GRAPH_PRIVATE;
    request.request_id = 1;
    request.backend = backend;
    request.graph = graph;
    struct ggml_backend_memory_quote_v1 native_quote = { .struct_size = sizeof(native_quote) };
    uint32_t claim_count = 0;
    assert(memory_api->quote(&request, 1, &native_quote, NULL, &claim_count) == GGML_STATUS_SUCCESS);
    assert(claim_count == 1);
    struct ggml_backend_memory_claim_v1 claim = { .struct_size = sizeof(claim) };
    assert(memory_api->quote(&request, 1, &native_quote, &claim, &claim_count) == GGML_STATUS_SUCCESS);
    assert(claim.committed_before_bytes == graph_first.workspace_before_bytes);
    assert(claim.committed_after_upper_bytes == graph_first.workspace_after_bytes);
    assert(claim.commit_peak_extra_upper_bytes == graph_first.workspace_replacement_peak_extra_bytes);
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    struct ggml_backend_cpu_graph_requirements_v1 graph_reuse = { .struct_size = sizeof(graph_reuse) };
    assert(graph_proc(backend, graph, &graph_reuse));
    assert(graph_reuse.workspace_before_bytes == graph_first.workspace_after_bytes);
    assert(graph_reuse.workspace_retained_delta_bytes == 0);
    assert(graph_reuse.workspace_replacement_peak_extra_bytes == 0);
    assert(graph_reuse.incremental_peak_bytes == graph_reuse.execution_transient_peak_bytes);
    native_quote = (struct ggml_backend_memory_quote_v1) { .struct_size = sizeof(native_quote) };
    claim = (struct ggml_backend_memory_claim_v1) { .struct_size = sizeof(claim) };
    claim_count = 1;
    assert(memory_api->quote(&request, 1, &native_quote, &claim, &claim_count) == GGML_STATUS_SUCCESS);
    assert(claim_count == 1);
    assert(claim.committed_before_bytes == graph_reuse.workspace_before_bytes);
    assert(claim.commit_peak_extra_upper_bytes == 0);
    struct ggml_tensor * larger_input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8192);
    assert(larger_input != NULL);
    ggml_set_zero(larger_input);
    struct ggml_tensor * larger_output = ggml_soft_max(ctx, larger_input);
    struct ggml_cgraph * larger_graph = ggml_new_graph_custom(ctx, 128, false);
    assert(larger_output != NULL && larger_graph != NULL);
    ggml_build_forward_expand(larger_graph, larger_output);
    struct ggml_backend_cpu_graph_requirements_v1 grow = { .struct_size = sizeof(grow) };
    assert(graph_proc(backend, larger_graph, &grow));
    assert(grow.workspace_before_bytes == graph_reuse.workspace_before_bytes);
    assert(grow.workspace_after_bytes > grow.workspace_before_bytes);
    assert(grow.workspace_retained_delta_bytes == grow.workspace_after_bytes - grow.workspace_before_bytes);
    assert(grow.workspace_replacement_peak_extra_bytes == grow.workspace_after_bytes);
    assert(grow.incremental_peak_bytes >= grow.workspace_retained_delta_bytes + grow.execution_transient_peak_bytes);
    request.graph = larger_graph;
    native_quote = (struct ggml_backend_memory_quote_v1) { .struct_size = sizeof(native_quote) };
    claim = (struct ggml_backend_memory_claim_v1) { .struct_size = sizeof(claim) };
    claim_count = 1;
    assert(memory_api->quote(&request, 1, &native_quote, &claim, &claim_count) == GGML_STATUS_SUCCESS);
    assert(claim_count == 1);
    assert(claim.committed_before_bytes == grow.workspace_before_bytes);
    assert(claim.committed_after_upper_bytes == grow.workspace_after_bytes);
    assert(claim.commit_peak_extra_upper_bytes == grow.workspace_replacement_peak_extra_bytes);
    assert(ggml_backend_graph_compute(backend, larger_graph) == GGML_STATUS_SUCCESS);
    struct ggml_backend_cpu_graph_requirements_v1 grown = { .struct_size = sizeof(grown) };
    assert(graph_proc(backend, larger_graph, &grown));
    assert(grown.workspace_before_bytes == grow.workspace_after_bytes);
    assert(grown.workspace_retained_delta_bytes == 0);
    // External pool capacity and lifetime are not controlled by this quote.
    struct ggml_threadpool_params external = ggml_threadpool_params_default(1);
    struct ggml_threadpool * attached = ggml_threadpool_new(&external);
    assert(attached != NULL);
    ggml_backend_cpu_set_threadpool(backend, attached);
    assert(!graph_proc(backend, larger_graph, &grown));
    ggml_backend_cpu_set_threadpool(backend, NULL);
    ggml_threadpool_free(attached);
    assert(graph_proc(backend, larger_graph, &grown));
    ggml_free(ctx);
    ggml_backend_free(backend);

    struct ggml_cpu_threadpool_requirements_v1 one = { .struct_size = sizeof(one) };
    struct ggml_cpu_threadpool_requirements_v1 four = { .struct_size = sizeof(four) };
    assert(pool_proc(1, &one) && pool_proc(4, &four));
    assert(one.threadpool_bytes > 0 && one.worker_bytes > 0);
    assert(four.threadpool_bytes == one.threadpool_bytes);
    assert(four.worker_bytes == 4 * one.worker_bytes);
    assert(four.total_requested_bytes == four.threadpool_bytes + four.worker_bytes);
    struct ggml_cpu_threadpool_requirements_v1 unchanged = one;
    assert(!pool_proc(0, &unchanged));
    assert(unchanged.struct_size == one.struct_size);
    assert(unchanged.n_threads == one.n_threads);
    assert(unchanged.threadpool_bytes == one.threadpool_bytes);
    assert(unchanged.worker_bytes == one.worker_bytes);
    assert(unchanged.total_requested_bytes == one.total_requested_bytes);
    assert(!pool_proc(GGML_MAX_N_THREADS + 1, &unchanged));
    assert(!pool_proc(1, NULL));
    struct ggml_threadpool_params params = ggml_threadpool_params_default(1);
    struct ggml_threadpool * pool = ggml_threadpool_new(&params);
    assert(pool != NULL);
    ggml_threadpool_free(pool);
    params.n_threads = 0;
    assert(ggml_threadpool_new(&params) == NULL);
    params.n_threads = GGML_MAX_N_THREADS + 1;
    assert(ggml_threadpool_new(&params) == NULL);
    assert(ggml_threadpool_new(NULL) == NULL);
    return 0;
}
