#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include <assert.h>
#include <string.h>

static bool plugin_claim(void) { return true; }

// Forward every real query to the loaded plugin, but claim rollback even on
// a base which leaks the payload. Ordinary lookup must not count as proof.
static void * claiming_plugin(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, GGML_BACKEND_CPU_BUFFER_FAILURE_ATOMIC_V1_PROC) == 0) {
        return (void *) plugin_claim;
    }
    return ggml_backend_reg_get_proc_address((ggml_backend_reg_t) reg->context, name);
}

int main(int argc, char ** argv) {
    const bool legacy_plugin = argc == 3 && strcmp(argv[2], "legacy") == 0;
    const bool legacy_base = argc == 3 && strcmp(argv[2], "legacy-base") == 0;
    assert(argc == 2 || legacy_plugin || legacy_base);
    ggml_backend_reg_t reg = ggml_backend_load(argv[1]);
    assert(reg != NULL);
    ggml_backend_cpu_init_requirements_v1_t init_proc =
        (ggml_backend_cpu_init_requirements_v1_t) ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_CPU_INIT_REQUIREMENTS_V1_PROC);
    ggml_cpu_threadpool_requirements_v1_t pool_proc =
        (ggml_cpu_threadpool_requirements_v1_t) ggml_backend_reg_get_proc_address(reg, GGML_CPU_THREADPOOL_REQUIREMENTS_V1_PROC);
    ggml_backend_cpu_graph_requirements_v1_t graph_proc =
        (ggml_backend_cpu_graph_requirements_v1_t) ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_CPU_GRAPH_REQUIREMENTS_V1_PROC);
    typedef bool (*context_query)(struct ggml_init_params, struct ggml_context_allocation_requirements_v1 *);
    context_query context_proc = (context_query) ggml_backend_reg_get_proc_address(reg, GGML_CONTEXT_ALLOCATION_REQUIREMENTS_V1_PROC);
    ggml_cpu_buffer_control_bytes_v1_t control = (ggml_cpu_buffer_control_bytes_v1_t)
        ggml_backend_reg_get_proc_address(reg, GGML_CPU_BUFFER_CONTROL_BYTES_V1_PROC);
    struct ggml_backend_reg claiming = *reg;
    claiming.context = reg;
    claiming.iface.get_proc_address = claiming_plugin;
    const char * capability = GGML_BACKEND_CPU_BUFFER_FAILURE_ATOMIC_V1_PROC;
    assert(ggml_backend_reg_get_proc_address(&claiming, GGML_CPU_BUFFER_CONTROL_BYTES_V1_PROC) == (void *) control);
    ggml_backend_cpu_buffer_failure_atomic_v1_t forwarded = (ggml_backend_cpu_buffer_failure_atomic_v1_t)
        ggml_backend_reg_get_proc_address(&claiming, capability);
    assert(legacy_base ? forwarded && forwarded() : forwarded == NULL);
    ggml_backend_cpu_buffer_failure_atomic_v1_t rollback = (ggml_backend_cpu_buffer_failure_atomic_v1_t)
        ggml_backend_reg_get_proc_address(NULL, capability);
    assert(legacy_base ? rollback == NULL : rollback && rollback());
    const bool bounded = rollback && rollback() && control && control() && graph_proc && init_proc && pool_proc && context_proc;
    assert(bounded == (!legacy_base && !legacy_plugin));
    if (legacy_plugin) {
        assert(!control);
        assert(!init_proc && !pool_proc && !graph_proc && !context_proc);
        ggml_backend_t legacy = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), NULL);
        assert(legacy != NULL);
        ggml_backend_free(legacy);
        ggml_backend_unload(reg);
        return 0;
    }
    assert(control && control() > 0);
    assert(context_proc != NULL);
    struct ggml_context_allocation_requirements_v1 context = { .struct_size = sizeof(context) };
    const struct ggml_init_params params = { .mem_size = 65, .no_alloc = true };
    assert(context_proc(params, &context));
    struct ggml_context * ctx = ggml_init(params);
    assert(ctx != NULL && ggml_get_mem_size(ctx) == context.allocated_buffer_bytes);
    ggml_free(ctx);
    assert(init_proc != NULL && pool_proc != NULL && graph_proc != NULL);
    struct ggml_backend_cpu_init_requirements_v1 init = { .struct_size = sizeof(init) };
    struct ggml_cpu_threadpool_requirements_v1 pool = { .struct_size = sizeof(pool) };
    assert(init_proc(&init) && pool_proc(1, &pool));
    assert(init.retained_requested_bytes > 0 && pool.total_requested_bytes > 0);
    ggml_backend_dev_t device = ggml_backend_reg_dev_get(reg, 0);
    assert(device != NULL);
    ggml_backend_t backend = ggml_backend_dev_init(device, NULL);
    assert(backend != NULL);
    const struct ggml_init_params graph_params = { .mem_size = 1024 * 1024 };
    ctx = ggml_init(graph_params);
    assert(ctx);
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, ggml_soft_max(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024)));
    struct ggml_backend_cpu_graph_requirements_v1 quote = { .struct_size = sizeof(quote) };
    assert(graph_proc(backend, graph, &quote) && quote.workspace_after_bytes > 0);
    ggml_free(ctx);
    ggml_backend_free(backend);
    ggml_backend_unload(reg);
    return 0;
}
