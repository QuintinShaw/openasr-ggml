// Static POSIX test with CPU_REPACK on and OpenMP off. See tests/CMakeLists.txt
// for translation-unit-local interception; the production ABI is unchanged.
#include "ggml-cpu.h"
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <pthread.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

// Track engine requests on the submitting thread, not allocator rounding or
// libc's own thread resources. Do not allocate from the tracker itself.
static thread_local bool tracing;
static struct { void * ptr; size_t bytes; } live[32];
static size_t current, peak;
static int fail_new, fail_sync, mutexes, conditions, workers;
static bool numa, fail_plan;

static void * record(void * ptr, size_t size) {
    if (!tracing || !ptr) return ptr;
    for (auto & slot : live) {
        if (slot.ptr) continue;
        slot = {ptr, size};
        current += size;
        if (current > peak) peak = current;
        return ptr;
    }
    std::abort();
}

static void release(void * ptr) {
    if (!tracing || !ptr) return;
    for (auto & slot : live) {
        if (slot.ptr != ptr) continue;
        current -= slot.bytes;
        slot = {};
        return;
    }
    std::abort();
}

extern "C" void * test_malloc(size_t n) { return record(std::malloc(n), n); }
extern "C" void test_free(void * p) { release(p); std::free(p); }
#ifdef __APPLE__
extern "C" kern_return_t test_vm_allocate(vm_map_t map, vm_address_t * p, vm_size_t n, int flags) {
    kern_return_t rc = vm_allocate(map, p, n, flags);
    if (!rc) record((void *) *p, n);
    return rc;
}
extern "C" kern_return_t test_vm_deallocate(vm_map_t map, vm_address_t p, vm_size_t n) {
    release((void *) p);
    return vm_deallocate(map, p, n);
}
#endif
extern "C" int test_posix_memalign(void ** p, size_t align, size_t n) {
    int rc = posix_memalign(p, align, n);
    if (!rc) record(*p, n);
    return rc;
}

void * operator new(size_t n) {
    if (tracing && fail_new && !--fail_new) throw std::bad_alloc();
    if (void * p = test_malloc(n)) return p;
    throw std::bad_alloc();
}
void * operator new[](size_t n) { return ::operator new(n); }
// Sanitizer runtimes may implement the nothrow overloads independently of
// throwing new. Route both paths through the same injection counter.
void * operator new(size_t n, const std::nothrow_t &) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
void * operator new[](size_t n, const std::nothrow_t & tag) noexcept { return ::operator new(n, tag); }
void operator delete(void * p, const std::nothrow_t &) noexcept { test_free(p); }
void operator delete[](void * p, const std::nothrow_t &) noexcept { test_free(p); }
void operator delete(void * p) noexcept { test_free(p); }
void operator delete[](void * p) noexcept { test_free(p); }
void operator delete(void * p, size_t) noexcept { test_free(p); }
void operator delete[](void * p, size_t) noexcept { test_free(p); }

extern "C" int test_pthread_mutex_init(pthread_mutex_t * m, const pthread_mutexattr_t * a) {
    if (fail_sync == 1) return ENOMEM;
    int rc = pthread_mutex_init(m, a);
    if (!rc) ++mutexes;
    return rc;
}
extern "C" int test_pthread_mutex_destroy(pthread_mutex_t * m) {
    assert(mutexes && !conditions);
    --mutexes;
    return pthread_mutex_destroy(m);
}
extern "C" int test_pthread_cond_init(pthread_cond_t * c, const pthread_condattr_t * a) {
    if (fail_sync == 2) return ENOMEM;
    int rc = pthread_cond_init(c, a);
    if (!rc) ++conditions;
    return rc;
}
extern "C" int test_pthread_cond_destroy(pthread_cond_t * c) {
    assert(conditions && !workers);
    --conditions;
    return pthread_cond_destroy(c);
}
extern "C" int test_pthread_create(pthread_t * t, const pthread_attr_t * a, void * (*fn)(void *), void * arg) {
    assert(mutexes && conditions);
    if (fail_sync == 3 && workers == 1) return EAGAIN;
    int rc = pthread_create(t, a, fn, arg);
    if (!rc) ++workers;
    return rc;
}
extern "C" int test_pthread_join(pthread_t t, void ** value) {
    assert(workers);
    --workers;
    return pthread_join(t, value);
}
static bool fail_device = true;
extern "C" ggml_backend_dev_t test_ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    return fail_device ? nullptr : ggml_backend_reg_dev_get(reg, index);
}
extern "C" bool test_ggml_is_numa() { return numa; }
extern "C" ggml_cplan test_ggml_graph_plan(const ggml_cgraph * graph, int threads, ggml_threadpool * pool) {
    if (fail_plan) throw std::bad_alloc();
    return ggml_graph_plan(graph, threads, pool);
}

int main() {
    auto * ctx = ggml_init({1024 * 1024, nullptr, false});
    auto make_graph = [ctx](int width) {
        auto * graph = ggml_new_graph_custom(ctx, 128, false);
        auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 3);
        ggml_set_zero(input);
        ggml_build_forward_expand(graph, ggml_soft_max(ctx, input));
        return graph;
    };
    auto * small = make_graph(1024);
    auto * large = make_graph(8192);
    // Registry translates a failed device constructor into a null device.
    assert(!ggml_backend_cpu_init());
    fail_device = false;
    auto * cold = ggml_backend_cpu_init();
    assert(cold);
    struct ggml_backend_cpu_init_requirements_v1 init = {};
    struct ggml_backend_cpu_graph_requirements_v1 quote = {};
    init.struct_size = sizeof(init);
    quote.struct_size = sizeof(quote);
    tracing = true;
    fail_new = 1;
    assert(!ggml_backend_cpu_init_requirements_v1(&init));
    assert(!fail_new && !current && !init.retained_requested_bytes);
    assert(!ggml_backend_cpu_graph_requirements_v1(cold, small, &quote));
    // Let the repack singleton survive, then fail vector growth. A retry
    // must not construct the singleton again or expose a partial vector.
    fail_new = 2;
    assert(!ggml_backend_cpu_init_requirements_v1(&init));
    assert(!fail_new && current && !init.retained_requested_bytes);
    assert(!ggml_backend_cpu_graph_requirements_v1(cold, small, &quote));
    assert(ggml_backend_cpu_init_requirements_v1(&init));
    std::printf("extension warmup peak=%zu retained=%zu\n", peak, current);
    const size_t globals = current;
    peak = current;
    assert(ggml_backend_cpu_init_requirements_v1(&init) && peak == globals);
    numa = true;
    assert(!ggml_backend_cpu_init_requirements_v1(&init));
    assert(!ggml_backend_cpu_graph_requirements_v1(cold, small, &quote));
    numa = false;
    fail_plan = true;
    assert(!ggml_backend_cpu_graph_requirements_v1(cold, small, &quote));
    assert(!quote.workspace_after_bytes);
    fail_plan = false;
    tracing = false;
    ggml_backend_free(cold);

    tracing = true;
    fail_new = 1;
    assert(!ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 4096));
    assert(!fail_new && current == globals && peak == globals + 4096);
    auto params = ggml_threadpool_params_default(3);
    for (fail_sync = 1; fail_sync <= 3; ++fail_sync) {
        assert(!ggml_threadpool_new(&params));
        assert(!mutexes && !conditions && !workers && current == globals);
    }
    fail_sync = 0;
    for (int ordinal = 1; ordinal <= 2; ++ordinal) {
        fail_new = ordinal;
        assert(!ggml_backend_cpu_init());
        assert(!fail_new && current == globals);
    }
    peak = current;
    auto * backend = ggml_backend_cpu_init();
    assert(backend && current == globals + init.retained_requested_bytes);
    assert(peak == globals + init.peak_requested_bytes);
    ggml_backend_cpu_set_n_threads(backend, 3);
    ggml_cgraph * graphs[] = { small, small, large };
    for (auto * graph : graphs) {
        const size_t before = current;
        peak = current;
        assert(ggml_backend_cpu_graph_requirements_v1(backend, graph, &quote));
        assert(quote.effective_threads == 3);
        assert(peak == before);
        if (quote.workspace_retained_delta_bytes) {
            fail_new = 1;
            assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_ALLOC_FAILED);
            assert(!fail_new && current == before);
        }
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        std::printf("graph peak=%zu quoted=%zu\n", peak - before, quote.incremental_peak_bytes);
        assert(peak - before == quote.incremental_peak_bytes);
        assert(current - before == quote.workspace_retained_delta_bytes);
    }
    ggml_backend_free(backend);
    assert(current == globals);
    tracing = false;
    ggml_free(ctx);
}
