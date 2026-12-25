#include "ggml.h"
#include "ggml-cpu.h"

#include <assert.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

static atomic_int attempts;
static atomic_int successes;

struct ggml_compute_params;

bool __real_llamafile_sgemm(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
        const void * a, int64_t lda, const void * b, int64_t ldb, void * c, int64_t ldc,
        int a_type, int b_type, int c_type);

// The linker observes real SGEMM calls without adding a hook to the CPU backend.
bool __wrap_llamafile_sgemm(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
        const void * a, int64_t lda, const void * b, int64_t ldb, void * c, int64_t ldc,
        int a_type, int b_type, int c_type) {
    assert((a_type == GGML_TYPE_F16 && b_type == GGML_TYPE_F32) ||
           (a_type == GGML_TYPE_Q8_0 && b_type == GGML_TYPE_Q8_0));
    assert(c_type == GGML_TYPE_F32 && n > 1);
    atomic_fetch_add_explicit(&attempts, 1, memory_order_relaxed);
    const bool ok = __real_llamafile_sgemm(params, m, n, k, a, lda, b, ldb, c, ldc, a_type, b_type, c_type);
    if (ok) {
        atomic_fetch_add_explicit(&successes, 1, memory_order_relaxed);
    }
    return ok;
}

enum dispatch { bypassed, declined, accepted };

static void check_matmul(const char * name, enum ggml_type type, int k, int m, int n,
        int planes, int rhs_pad, bool use_ref, enum dispatch expected) {
    struct ggml_context * ctx = ggml_init((struct ggml_init_params) { 2u << 20, NULL, false });
    assert(ctx);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, type, k, m);
    struct ggml_tensor * storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k + rhs_pad, n, planes);
    struct ggml_tensor * b = rhs_pad ? ggml_view_3d(ctx, storage, k, n, planes, storage->nb[1], storage->nb[2], 0) : storage;
    float * x = malloc(sizeof(float)*k*m);
    assert(x);
    float * y = storage->data;
    // Exact integers separate stride, tail, and broadcast bugs from rounding.
    for (int i = 0; i < k*m; ++i) x[i] = i%13 - 6;
    for (int i = 0; i < (k + rhs_pad)*n*planes; ++i) y[i] = i%17 - 8;
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(x, a->data, k*m);
    } else if (type == GGML_TYPE_F32) {
        for (int i = 0; i < k*m; ++i) ((float *) a->data)[i] = x[i];
    } else {
        assert(ggml_quantize_chunk(type, x, a->data, 0, m, k, NULL) == ggml_nbytes(a));
    }

    struct ggml_tensor * c = ggml_mul_mat(ctx, a, b);
    float * z = c->data;
    for (int i = 0; i < m*n*planes; ++i) z[i] = NAN;
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, c);
    struct ggml_cplan plan = ggml_graph_plan(graph, 4, NULL);
    plan.use_ref = use_ref;
    plan.work_data = plan.work_size ? malloc(plan.work_size) : NULL;
    assert(!plan.work_size || plan.work_data);

    atomic_store(&attempts, 0);
    atomic_store(&successes, 0);
    assert(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    const int calls = atomic_load(&attempts);
    const int passed = atomic_load(&successes);
    if ((expected == bypassed && calls != 0) || (expected == declined && (calls == 0 || passed != 0)) ||
            (expected == accepted && (calls == 0 || calls != passed))) {
        fprintf(stderr, "%s: expected dispatch %d, got %d SGEMM calls (%d accepted)\n", name, expected, calls, passed);
        exit(1);
    }

    for (int j = 0; j < n*planes; ++j) {
        for (int i = 0; i < m; ++i) {
            const float value = z[j*m + i];
            assert(isfinite(value));
            if (type != GGML_TYPE_Q8_0) {
                float exact = 0;
                for (int h = 0; h < k; ++h) exact += x[k*i + h]*y[(k + rhs_pad)*j + h];
                assert(value == exact);
            }
        }
    }
    // The broadcast case must distinguish all weight rows even in the first output column.
    if (type == GGML_TYPE_F16 && planes > 1) {
        for (int i = 0; i < m; ++i) {
            for (int prev = 0; prev < i; ++prev) {
                assert(z[i] != z[prev]);
            }
        }
    }
    free(plan.work_data);
    free(x);
    ggml_free(ctx);
}

int main(void) {
    ggml_cpu_init();
#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
    const enum dispatch f16 = accepted;
#else
    const enum dispatch f16 = bypassed;
#endif
#if defined(EXPECT_SELECTIVE_Q8_0_SGEMM) && defined(__AVX2__) && !defined(__AVX512F__) && !defined(__AVXVNNI__)
    const enum dispatch q8 = accepted;
#else
    const enum dispatch q8 = bypassed;
#endif
    check_matmul("F16 broadcast and K tail", GGML_TYPE_F16, 37, 8, 7, 2, 0, false, f16);
    check_matmul("F16 rejected row tile", GGML_TYPE_F16, 32, 5, 3, 1, 0, false, f16 == accepted ? declined : bypassed);
    check_matmul("F16 single column", GGML_TYPE_F16, 32, 8, 1, 1, 0, false, bypassed);
    check_matmul("F16 reference", GGML_TYPE_F16, 32, 8, 4, 1, 0, true, bypassed);
    check_matmul("F16 padded RHS", GGML_TYPE_F16, 32, 8, 4, 1, 1, false, bypassed);
    check_matmul("F32 weights", GGML_TYPE_F32, 32, 8, 4, 1, 0, false, bypassed);
    check_matmul("converted Q8_0", GGML_TYPE_Q8_0, 64, 16, 4, 1, 0, false, q8);
    check_matmul("Q8_0 single column", GGML_TYPE_Q8_0, 64, 16, 1, 1, 0, false, bypassed);
    return 0;
}
