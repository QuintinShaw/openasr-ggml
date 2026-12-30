#pragma once

// Keep ISA-specific code out of the portable entry points. GCC checks OSXSAVE too.
#if defined(OPENASR_Q8_0_SGEMM) && defined(__linux__) && defined(__x86_64__) && defined(__AVX2__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12 && !defined(OPENASR_DISABLE_VNNI)
#define OPENASR_RUNTIME_VNNI 1
static inline int openasr_q8_isa(void) {
    if (__builtin_cpu_supports("avxvnni")) return 1;
    if (__builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bw")) return 2;
    return 0;
}
#endif
