#pragma once

#include <charconv>
#include <cstdio>
#include <cstring>
#include <cstdint>

// MemAvailable includes reclaimable cache. Missing or malformed estimates
// must not inflate the sysinfo fallback; zero is a valid estimate.
static inline size_t ggml_linux_available_bytes(FILE * file, size_t total, size_t fallback) {
    char line[256];
    constexpr char key[] = "MemAvailable:";
    while (file && fgets(line, sizeof(line), file)) {
        if (strncmp(line, key, sizeof(key) - 1) != 0) {
            continue;
        }
        const char * start = line + sizeof(key) - 1;
        start += strspn(start, " \t");
        size_t kb = 0;
        const auto value = std::from_chars(start, start + strlen(start), kb);
        if (value.ec == std::errc{} && kb <= total / 1024 &&
                strcmp(value.ptr + strspn(value.ptr, " \t"), "kB\n") == 0) {
            return kb * 1024;
        }
        break;
    }
    return fallback <= total ? fallback : total;
}

#if defined(__linux__)
#include <sys/sysinfo.h>

static inline void ggml_linux_host_memory(size_t * available, size_t * total) {
    struct sysinfo status = {};
    if (sysinfo(&status) != 0 || !status.mem_unit || status.totalram > SIZE_MAX / status.mem_unit) {
        *available = *total = 0;
        return;
    }
    *total = status.totalram * status.mem_unit;
    const size_t fallback = status.freeram <= status.totalram && status.bufferram <= status.totalram - status.freeram
        ? (status.freeram + status.bufferram) * status.mem_unit : 0;
    FILE * file = fopen("/proc/meminfo", "r");
    *available = ggml_linux_available_bytes(file, *total, fallback);
    if (file) {
        fclose(file);
    }
}
#endif
