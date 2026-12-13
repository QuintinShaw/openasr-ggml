#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static void set_visible_devices(const char * value) {
#ifdef _WIN32
    assert(_putenv_s("GGML_VK_VISIBLE_DEVICES", value != nullptr ? value : "") == 0);
#else
    if (value != nullptr) {
        assert(setenv("GGML_VK_VISIBLE_DEVICES", value, 1) == 0);
    } else {
        assert(unsetenv("GGML_VK_VISIBLE_DEVICES") == 0);
    }
#endif
}

static void test_retry_after_failed_instance_initialization() {
    const char * current = std::getenv("GGML_VK_VISIBLE_DEVICES");
    const std::string saved = current != nullptr ? current : "";
    const bool had_value = current != nullptr;

    set_visible_devices("999999");
    assert(ggml_backend_vk_reg() == nullptr);

    set_visible_devices(had_value ? saved.c_str() : nullptr);
    ggml_backend_reg_t reg = ggml_backend_vk_reg();
    assert(reg != nullptr);
    assert(ggml_backend_reg_dev_count(reg) > 0);
}

static void test_capture_observation() {
    ggml_backend_t backend = ggml_backend_vk_init(0);
    GGML_ASSERT(backend != nullptr);
    const auto * api = ggml_backend_graph_lifecycle_api_for_backend_v1(backend);
    GGML_ASSERT(api != nullptr && api->abi_version == GGML_BACKEND_GRAPH_LIFECYCLE_ABI_V1);
    GGML_ASSERT(api->struct_size >= sizeof(*api) && api->capabilities == 0);
    ggml_context * ctx = ggml_init({ggml_graph_overhead(), nullptr, true});
    GGML_ASSERT(ctx != nullptr);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_backend_graph_lifecycle_observation_v1 observed = {};
    const auto observe = [&](const ggml_cgraph * target) {
        return ggml_backend_graph_lifecycle_api_observe_v1(api, backend, target, &observed);
    };
    GGML_ASSERT(observe(graph) == GGML_STATUS_FAILED);
    observed.struct_size = sizeof(observed);
    GGML_ASSERT(observe(nullptr) == GGML_STATUS_FAILED);
    observed.flags = GGML_BACKEND_GRAPH_LIFECYCLE_CAPTURE_SUPPORTED_V1;
    observed.last_executable_change = GGML_BACKEND_GRAPH_EXECUTABLE_CHANGE_INSTANTIATED_V1;
    observed.executable_generation = 42;
    GGML_ASSERT(observe(graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(observed.abi_version == GGML_BACKEND_GRAPH_LIFECYCLE_ABI_V1);
    GGML_ASSERT(observed.flags == 0 && observed.executable_generation == 0);
    GGML_ASSERT(observed.last_executable_change == GGML_BACKEND_GRAPH_EXECUTABLE_CHANGE_NONE_V1);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--retry-after-failure") == 0) {
        test_retry_after_failed_instance_initialization();
        return 0;
    }

    constexpr size_t worker_count = 8;
    constexpr size_t iterations = 8;

    std::atomic<size_t> ready{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> workers;
    workers.reserve(worker_count);

    for (size_t worker = 0; worker < worker_count; ++worker) {
        workers.emplace_back([&ready, &start, iterations]() {
            ready.fetch_add(1, std::memory_order_release);
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }

            for (size_t iteration = 0; iteration < iterations; ++iteration) {
                ggml_backend_reg_t reg = ggml_backend_vk_reg();
                assert(reg != nullptr);
                assert(ggml_backend_reg_dev_count(reg) > 0);

                ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
                assert(dev != nullptr);

                ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
                assert(buft != nullptr);
                assert(ggml_backend_buft_get_alignment(buft) > 0);

                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                assert(backend != nullptr);
                assert(ggml_backend_is_vk(backend));
                ggml_backend_free(backend);
            }
        });
    }

    while (ready.load(std::memory_order_acquire) != worker_count) {
        std::this_thread::yield();
    }
    start.store(true, std::memory_order_release);

    for (std::thread & worker : workers) {
        worker.join();
    }
    test_capture_observation();

    return 0;
}
