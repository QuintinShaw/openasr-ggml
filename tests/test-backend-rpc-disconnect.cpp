#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"

#include <arpa/inet.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>

int main() {
    const int probe = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = 0;
    if (probe < 0 || bind(probe, (sockaddr *) &address, sizeof(address)) != 0) return 10;

    socklen_t length = sizeof(address);
    if (getsockname(probe, (sockaddr *) &address, &length) != 0) return 11;
    const unsigned port = ntohs(address.sin_port);
    close(probe);

    char endpoint[64];
    snprintf(endpoint, sizeof(endpoint), "127.0.0.1:%u", port);
    const pid_t child = fork();
    if (child < 0) return 12;
    if (child == 0) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) _exit(13);
        ggml_backend_rpc_start_server(endpoint, nullptr, 1, 1, &dev);
        _exit(14);
    }

    ggml_backend_t backend = nullptr;
    for (int i = 0; i < 80 && !backend; ++i) {
        usleep(50000);
        backend = ggml_backend_rpc_init(endpoint, 0);
    }
    if (!backend) {
        kill(child, SIGTERM);
        waitpid(child, nullptr, 0);
        return 15;
    }

    ggml_init_params params{ 1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * y = ggml_add(ctx, x, x);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    float input[4] = {1, 2, 3, 4};
    float output[4] = {};
    bool ok = buffer && ggml_backend_tensor_set(x, input, 0, sizeof(input)) == GGML_STATUS_SUCCESS &&
        ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS &&
        ggml_backend_tensor_get(y, output, 0, sizeof(output)) == GGML_STATUS_SUCCESS;
    for (int i = 0; i < 4; ++i) ok &= output[i] == 2*input[i];

    kill(child, SIGTERM);
    waitpid(child, nullptr, 0);
    const ggml_status submit = ggml_backend_tensor_set_async(backend, x, input, 0, sizeof(input));
    const ggml_status drain = ggml_backend_synchronize(backend);
    printf("rpc_output=%s submit=%d drain=%d\n", ok ? "ok" : "failed", submit, drain);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return ok && (submit != GGML_STATUS_SUCCESS || drain != GGML_STATUS_SUCCESS) ? 0 : 16;
}
