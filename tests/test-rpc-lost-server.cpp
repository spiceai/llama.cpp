#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <thread>

// A server that stops while a client holds a connection to it fails the client's later work, which the client's
// backend reports through its status, and the client process goes on: a model split across nodes loses a node without
// losing the node that serves it. Before, the first command to the stopped server aborted the client.

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 3);
    ggml_backend_load_all();

    const char * endpoint = argv[1];
    const pid_t  server   = (pid_t) atoi(argv[2]);

    ggml_backend_t backend = ggml_backend_rpc_init(endpoint, 0);
    GGML_ASSERT(backend != nullptr);

    ggml_init_params params = {
        /* .mem_size   = */ 3*ggml_tensor_overhead() + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);
    ggml_tensor * a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * b   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * sum = ggml_add(ctx, a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer != nullptr);

    const float a_data[4] = { 1, 2, 3, 4 };
    const float b_data[4] = { 10, 20, 30, 40 };
    ggml_backend_tensor_set(a, a_data, 0, sizeof(a_data));
    ggml_backend_tensor_set(b, b_data, 0, sizeof(b_data));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    float out[4] = {};
    ggml_backend_tensor_get(sum, out, 0, sizeof(out));
    for (int i = 0; i < 4; i++) {
        GGML_ASSERT(out[i] == a_data[i] + b_data[i]);
    }
    GGML_ASSERT(ggml_backend_get_status(backend) == GGML_STATUS_SUCCESS);

    GGML_ASSERT(kill(server, SIGKILL) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    // queued before the client learns that the server is gone: the status reports what the queue could not do
    ggml_backend_graph_compute_async(backend, graph);
    ggml_backend_tensor_get_async(backend, sum, out, 0, sizeof(out));
    ggml_backend_synchronize(backend);
    GGML_ASSERT(ggml_backend_get_status(backend) == GGML_STATUS_FAILED);

    // later work fails where it is queued, without waiting on the server
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_FAILED);
    ggml_backend_tensor_get(sum, out, 0, sizeof(out));

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);

    // a new backend connects again, rather than take the failed connection: nothing listens there now
    GGML_ASSERT(ggml_backend_rpc_init(endpoint, 0) == nullptr);

    printf("ok\n");
    return 0;
}
