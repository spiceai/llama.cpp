#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <thread>

static ggml_backend_meta_split_state mirrored(const ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    ggml_backend_meta_split_state state = {};
    state.axis       = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    state.nr[0]      = 1;
    state.n_segments = 1;
    return state;
}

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
    GGML_ASSERT(!ggml_backend_rpc_connection_failed(endpoint));

    // a split across this process's CPU and the server, as a model split across nodes holds its buffers
    ggml_backend_dev_t split_devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), ggml_backend_get_device(backend) };
    ggml_backend_buffer_type_t split_buft = ggml_backend_dev_buffer_type(ggml_backend_meta_device(split_devs, 2, mirrored, nullptr));
    ggml_backend_buffer_t split_buffer = ggml_backend_buft_alloc_buffer(split_buft, 64);
    GGML_ASSERT(split_buffer != nullptr);
    ggml_backend_buffer_free(split_buffer);

    GGML_ASSERT(kill(server, SIGKILL) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    // queued before the client learns that the server is gone: the status reports what the queue could not do
    ggml_backend_graph_compute_async(backend, graph);
    ggml_backend_tensor_get_async(backend, sum, out, 0, sizeof(out));
    ggml_backend_synchronize(backend);
    GGML_ASSERT(ggml_backend_get_status(backend) == GGML_STATUS_FAILED);
    GGML_ASSERT(ggml_backend_rpc_connection_failed(endpoint));

    // later work fails where it is queued, without waiting on the server
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_FAILED);
    ggml_backend_tensor_get(sum, out, 0, sizeof(out));

    // a buffer on the failed connection is refused, as by a device without the memory, and so is a split's buffer
    GGML_ASSERT(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), 64) == nullptr);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer(split_buft, 64) == nullptr);
    ggml_init_params split_params = {
        /* .mem_size   = */ ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * split_ctx = ggml_init(split_params);
    ggml_tensor * split_tensor = ggml_new_tensor_1d(split_ctx, GGML_TYPE_F32, 4);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft(split_ctx, split_buft) == nullptr);
    GGML_ASSERT(split_tensor->buffer == nullptr && split_tensor->data == nullptr);
    ggml_free(split_ctx);

    // a new backend takes the failed connection while this one holds it, rather than connect again
    ggml_backend_t second = ggml_backend_rpc_init(endpoint, 0);
    GGML_ASSERT(second != nullptr);
    GGML_ASSERT(ggml_backend_get_status(second) == GGML_STATUS_FAILED);
    GGML_ASSERT(ggml_backend_graph_compute(second, graph) == GGML_STATUS_FAILED);
    ggml_backend_free(second);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    // nothing holds the failed connection any more
    GGML_ASSERT(!ggml_backend_rpc_connection_failed(endpoint));

    // a new backend connects again, rather than take the failed connection: nothing listens there now
    GGML_ASSERT(ggml_backend_rpc_init(endpoint, 0) == nullptr);

    printf("ok\n");
    return 0;
}
