#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

extern char ** environ;

static ggml_backend_meta_split_state mirrored(const ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    ggml_backend_meta_split_state state = {};
    state.axis       = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    state.nr[0]      = 1;
    state.n_segments = 1;
    return state;
}

// ops whose layouts this test asks about only while the connection is failed, and again once a server is back: one
// alone, the other in a graph
static ggml_tensor * new_product(ggml_context * ctx) {
    return ggml_mul(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8));
}

static ggml_tensor * new_difference(ggml_context * ctx) {
    return ggml_sub(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8));
}

// what a llama context calls before it schedules each graph
static void preprocess(ggml_backend_dev_t dev, ggml_cgraph * graph) {
    auto fn = (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_graph_preprocess");
    GGML_ASSERT(fn != nullptr);
    fn(dev, graph);
}

static bool port_open(const std::string & host, int port) {
    for (int i = 0; i < 600; i++) {
        const int fd = socket(AF_INET, SOCK_STREAM, 0);
        GGML_ASSERT(fd >= 0);
        sockaddr_in addr = {};
        addr.sin_family  = AF_INET;
        addr.sin_port    = htons((uint16_t) port);
        GGML_ASSERT(inet_pton(AF_INET, host.c_str(), &addr.sin_addr) == 1);
        const bool open = connect(fd, (const sockaddr *) &addr, sizeof(addr)) == 0;
        close(fd);
        if (open) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return false;
}

// starts the server binary on the endpoint again and writes its pid where the test script stops it
static pid_t start_server(const char * binary, const std::string & host, const std::string & port, const char * pid_file) {
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    const char * args[] = { binary, "--device", "CPU", "--host", host.c_str(), "--port", port.c_str(), nullptr };
    pid_t pid = 0;
    GGML_ASSERT(posix_spawn(&pid, binary, &actions, nullptr, const_cast<char **>(args), environ) == 0);
    posix_spawn_file_actions_destroy(&actions);
    FILE * f = fopen(pid_file, "w");
    GGML_ASSERT(f != nullptr);
    fprintf(f, "%d\n", (int) pid);
    fclose(f);
    return pid;
}

static void test_lost_backend(ggml_backend_dev_t meta, ggml_backend_dev_t cpu, pid_t server) {
    ggml_backend_t backends[] = { ggml_backend_dev_init(meta, nullptr), ggml_backend_dev_init(cpu, nullptr) };
    GGML_ASSERT(backends[0] && backends[1]);
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 8, false, false);
    ggml_init_params cache_params = {
        /* .mem_size   = */ 5*ggml_tensor_overhead() + 2*ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * cache_ctx = ggml_init(cache_params);
    ggml_tensor * cache = ggml_new_tensor_1d(cache_ctx, GGML_TYPE_F32, 16);
    ggml_backend_buffer_t split_buffer = ggml_backend_alloc_ctx_tensors(cache_ctx, backends[0]);
    GGML_ASSERT(split_buffer != nullptr);
    GGML_ASSERT(ggml_backend_dev_supports_op(meta, cache));
    ggml_cgraph * healthy = ggml_new_graph(cache_ctx);
    ggml_build_forward_expand(healthy, ggml_add_inplace(cache_ctx, cache, cache));
    GGML_ASSERT(ggml_backend_sched_split_graph(sched, healthy));
    GGML_ASSERT(ggml_backend_sched_get_n_splits(sched) > 0);
    ggml_backend_sched_reset(sched);

    // An in-place update must run on the split that holds its destination, even with a CPU in the scheduler.
    ggml_cgraph * update = ggml_new_graph(cache_ctx);
    ggml_tensor * row = ggml_new_tensor_1d(cache_ctx, GGML_TYPE_F32, 16);
    ggml_tensor * idx = ggml_new_tensor_1d(cache_ctx, GGML_TYPE_I64, 1);
    ggml_build_forward_expand(update, ggml_set_rows(cache_ctx, cache, row, idx));

    // The first new operation support query discovers the loss.
    GGML_ASSERT(ggml_backend_get_status(backends[0]) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(kill(server, SIGKILL) == 0);
    GGML_ASSERT(waitpid(server, nullptr, 0) == server);
    GGML_ASSERT(!ggml_backend_sched_split_graph(sched, update));
    GGML_ASSERT(ggml_backend_sched_get_n_splits(sched) == 0);
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, cache) == nullptr);
    GGML_ASSERT(ggml_backend_get_status(backends[0]) == GGML_STATUS_FAILED);
    GGML_ASSERT(!ggml_backend_sched_alloc_graph(sched, update));
    ggml_backend_sched_reset(sched);
    GGML_ASSERT(!ggml_backend_sched_reserve(sched, update));
    size_t sizes[2] = {};
    GGML_ASSERT(!ggml_backend_sched_reserve_size(sched, update, sizes));

    // A view must also keep its assigned backend when its source has no buffer yet.
    ggml_backend_sched_reset(sched);
    ggml_context * pending_ctx = ggml_init(cache_params);
    ggml_tensor * pending = ggml_new_tensor_1d(pending_ctx, GGML_TYPE_F32, 32);
    ggml_cgraph * pending_update = ggml_new_graph(pending_ctx);
    ggml_build_forward_expand(pending_update, ggml_scale_inplace(pending_ctx, pending, 2.0f));
    ggml_backend_sched_set_tensor_backend(sched, pending, backends[0]);
    GGML_ASSERT(!ggml_backend_sched_split_graph(sched, pending_update));

    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, pending) == nullptr);
    ggml_backend_buffer_t local = ggml_backend_alloc_ctx_tensors(pending_ctx, backends[1]);
    GGML_ASSERT(local != nullptr);
    GGML_ASSERT(ggml_backend_sched_split_graph(sched, pending_update));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, pending) == backends[1]);

    // The CPU has no fallback for flash attention with a BF16 query.
    ggml_backend_sched_reset(sched);
    ggml_context * attn_ctx = ggml_init(cache_params);
    ggml_tensor * q = ggml_new_tensor_1d(attn_ctx, GGML_TYPE_BF16, 64);
    ggml_tensor * k = ggml_new_tensor_1d(attn_ctx, GGML_TYPE_BF16, 64);
    ggml_tensor * v = ggml_new_tensor_1d(attn_ctx, GGML_TYPE_BF16, 64);
    ggml_tensor * attn = ggml_flash_attn_ext(attn_ctx, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
    GGML_ASSERT(!ggml_backend_supports_op(backends[1], attn));
    ggml_cgraph * no_fallback = ggml_new_graph(attn_ctx);
    ggml_build_forward_expand(no_fallback, attn);
    GGML_ASSERT(!ggml_backend_sched_split_graph(sched, no_fallback));

    ggml_backend_sched_free(sched);
    ggml_free(attn_ctx);
    ggml_backend_buffer_free(local);
    ggml_free(pending_ctx);
    ggml_backend_buffer_free(split_buffer);
    ggml_free(cache_ctx);
    ggml_backend_free(backends[0]);
    ggml_backend_free(backends[1]);
}

// A server that stops while a client holds a connection to it fails the client's later work, which the client's
// backend reports through its status, and the client process goes on: a model split across nodes loses a node without
// losing the node that serves it. Before, the first command to the stopped server aborted the client.

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 5);
    ggml_backend_load_all();

    const char * endpoint = argv[1];
    const pid_t  server   = (pid_t) atoi(argv[2]);
    const std::string host = std::string(endpoint).substr(0, std::string(endpoint).rfind(':'));
    const std::string port = std::string(endpoint).substr(std::string(endpoint).rfind(':') + 1);

    ggml_backend_reg_t rpc_reg = ggml_backend_rpc_add_server(endpoint);
    GGML_ASSERT(rpc_reg != nullptr);
    const uint32_t invalid_device = ggml_backend_reg_dev_count(rpc_reg);
    GGML_ASSERT(invalid_device > 0);
    GGML_ASSERT(ggml_backend_rpc_init(endpoint, invalid_device) == nullptr);
    GGML_ASSERT(ggml_backend_rpc_buffer_type(endpoint, invalid_device) == nullptr);
    GGML_ASSERT(ggml_backend_rpc_buffer_type(endpoint, invalid_device) == nullptr);
    GGML_ASSERT(ggml_backend_rpc_buffer_type(endpoint, 0) != nullptr);

    ggml_backend_t backend = ggml_backend_rpc_init(endpoint, 0);
    GGML_ASSERT(backend != nullptr);
    GGML_ASSERT(ggml_backend_rpc_init(endpoint, invalid_device) == nullptr);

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
    ggml_backend_dev_t meta = ggml_backend_meta_device(split_devs, 2, mirrored, nullptr);
    ggml_backend_buffer_type_t split_buft = ggml_backend_dev_buffer_type(meta);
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
    GGML_ASSERT(ggml_backend_rpc_init(endpoint, invalid_device) == nullptr);
    GGML_ASSERT(ggml_backend_rpc_buffer_type(endpoint, invalid_device) == nullptr);

    // later work fails where it is queued, without waiting on the server
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_FAILED);
    ggml_backend_tensor_get(sum, out, 0, sizeof(out));

    // the failed connection supports no op, and answers nothing for a graph
    ggml_init_params op_params = {
        /* .mem_size   = */ 6*ggml_tensor_overhead() + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * op_ctx = ggml_init(op_params);
    GGML_ASSERT(!ggml_backend_dev_supports_op(ggml_backend_get_device(backend), new_product(op_ctx)));
    ggml_cgraph * asked = ggml_new_graph(op_ctx);
    ggml_build_forward_expand(asked, new_difference(op_ctx));
    preprocess(ggml_backend_get_device(backend), asked);
    ggml_free(op_ctx);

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

    // a server back on the endpoint runs the ops it supports, those asked about while the connection was failed too
    const pid_t restarted = start_server(argv[3], host, port, argv[4]);
    GGML_ASSERT(port_open(host, std::stoi(port)));
    ggml_backend_t again = ggml_backend_rpc_init(endpoint, 0);
    GGML_ASSERT(again != nullptr);
    GGML_ASSERT(ggml_backend_get_status(again) == GGML_STATUS_SUCCESS);
    op_ctx = ggml_init(op_params);
    GGML_ASSERT(ggml_backend_dev_supports_op(ggml_backend_get_device(again), new_product(op_ctx)));
    GGML_ASSERT(ggml_backend_dev_supports_op(ggml_backend_get_device(again), new_difference(op_ctx)));
    ggml_free(op_ctx);
    test_lost_backend(meta, split_devs[0], restarted);
    ggml_backend_free(again);

    printf("ok\n");
    return 0;
}
