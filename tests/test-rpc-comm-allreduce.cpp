// An RPC server's COMM_ALLREDUCE reduces only a dense F32 partial whose floats are exactly the bytes its tensor spans,
// whatever the client sends.
//
// deserialize_tensor checks a tensor's data against its buffer for the bytes its strides span (ggml_nbytes), while the
// all-reduce paths (NCCL, the mesh, the pairwise exchange) read and write ne floats laid out densely from its data, in
// scratch sized from ggml_nbytes. A tensor whose strides span fewer bytes than its elements would take, or that is
// permuted, or not F32, is refused before any of them runs.
//
// Each case starts two servers on the CPU, each in a child process, pairs them with COMM_INIT (two ranks, no NCCL: the
// pairwise host exchange) and sends each an all-reduce. Rank 0's outcome tells a reduce that was done (rank 0 answers a
// GET_TENSOR afterwards), one it refused (the connection closed, and the server serves the next client) and one that
// ended the server apart. A case that has not finished within CASE_TIMEOUT_S (the two ranks waiting on each other) ends
// its servers and counts as timed out. The client speaks the wire protocol itself, so the structs below mirror
// ggml-rpc.cpp's.

#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"
#include "ggml-rpc/transport.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#pragma pack(push, 1)
struct wire_tensor {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[GGML_MAX_DIMS];
    uint32_t nb[GGML_MAX_DIMS];
    uint32_t op;
    int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char     name[GGML_MAX_NAME];
    int32_t  use_count;
};
struct hello_req     { uint8_t conn_caps[RPC_CONN_CAPS_SIZE]; };
struct hello_rsp     { uint8_t major, minor, patch, flags; uint8_t conn_caps[RPC_CONN_CAPS_SIZE]; };
struct alloc_req     { uint32_t device; uint64_t size; };
struct alloc_rsp     { uint64_t remote_ptr; uint64_t remote_size; };
struct base_req      { uint64_t remote_ptr; };
struct base_rsp      { uint64_t base_ptr; };
struct get_req       { wire_tensor tensor; uint64_t offset; uint64_t size; };
// upstream's COMM_INIT and COMM_ALLREDUCE, without this branch's flags and `zero`: a two-rank, host-path pair
struct comm_init_req { uint32_t device, rank, world, port; char host[64]; };
struct comm_init_rsp { uint8_t ok; };
struct allreduce_req { uint32_t device; wire_tensor tensor; };
#pragma pack(pop)

// the command numbers of ggml-rpc.cpp's rpc_cmd
enum : uint8_t {
    CMD_ALLOC_BUFFER = 0, CMD_BUFFER_GET_BASE = 3, CMD_SET_TENSOR = 6, CMD_GET_TENSOR = 8, CMD_HELLO = 14,
    CMD_COMM_INIT = 20, CMD_COMM_ALLREDUCE = 21,
};

static bool send_cmd(const socket_ptr & sock, uint8_t cmd, const void * msg, uint64_t size) {
    return sock->send_data(&cmd, 1) && sock->send_data(&size, sizeof(size)) && sock->send_data(msg, size) && sock->flush();
}

static bool recv_rsp(const socket_ptr & sock, void * msg, uint64_t size) {
    uint64_t got = 0;
    return sock->recv_data(&got, sizeof(got)) && got == size && sock->recv_data(msg, size);
}

template <typename Req, typename Rsp>
static bool call(const socket_ptr & sock, uint8_t cmd, const Req & req, Rsp & rsp) {
    return send_cmd(sock, cmd, &req, sizeof(req)) && recv_rsp(sock, &rsp, sizeof(rsp));
}

// a dense F32 tensor of `n` floats at `data`
static wire_tensor dense_f32(uint64_t buffer, uint64_t data, uint32_t n) {
    wire_tensor t = {};
    t.id     = data;
    t.type   = GGML_TYPE_F32;
    t.buffer = buffer;
    t.ne[0]  = n;
    t.nb[0]  = sizeof(float);
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        t.ne[i] = 1;
        t.nb[i] = n * sizeof(float);
    }
    t.data = data;
    return t;
}

static socket_ptr connect_to(int port) {
    for (int k = 0; k < 100; k++) {
        socket_ptr sock = socket_t::connect("127.0.0.1", port);
        if (sock != nullptr) {
            hello_req hreq = {};
            hello_rsp hrsp = {};
            if (call(sock, CMD_HELLO, hreq, hrsp) && hrsp.major == RPC_PROTO_MAJOR_VERSION) {
                return sock;
            }
            return nullptr;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return nullptr;
}

// a port no server listens on, other than those in `taken`. Above the ports the RPC tests' scripts take without
// checking (40000 to 50001, by their shell's pid), so that ctest -j cannot start this test's servers on one of them.
static int free_port(std::initializer_list<int> taken = {}) {
    for (int k = 0; k < 200; k++) {
        int p = 50100 + (int) ((std::chrono::steady_clock::now().time_since_epoch().count() / 1000 + k * 7919) % 9900);
        if (std::find(taken.begin(), taken.end(), p) == taken.end() && socket_t::create_server("127.0.0.1", p) != nullptr) {
            return p;
        }
    }
    return 0;
}

// the server's pid, or 0 when it could not be started
static pid_t start_server(int port) {
    const pid_t pid = fork();
    if (pid < 0) {
        return 0;
    }
    if (pid == 0) {
        ggml_backend_load_all();
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        const std::string endpoint = "127.0.0.1:" + std::to_string(port);
        ggml_backend_rpc_start_server(endpoint.c_str(), nullptr, 1, 1, &cpu);
        _exit(3);
    }
    return pid;
}

// one rank: its connection and a buffer of `size` bytes
struct rank_conn {
    socket_ptr sock;
    uint64_t   buffer = 0;
    uint64_t   base   = 0;
};

static bool open_rank(int port, uint64_t size, rank_conn & r) {
    r.sock = connect_to(port);
    alloc_rsp a = {};
    base_rsp  b = {};
    if (r.sock == nullptr || !call(r.sock, CMD_ALLOC_BUFFER, alloc_req{0, size}, a) || a.remote_ptr == 0 ||
            !call(r.sock, CMD_BUFFER_GET_BASE, base_req{a.remote_ptr}, b)) {
        return false;
    }
    r.buffer = a.remote_ptr;
    r.base   = b.base_ptr;
    return true;
}

static bool set_floats(rank_conn & r, uint64_t data, const std::vector<float> & v) {
    // SET_TENSOR: | rpc_tensor | cache_flag | offset | data |
    const wire_tensor t = dense_f32(r.buffer, data, (uint32_t) v.size());
    std::vector<uint8_t> msg(sizeof(t) + 1 + sizeof(uint64_t) + v.size() * sizeof(float), 0);
    memcpy(msg.data(), &t, sizeof(t));
    memcpy(msg.data() + sizeof(t) + 1 + sizeof(uint64_t), v.data(), v.size() * sizeof(float));
    return send_cmd(r.sock, CMD_SET_TENSOR, msg.data(), msg.size());
}

static bool get_floats(rank_conn & r, uint64_t data, std::vector<float> & v) {
    get_req req = {dense_f32(r.buffer, data, (uint32_t) v.size()), 0, v.size() * sizeof(float)};
    return send_cmd(r.sock, CMD_GET_TENSOR, &req, sizeof(req)) && recv_rsp(r.sock, v.data(), v.size() * sizeof(float));
}

static constexpr unsigned CASE_TIMEOUT_S = 30;

static volatile sig_atomic_t g_timed_out = 0;
static pid_t                 g_pids[2]   = {0, 0};

// kill(0, ...) and kill(-1, ...) signal process groups, so only a started server's pid is signalled or waited for
static void stop_server(pid_t pid) {
    if (pid > 0) {
        kill(pid, SIGKILL);
    }
}

static void on_timeout(int) {
    g_timed_out = 1;
    stop_server(g_pids[0]);
    stop_server(g_pids[1]);
}

enum class outcome { done, refused, server_ended, timed_out, setup_failed };

static const char * outcome_name(outcome o) {
    switch (o) {
        case outcome::done:         return "done";
        case outcome::refused:      return "refused (connection closed)";
        case outcome::server_ended: return "the server ended";
        case outcome::timed_out:    return "timed out";
        default:                    return "setup failed";
    }
}

// rank 0's and rank 1's partials: `n` floats each, rank 0's at the start of its buffer of `size0` bytes unless `t0`
// replaces its tensor, rank 1's dense. `check` sees rank 0's floats after a reduce that was done.
struct allreduce_case {
    uint32_t n;
    uint64_t size0;
    std::function<wire_tensor(const rank_conn &)> t0;
    std::function<std::string(const std::vector<float> &)> check;
};

static float partial0(uint32_t i) { return (float) (i % 64); }
static float partial1(uint32_t i) { return (float) (2 * (i % 64)); }

static outcome run_case_once(const allreduce_case & c, std::string & note) {
    const int port0 = free_port();
    const int port1 = free_port({port0});
    const int comm  = free_port({port0, port1});
    if (port0 == 0 || port1 == 0 || comm == 0) {
        note = "no free ports";
        return outcome::setup_failed;
    }
    const pid_t pid0 = start_server(port0);
    const pid_t pid1 = start_server(port1);
    if (pid0 == 0 || pid1 == 0) {
        stop_server(pid0);
        stop_server(pid1);
        if (pid0 > 0) {
            waitpid(pid0, nullptr, 0);
        }
        if (pid1 > 0) {
            waitpid(pid1, nullptr, 0);
        }
        note = "a server could not be started";
        return outcome::setup_failed;
    }
    // ends both servers if the case outlives CASE_TIMEOUT, which fails the reads waiting on them. An alarm rather than
    // a thread: on macOS a child forked after the parent started a thread may not initialize Metal
    g_pids[0]    = pid0;
    g_pids[1]    = pid1;
    g_timed_out  = 0;
    signal(SIGALRM, on_timeout);
    alarm(CASE_TIMEOUT_S);
    outcome result = outcome::setup_failed;
    rank_conn r0, r1;
    std::vector<float> v0(c.n), v1(c.n);
    for (uint32_t i = 0; i < c.n; i++) {
        v0[i] = partial0(i);
        v1[i] = partial1(i);
    }
    comm_init_req i0 = {0, 0, 2, (uint32_t) comm, ""};
    comm_init_req i1 = {0, 1, 2, (uint32_t) comm, "127.0.0.1"};
    comm_init_rsp ok0 = {}, ok1 = {};
    // rank 0 waits in accept until rank 1 connects, so both requests go out before either response is read
    if (!open_rank(port0, c.size0, r0) || !open_rank(port1, (uint64_t) c.n * sizeof(float), r1)) {
        note = "a rank's server did not take the connection or the buffer";
    } else if (!set_floats(r0, r0.base, std::vector<float>(v0.begin(), v0.begin() + std::min<size_t>(v0.size(), c.size0 / sizeof(float)))) ||
            !set_floats(r1, r1.base, v1)) {
        note = "the partials were not written";
    } else if (!send_cmd(r0.sock, CMD_COMM_INIT, &i0, sizeof(i0)) || !send_cmd(r1.sock, CMD_COMM_INIT, &i1, sizeof(i1)) ||
            !recv_rsp(r0.sock, &ok0, sizeof(ok0)) || !recv_rsp(r1.sock, &ok1, sizeof(ok1)) || !ok0.ok || !ok1.ok) {
        note = "COMM_INIT failed";
    } else {
        allreduce_req a0 = {0, c.t0 ? c.t0(r0) : dense_f32(r0.buffer, r0.base, c.n)};
        allreduce_req a1 = {0, dense_f32(r1.buffer, r1.base, c.n)};
        send_cmd(r0.sock, CMD_COMM_ALLREDUCE, &a0, sizeof(a0));
        send_cmd(r1.sock, CMD_COMM_ALLREDUCE, &a1, sizeof(a1));
        // the all-reduce has no response: a read after it answers once it is done
        std::vector<float> out(std::min<size_t>(c.n, c.size0 / sizeof(float)));
        if (get_floats(r0, r0.base, out)) {
            result = outcome::done;
            note   = c.check ? c.check(out) : "";
        } else {
            r0.sock.reset();
            result = connect_to(port0) != nullptr ? outcome::refused : outcome::server_ended;
        }
    }
    alarm(0);
    stop_server(pid0);
    stop_server(pid1);
    waitpid(pid0, nullptr, 0);
    waitpid(pid1, nullptr, 0);
    return g_timed_out ? outcome::timed_out : result;
}

// A case's servers bind ports this test found free, and ctest -j runs other RPC tests that take ports in the same
// range, so a port can be taken before a server binds it ("[comm_init] failed to listen on comm port"). Such a case
// did not get to its all-reduce, and runs again on fresh ports; every outcome after setup counts as it is.
static outcome run_case(const allreduce_case & c, std::string & note) {
    outcome result = outcome::setup_failed;
    for (int attempt = 0; attempt < 3 && result == outcome::setup_failed; attempt++) {
        note.clear();
        result = run_case_once(c, note);
    }
    return result;
}

static int failures = 0;

static void expect(const char * what, outcome got, outcome want, const std::string & note) {
    const bool ok = got == want && (got != outcome::done || note == "summed");
    printf("%s: %s%s%s: %s\n", what, outcome_name(got), note.empty() ? "" : ", ", note.c_str(), ok ? "ok" : "FAILED");
    failures += ok ? 0 : 1;
}

// rank 0's floats are each the sum of the two partials
static std::string summed(const std::vector<float> & out) {
    for (uint32_t i = 0; i < out.size(); i++) {
        if (out[i] != partial0(i) + partial1(i)) {
            return "float " + std::to_string(i) + " is " + std::to_string(out[i]) + ", not the sum";
        }
    }
    return "summed";
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (!rpc_transport_init()) {
        fprintf(stderr, "no transport\n");
        return 2;
    }
    std::string note;

    // controls: dense F32 partials are summed, on the F32 wire (fewer than 32768 floats) and the BF16 one (the sums are
    // small integers, which BF16 holds exactly)
    note.clear();
    expect("dense partials of 64 floats", run_case({64, 64 * sizeof(float), nullptr, summed}, note), outcome::done, note);
    note.clear();
    expect("dense partials of 40000 floats (BF16 wire)", run_case({40000, 40000 * sizeof(float), nullptr, summed}, note),
           outcome::done, note);

    // strides of 0: the tensor spans 4 bytes, in the last 4 of a 4 KiB buffer, while it holds 70000 floats
    note.clear();
    expect("a partial whose strides span fewer bytes than its floats", run_case({70000, 4096, [](const rank_conn & r) {
        wire_tensor t = dense_f32(r.buffer, r.base + 4096 - sizeof(float), 70000);
        memset(t.nb, 0, sizeof(t.nb));
        return t;
    }, nullptr}, note), outcome::refused, note);

    // permuted: two rows of 64 floats interleaved, the right byte count but not dense
    note.clear();
    expect("a permuted partial", run_case({128, 128 * sizeof(float), [](const rank_conn & r) {
        wire_tensor t = dense_f32(r.buffer, r.base, 64);
        t.ne[1] = 2;
        t.nb[0] = 2 * sizeof(float);
        t.nb[1] = sizeof(float);
        t.nb[2] = t.nb[3] = 128 * sizeof(float);
        return t;
    }, nullptr}, note), outcome::refused, note);

    // F16: the client sends only F32 partials
    note.clear();
    expect("an F16 partial", run_case({128, 128 * sizeof(float), [](const rank_conn & r) {
        wire_tensor t = dense_f32(r.buffer, r.base, 128);
        t.type  = GGML_TYPE_F16;
        t.nb[0] = sizeof(uint16_t);
        t.nb[1] = t.nb[2] = t.nb[3] = 128 * sizeof(uint16_t);
        return t;
    }, nullptr}, note), outcome::refused, note);

    return failures == 0 ? 0 : 1;
}
