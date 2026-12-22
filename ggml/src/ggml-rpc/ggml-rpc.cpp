#include "ggml-rpc.h"
#include "ggml-impl.h"
#include "nccl-wire.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "transport.h"
#include "log.h"

#include <array>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include <queue>
#include <type_traits>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <limits>
#include <atomic>
#include <new>
#if !defined(_WIN32)
#  include <arpa/inet.h>
#  include <ifaddrs.h>
#  include <net/if.h>
#  include <netinet/in.h>
#endif

namespace fs = std::filesystem;

// all RPC structures must be packed
#pragma pack(push, 1)
// ggml_tensor is serialized into rpc_tensor
struct rpc_tensor {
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
    char name[GGML_MAX_NAME];

    int32_t use_count;
};

static_assert(sizeof(rpc_tensor) % 8 == 0, "rpc_tensor size must be multiple of 8");

// RPC commands
enum rpc_cmd {
    RPC_CMD_ALLOC_BUFFER = 0,
    RPC_CMD_GET_ALIGNMENT,
    RPC_CMD_GET_MAX_SIZE,
    RPC_CMD_BUFFER_GET_BASE,
    RPC_CMD_FREE_BUFFER,
    RPC_CMD_BUFFER_CLEAR,
    RPC_CMD_SET_TENSOR,
    RPC_CMD_SET_TENSOR_HASH,
    RPC_CMD_GET_TENSOR,
    RPC_CMD_COPY_TENSOR,
    RPC_CMD_GRAPH_COMPUTE,
    RPC_CMD_GET_DEVICE_MEMORY,
    RPC_CMD_INIT_TENSOR,
    RPC_CMD_GET_ALLOC_SIZE,
    RPC_CMD_HELLO,
    RPC_CMD_DEVICE_COUNT,
    RPC_CMD_GRAPH_RECOMPUTE,
    RPC_CMD_MEMSET_TENSOR,
    RPC_CMD_SET_TENSOR_2D,
    RPC_CMD_GET_TENSOR_2D,
    RPC_CMD_COMM_INIT,
    RPC_CMD_COMM_ALLREDUCE,
    RPC_CMD_COMM_FREE,
    RPC_CMD_SUPPORTS_OP_BATCH,
    RPC_CMD_SUPPORTS_OP,
    RPC_CMD_SET_TENSOR_MULTI,
    RPC_CMD_NONE,
    RPC_CMD_COUNT,
};

static_assert(RPC_CMD_HELLO == 14, "RPC_CMD_HELLO must be always 14");

static const char * rpc_cmd_name(enum rpc_cmd cmd) {
    switch (cmd) {
        case RPC_CMD_ALLOC_BUFFER:      return "ALLOC_BUFFER";
        case RPC_CMD_GET_ALIGNMENT:     return "GET_ALIGNMENT";
        case RPC_CMD_GET_MAX_SIZE:      return "GET_MAX_SIZE";
        case RPC_CMD_BUFFER_GET_BASE:   return "BUFFER_GET_BASE";
        case RPC_CMD_FREE_BUFFER:       return "FREE_BUFFER";
        case RPC_CMD_BUFFER_CLEAR:      return "BUFFER_CLEAR";
        case RPC_CMD_SET_TENSOR:        return "SET_TENSOR";
        case RPC_CMD_SET_TENSOR_HASH:   return "SET_TENSOR_HASH";
        case RPC_CMD_GET_TENSOR:        return "GET_TENSOR";
        case RPC_CMD_COPY_TENSOR:       return "COPY_TENSOR";
        case RPC_CMD_GRAPH_COMPUTE:     return "GRAPH_COMPUTE";
        case RPC_CMD_GET_DEVICE_MEMORY: return "GET_DEVICE_MEMORY";
        case RPC_CMD_INIT_TENSOR:       return "INIT_TENSOR";
        case RPC_CMD_GET_ALLOC_SIZE:    return "GET_ALLOC_SIZE";
        case RPC_CMD_HELLO:             return "HELLO";
        case RPC_CMD_DEVICE_COUNT:      return "DEVICE_COUNT";
        case RPC_CMD_GRAPH_RECOMPUTE:   return "GRAPH_RECOMPUTE";
        case RPC_CMD_MEMSET_TENSOR:     return "MEMSET_TENSOR";
        case RPC_CMD_SET_TENSOR_2D:     return "SET_TENSOR_2D";
        case RPC_CMD_GET_TENSOR_2D:     return "GET_TENSOR_2D";
        case RPC_CMD_COMM_INIT:         return "COMM_INIT";
        case RPC_CMD_COMM_ALLREDUCE:    return "COMM_ALLREDUCE";
        case RPC_CMD_COMM_FREE:         return "COMM_FREE";
        case RPC_CMD_SUPPORTS_OP_BATCH: return "SUPPORTS_OP_BATCH";
        case RPC_CMD_SUPPORTS_OP:       return "SUPPORTS_OP";
        case RPC_CMD_SET_TENSOR_MULTI:  return "SET_TENSOR_MULTI";
        case RPC_CMD_NONE:              return "NONE";
        default:                        return "UNKNOWN";
    }
}

// Try RPC_CMD_SET_TENSOR_HASH first when data size is larger than this threshold
const size_t HASH_THRESHOLD = 10 * 1024 * 1024;

// Maximum number of graphs cached per device; client and server must use the same value
// so that both sides clear their caches at the same point in the message stream
const size_t GRAPH_CACHE_MAX = 1024;

struct rpc_msg_hello_req {
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

// server feature flags in rpc_msg_hello_rsp::flags
enum rpc_dispatcher_flags : uint8_t {
    RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH = 1 << 0, // client should try SET_TENSOR_HASH before sending tensor data
};

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
    uint8_t flags;
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

struct rpc_msg_device_count_rsp {
    uint32_t device_count;
};

struct rpc_msg_get_alloc_size_req {
    uint32_t   device;
    rpc_tensor tensor;
    rpc_tensor srcs[GGML_MAX_SRC];
};

struct rpc_msg_get_alloc_size_rsp {
    uint64_t alloc_size;
};

struct rpc_msg_supports_op_req {
    uint32_t   device;
    rpc_tensor tensor;
    rpc_tensor srcs[GGML_MAX_SRC];
    // view_src of the op, then of each src
    rpc_tensor view_srcs[1 + GGML_MAX_SRC];
};

struct rpc_msg_supports_op_rsp {
    uint8_t result;
};

struct rpc_msg_init_tensor_req {
    rpc_tensor tensor;
};

struct rpc_msg_alloc_buffer_req {
    uint32_t device;
    uint64_t size;
};

struct rpc_msg_alloc_buffer_rsp {
    uint64_t remote_ptr;
    uint64_t remote_size;
};

struct rpc_msg_get_alignment_req {
    uint32_t device;
};

struct rpc_msg_get_alignment_rsp {
    uint64_t alignment;
};

struct rpc_msg_get_max_size_req {
    uint32_t device;
};

struct rpc_msg_get_max_size_rsp {
    uint64_t max_size;
};

struct rpc_msg_buffer_get_base_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_get_base_rsp {
    uint64_t base_ptr;
};

struct rpc_msg_free_buffer_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_clear_req {
    uint64_t remote_ptr;
    uint8_t value;
};

struct rpc_msg_memset_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
    uint8_t value;
};

struct rpc_msg_set_tensor_hash_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t hash;
};

struct rpc_msg_set_tensor_hash_rsp {
    uint8_t result;
};

struct rpc_msg_get_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
};

struct rpc_msg_copy_tensor_req {
    rpc_tensor src;
    rpc_tensor dst;
};

struct rpc_msg_copy_tensor_rsp {
    uint8_t result;
};

struct rpc_msg_get_device_memory_req {
    uint32_t device;
};

struct rpc_msg_get_device_memory_rsp {
    uint64_t free_mem;
    uint64_t total_mem;
};

struct rpc_msg_graph_recompute_req {
    uint32_t device;
    uint64_t uid;
};

// GET_TENSOR_2D request and SET_TENSOR_2D header
struct rpc_msg_tensor_2d_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
    uint64_t n_copies;
    uint64_t stride;
};

// RPC_COMM_FLAG_*: how the client asks both ranks to reduce, so the two servers always agree
static constexpr uint32_t RPC_COMM_FLAG_NCCL     = 1u; // through NCCL when both servers can (GGML_RPC_COMM_NCCL=1)
static constexpr uint32_t RPC_COMM_FLAG_WIRE_F32 = 2u; // host path: every partial as F32 (GGML_RPC_COMM_WIRE_F32=1)
static constexpr uint32_t RPC_COMM_FLAG_MESH     = 4u; // two ranks through the mesh, as more always go (GGML_RPC_COMM_MESH=1)

// the most ranks one comm joins; more than two connect every pair of ranks directly (a full mesh)
static constexpr uint32_t RPC_COMM_MAX_WORLD = 8;

// the byte the two servers of a pair exchange once each has tried to initialize its NCCL communicator: nccl-wire.h

struct rpc_msg_comm_init_req {
    uint32_t device;
    uint32_t rank;
    uint32_t world;
    uint32_t port;      // two ranks: rank 0 listens on it; more: rank r listens on port + r
    char     host[64];  // two ranks, rank 1: rank 0's host
    uint32_t flags;     // RPC_COMM_FLAG_*, the same for every rank; sent only when one is set or world > 2
    char     hosts[RPC_COMM_MAX_WORLD][64]; // world > 2: hosts[j] is where this rank reaches rank j, for each j < rank
};

// a COMM_INIT with no RPC_COMM_FLAG_* set is upstream's request, without the flags, so that a client that sets no
// flag and a server without them (or the reverse) still agree on its size; the hosts follow only for world > 2
static constexpr size_t RPC_COMM_INIT_REQ_SIZE_NO_FLAGS = offsetof(rpc_msg_comm_init_req, flags);
static constexpr size_t RPC_COMM_INIT_REQ_SIZE_PAIR     = offsetof(rpc_msg_comm_init_req, hosts);
static_assert(RPC_COMM_INIT_REQ_SIZE_NO_FLAGS == 80, "COMM_INIT without flags must stay upstream's 80 bytes");

// world > 2: what precedes each partial on a mesh link, so that a rank about to sum another all-reduce's partial, or one
// of another size, fails instead
struct rpc_comm_part_hdr {
    uint64_t seq;    // the sender's all-reduce count, 1 for its first
    uint64_t nbytes; // the F32 bytes that follow
};
static_assert(sizeof(rpc_comm_part_hdr) % sizeof(float) == 0, "the partial after the header must stay F32-aligned");

// world > 2: when every link is RDMA, partials up to this size fit each peer's receive ring, so a rank sends to every peer
// before receiving; larger ones go as pieces of this size, each the same way (rpc_comm_mesh_chunked), and every partial
// of a mesh with a TCP link goes pair by pair (rpc_comm_mesh_eager)
static constexpr size_t RPC_COMM_MESH_EAGER_BYTES = 1024 * 1024;

struct rpc_msg_comm_init_rsp {
    uint8_t ok;
};

struct rpc_msg_comm_allreduce_req {
    uint32_t   device;
    rpc_tensor tensor;
    // this rank's share of the work was empty (the meta backend disabled its node), so its partial is garbage: the rank
    // contributes zeros. Only the mesh comm takes it, and only a request with it set carries it.
    uint32_t   zero;
};

// a COMM_ALLREDUCE whose `zero` is not set is sent without it, as upstream's request, so that a client and a server of
// which only one has the field still agree on its size
static constexpr size_t RPC_COMM_ALLREDUCE_REQ_SIZE_NO_ZERO = offsetof(rpc_msg_comm_allreduce_req, zero);
static_assert(RPC_COMM_ALLREDUCE_REQ_SIZE_NO_ZERO == sizeof(uint32_t) + sizeof(rpc_tensor),
              "COMM_ALLREDUCE without zero must stay upstream's device and tensor");

struct rpc_msg_comm_free_req {
    uint32_t device;
};

// SET_TENSOR header, followed by the data
struct rpc_msg_set_tensor_req {
    rpc_tensor tensor;
    uint8_t    cache_flag;
    uint64_t   offset;
};

// GRAPH_COMPUTE header, followed by the node ids and the tensors
struct rpc_msg_graph_compute_req {
    uint32_t device;
    uint64_t uid;
    uint32_t n_nodes;
};

#pragma pack(pop)

// request and response types of the commands with fixed-size requests, void when there is no response
template <rpc_cmd cmd> struct rpc_msg_types;

#define RPC_MSG_TYPES(cmd, req_t, rsp_t) \
    template <> struct rpc_msg_types<cmd> { using req = req_t; using rsp = rsp_t; }

RPC_MSG_TYPES(RPC_CMD_ALLOC_BUFFER,      rpc_msg_alloc_buffer_req,      rpc_msg_alloc_buffer_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_ALIGNMENT,     rpc_msg_get_alignment_req,     rpc_msg_get_alignment_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_MAX_SIZE,      rpc_msg_get_max_size_req,      rpc_msg_get_max_size_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_ALLOC_SIZE,    rpc_msg_get_alloc_size_req,    rpc_msg_get_alloc_size_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_DEVICE_MEMORY, rpc_msg_get_device_memory_req, rpc_msg_get_device_memory_rsp);
RPC_MSG_TYPES(RPC_CMD_BUFFER_GET_BASE,   rpc_msg_buffer_get_base_req,   rpc_msg_buffer_get_base_rsp);
RPC_MSG_TYPES(RPC_CMD_FREE_BUFFER,       rpc_msg_free_buffer_req,       void);
RPC_MSG_TYPES(RPC_CMD_BUFFER_CLEAR,      rpc_msg_buffer_clear_req,      void);
RPC_MSG_TYPES(RPC_CMD_INIT_TENSOR,       rpc_msg_init_tensor_req,       void);
RPC_MSG_TYPES(RPC_CMD_MEMSET_TENSOR,     rpc_msg_memset_tensor_req,     void);
RPC_MSG_TYPES(RPC_CMD_SET_TENSOR_HASH,   rpc_msg_set_tensor_hash_req,   rpc_msg_set_tensor_hash_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_TENSOR,        rpc_msg_get_tensor_req,        std::vector<uint8_t>);
RPC_MSG_TYPES(RPC_CMD_GET_TENSOR_2D,     rpc_msg_tensor_2d_req,         std::vector<uint8_t>);
RPC_MSG_TYPES(RPC_CMD_COPY_TENSOR,       rpc_msg_copy_tensor_req,       rpc_msg_copy_tensor_rsp);
RPC_MSG_TYPES(RPC_CMD_GRAPH_RECOMPUTE,   rpc_msg_graph_recompute_req,   void);
RPC_MSG_TYPES(RPC_CMD_COMM_INIT,         rpc_msg_comm_init_req,         rpc_msg_comm_init_rsp);
RPC_MSG_TYPES(RPC_CMD_COMM_ALLREDUCE,    rpc_msg_comm_allreduce_req,    void);
RPC_MSG_TYPES(RPC_CMD_COMM_FREE,         rpc_msg_comm_free_req,         void);
RPC_MSG_TYPES(RPC_CMD_SUPPORTS_OP,       rpc_msg_supports_op_req,       rpc_msg_supports_op_rsp);

#undef RPC_MSG_TYPES

// RPC data structures

static ggml_guid_t ggml_backend_rpc_guid() {
    static ggml_guid guid = {0x99, 0x68, 0x5b, 0x6c, 0xd2, 0x83, 0x3d, 0x24, 0x25, 0x36, 0x72, 0xe1, 0x5b, 0x0e, 0x14, 0x03};
    return &guid;
}

struct ggml_backend_rpc_device_context {
    std::string                        endpoint;
    uint32_t                           device;
    std::string                        name;
    std::string                        description;
    std::mutex                         supports_op_mutex;
    std::unordered_map<uint64_t, bool> supports_op_cache;
};

struct ggml_backend_rpc_buffer_type_context {
    std::string                          endpoint;
    uint32_t                             device;
    std::string                          name;
    size_t                               alignment;
    size_t                               max_size;
    std::mutex                           alloc_size_mutex;
    std::unordered_map<uint64_t, size_t> alloc_size_cache;
};

class rpc_dispatcher;
struct ggml_backend_rpc_context {
    std::shared_ptr<rpc_dispatcher> dispatcher;
    std::string                     endpoint;
    uint32_t                        device;
    std::string                     name;
};

struct ggml_backend_rpc_buffer_context {
    std::shared_ptr<rpc_dispatcher>   dispatcher;
    void                            * base_ptr;
    uint64_t                          remote_ptr;
};

// RPC helper functions

// Computes FNV-1a hash of the data
static uint64_t fnv_hash(const uint8_t * data, size_t len, uint64_t hash = 0xcbf29ce484222325ULL) {
    const uint64_t fnv_prime = 0x100000001b3ULL;

    for (size_t i = 0; i < len; ++i) {
        hash ^= data[i];
        hash *= fnv_prime;
    }
    return hash;
}

// full layout of the op and its sources, without ids, addresses, names and buffers
// used as the cache key for both supports_op and get_alloc_size
static uint64_t op_layout_key(const ggml_tensor * op) {
    struct op_layout_key_tensor {
        uint32_t type;
        uint32_t op;
        int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
        int64_t  ne[GGML_MAX_DIMS];
        uint64_t nb[GGML_MAX_DIMS];
    };
    op_layout_key_tensor key[1 + GGML_MAX_SRC];
    memset(key, 0, sizeof(key));
    for (int i = 0; i < 1 + GGML_MAX_SRC; i++) {
        const ggml_tensor * t = i == 0 ? op : op->src[i - 1];
        if (t == nullptr) {
            key[i].type = UINT32_MAX;
            continue;
        }
        key[i].type = t->type;
        if (i == 0) {
            key[i].op = t->op;
            memcpy(key[i].op_params, t->op_params, sizeof(key[i].op_params));
        }
        for (int j = 0; j < GGML_MAX_DIMS; j++) {
            key[i].ne[j] = t->ne[j];
            key[i].nb[j] = t->nb[j];
        }
    }
    return fnv_hash((const uint8_t *)key, sizeof(key));
}

// builds a variable-size request; the buffer must not change once queued
struct rpc_writer {
    std::shared_ptr<std::vector<uint8_t>> buf = std::make_shared<std::vector<uint8_t>>();

    explicit rpc_writer(size_t capacity) { buf->reserve(capacity); }

    void write_bytes(const void * data, size_t size) {
        const uint8_t * p = (const uint8_t *) data;
        buf->insert(buf->end(), p, p + size);
    }

    template <typename T>
    void write(const T & value) {
        static_assert(std::is_trivially_copyable_v<T>);
        write_bytes(&value, sizeof(value));
    }

    std::shared_ptr<const void> data() const { return std::shared_ptr<const void>(buf, buf->data()); }
    size_t size() const { return buf->size(); }
};

// bounds-checked cursor over a received request
struct rpc_reader {
    const uint8_t * ptr;
    size_t          left;

    explicit rpc_reader(const std::vector<uint8_t> & input) : ptr(input.data()), left(input.size()) {}

    // n elements of elem_size bytes, returned in place: the pointer has no alignment guarantee
    bool read_bytes(const uint8_t *& out, size_t n, size_t elem_size = 1) {
        if (elem_size != 0 && n > left / elem_size) {
            return false;
        }
        out   = ptr;
        ptr  += n*elem_size;
        left -= n*elem_size;
        return true;
    }

    template <typename T>
    bool read(T & value) {
        static_assert(std::is_trivially_copyable_v<T>);
        const uint8_t * p;
        if (!read_bytes(p, sizeof(T))) {
            return false;
        }
        memcpy(&value, p, sizeof(T));
        return true;
    }

    bool empty() const { return left == 0; }
};

static bool send_msg(socket_ptr sock, const void * msg, size_t msg_size) {
    if (!sock->send_data(&msg_size, sizeof(msg_size))) {
        return false;
    }
    if (!sock->send_data(msg, msg_size)) {
        return false;
    }
    return sock->flush();
}

static bool recv_msg(socket_ptr sock, void * msg, size_t msg_size) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    if (size != msg_size) {
        return false;
    }
    return sock->recv_data(msg, msg_size);
}

// COMM_INIT comes in three sizes: with the hosts of a mesh, with the flags, or upstream's request without them
static bool recv_comm_init_req(socket_ptr sock, rpc_msg_comm_init_req & request) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    if (size != sizeof(request) && size != RPC_COMM_INIT_REQ_SIZE_PAIR && size != RPC_COMM_INIT_REQ_SIZE_NO_FLAGS) {
        return false;
    }
    request = {};
    return sock->recv_data(&request, size);
}

// COMM_ALLREDUCE comes in two sizes: with `zero`, or upstream's request without it (read as zero = 0)
static bool recv_comm_allreduce_req(socket_ptr sock, rpc_msg_comm_allreduce_req & request) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    if (size != sizeof(request) && size != RPC_COMM_ALLREDUCE_REQ_SIZE_NO_ZERO) {
        return false;
    }
    request = {};
    return sock->recv_data(&request, size);
}

static bool recv_msg(socket_ptr sock, std::vector<uint8_t> & input) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    try {
        input.resize(size);
    } catch (const std::length_error &) {
        LOG_ERROR("Failed to allocate input buffer of size %" PRIu64 "\n", size);
        return false;
    } catch (const std::bad_alloc &) {
        LOG_ERROR("Failed to allocate input buffer of size %" PRIu64 "\n", size);
        return false;
    }
    return sock->recv_data(input.data(), size);
}

static bool parse_endpoint(const std::string & endpoint, std::string & host, int & port) {
    size_t pos = endpoint.find(':');
    if (pos == std::string::npos) {
        return false;
    }
    host = endpoint.substr(0, pos);
    try {
        port = std::stoi(endpoint.substr(pos + 1));
    } catch (...) {
        return false;
    }
    return true;
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// request_data is input followed by an optional payload, so large data does not need to be copied into input
// No response
static bool send_rpc_cmd_payload(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size, const void * payload, size_t payload_size) {
    uint8_t cmd_byte = cmd;
    if (!sock->send_data(&cmd_byte, sizeof(cmd_byte))) {
        return false;
    }
    const size_t request_size = input_size + payload_size;
    if (!sock->send_data(&request_size, sizeof(request_size))) {
        return false;
    }
    if (!sock->send_data(input, input_size)) {
        return false;
    }
    if (payload_size > 0 && !sock->send_data(payload, payload_size)) {
        return false;
    }
    return sock->flush();
}

static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size) {
    return send_rpc_cmd_payload(sock, cmd, input, input_size, nullptr, 0);
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// RPC response: | response_size (8 bytes) | response_data (response_size bytes) |
static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size, void * output, size_t output_size) {
    if (!send_rpc_cmd(sock, cmd, input, input_size)) {
        return false;
    }
    uint64_t out_size;
    if (!sock->recv_data(&out_size, sizeof(out_size))) {
        return false;
    }
    if (out_size != output_size) {
        return false;
    }
    if (!sock->recv_data(output, output_size)) {
        return false;
    }
    return true;
}

// RPC client-side implementation

// with busy spinning on, the dispatcher still blocks on its queue after this long without commands
static constexpr auto RPC_BUSY_SPIN_IDLE_TIME = std::chrono::milliseconds(100);

static inline void rpc_cpu_relax() {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Performs HELLO handshake with transport auto-negotiation.
// Advertises local capabilities via conn_caps; if the server responds with
// matching capabilities, the socket is upgraded transparently.
static bool negotiate_hello(const std::shared_ptr<socket_t> & sock, rpc_dispatcher_flags & flags) {
    rpc_msg_hello_req request = {};
    rpc_msg_hello_rsp response = {};

    sock->get_caps(request.conn_caps);

    bool status = send_rpc_cmd(sock, RPC_CMD_HELLO, &request, sizeof(request), &response, sizeof(response));
    if (!status) {
        LOG_ERROR("RPC hello exchange with the server failed\n");
        return false;
    }

    if (response.major != RPC_PROTO_MAJOR_VERSION || response.minor > RPC_PROTO_MINOR_VERSION) {
        LOG_ERROR("RPC server version mismatch: %d.%d.%d\n",
                       response.major, response.minor, response.patch);
        return false;
    }

    sock->update_caps(response.conn_caps);
    flags = (rpc_dispatcher_flags) response.flags;
    LOG_DBG("[%s] handshake ok: server version %d.%d.%d, transport: %s\n",
            __func__, response.major, response.minor, response.patch, sock->transport_name());
    return true;
}

template <typename T>
class message_queue {
public:
    message_queue() {}

    bool push(const T &value) {
        std::unique_lock<std::mutex> lock(mutex);
        if (interrupted) {
            return false;
        }
        queue.push(value);
        cvar.notify_all();
        return true;
    }

    bool pop(T* out) {
        std::unique_lock<std::mutex> lock(mutex);
        cvar.wait(lock, [this] { return !queue.empty() || interrupted; });
        if (interrupted) {
            return false;
        }
        *out = queue.front();
        queue.pop();
        return true;
    }

    bool try_pop(T* out) {
        std::unique_lock<std::mutex> lock(mutex);
        if (interrupted || queue.empty()) {
            return false;
        }
        *out = queue.front();
        queue.pop();
        return true;
    }

    enum class pop_result { popped, empty, rejected };

    // pops the front without waiting, only when pred accepts it
    template <typename Pred>
    pop_result try_pop_if(T* out, Pred pred) {
        std::unique_lock<std::mutex> lock(mutex);
        if (interrupted || queue.empty()) {
            return pop_result::empty;
        }
        if (!pred(queue.front())) {
            return pop_result::rejected;
        }
        *out = queue.front();
        queue.pop();
        return pop_result::popped;
    }

    void interrupt() {
        std::unique_lock<std::mutex> lock(mutex);
        interrupted = true;
        lock.unlock();
        cvar.notify_all();
    }

private:
    bool interrupted = false;
    std::queue<T> queue;
    std::mutex mutex;
    std::condition_variable cvar;
};

class rpc_dispatcher {
public:
    rpc_dispatcher() {
    }

    void send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, const void * payload, size_t payload_size, void * output, size_t output_size);
    void send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output = nullptr, size_t output_size = 0);
    void send_async_unpacked(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size,
                             void * dst, size_t size, size_t n_copies, size_t stride_data);

    // sends the request of `cmd` and waits for the response, if the command has one
    template <rpc_cmd cmd>
    typename rpc_msg_types<cmd>::rsp call(const typename rpc_msg_types<cmd>::req & request) {
        using req_t = typename rpc_msg_types<cmd>::req;
        using rsp_t = typename rpc_msg_types<cmd>::rsp;
        auto input = std::make_shared<req_t>(request);
        if constexpr (std::is_void_v<rsp_t>) {
            send(cmd, input, sizeof(req_t), nullptr, 0, nullptr, 0);
        } else {
            static_assert(std::is_trivially_copyable_v<rsp_t>, "variable-size responses are read into caller memory with send()");
            rsp_t response = {};
            send(cmd, input, sizeof(req_t), nullptr, 0, &response, sizeof(response));
            return response;
        }
    }

    // queues the request of `cmd`; *response, if given, is written when the command completes
    template <rpc_cmd cmd>
    void call_async(const typename rpc_msg_types<cmd>::req & request, typename rpc_msg_types<cmd>::rsp * response = nullptr) {
        using req_t = typename rpc_msg_types<cmd>::req;
        using rsp_t = typename rpc_msg_types<cmd>::rsp;
        auto input = std::make_shared<req_t>(request);
        if constexpr (std::is_void_v<rsp_t>) {
            send_async(cmd, input, sizeof(req_t));
        } else {
            static_assert(std::is_trivially_copyable_v<rsp_t>, "variable-size responses are read into caller memory with send_async()");
            send_async(cmd, input, sizeof(req_t), response, sizeof(rsp_t));
        }
    }

    ggml_backend_event_t event_new(ggml_backend_dev_t dev);
    void event_free(ggml_backend_event_t event);
    void event_synchronize(ggml_backend_event_t event);
    void event_record(ggml_backend_event_t event);
    void synchronize();
    void busy_spin_acquire();
    void busy_spin_release();
    void graph_compute(uint32_t device, const ggml_cgraph * cgraph);
    void free_buffer(uint64_t remote_ptr);

    bool start(const std::string & endpoint);
    void work();

    bool get_send_tensor_hash() const { return flags & RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH; }
    // whether the connection to the server failed: every command since completed without reaching it
    bool failed() const { return has_failed.load(std::memory_order_acquire); }

    ~rpc_dispatcher();

private:
    struct rpc_msg {
        rpc_cmd                       cmd;
        std::shared_ptr<const void>   input;
        size_t                        input_size;
        void                        * output;
        size_t                        output_size;
        const void                  * payload      = nullptr;
        size_t                        payload_size = 0;
        std::promise<void>            completion;
        // a strided read: the response lands in packed, and the dispatcher copies it out to unpack_dst row by row
        // before completing the message
        std::shared_ptr<std::vector<uint8_t>> packed;
        void                        * unpack_dst    = nullptr;
        size_t                        unpack_size   = 0;
        size_t                        unpack_n      = 0;
        size_t                        unpack_stride = 0;
    };
    using rpc_msg_ptr   = std::shared_ptr<rpc_msg>;
    using rpc_msg_queue = message_queue<rpc_msg_ptr>;
    void send_set_tensor_batch(const rpc_msg_ptr & first);
    void fail();
    struct rpc_event {
        rpc_msg_ptr              msg;
        std::shared_future<void> sf;
    };

    std::mutex graph_mutex;
    std::unordered_map<uint32_t, std::unordered_set<uint64_t>> graph_uids;

    rpc_msg_queue queue;
    socket_ptr    sock;

    rpc_dispatcher_flags flags = {};

    std::atomic_uint busy_spin_users = 0;
    std::atomic_bool running;
    std::atomic_bool has_failed = false;
    std::string      endpoint;
    std::thread      thread;
};

static void rpc_dispatcher_trampoline(rpc_dispatcher * dispatcher)
{
    dispatcher->work();
}

void rpc_dispatcher::send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, const void * payload, size_t payload_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = std::move(input);
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    msg->payload = payload;
    msg->payload_size = payload_size;
    GGML_ASSERT(queue.push(msg));
    auto future = msg->completion.get_future();
    future.wait();
}

void rpc_dispatcher::send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = std::move(input);
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    GGML_ASSERT(queue.push(msg));
}

void rpc_dispatcher::send_async_unpacked(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size,
        void * dst, size_t size, size_t n_copies, size_t stride_data) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = input;
    msg->input_size = input_size;
    msg->packed = std::make_shared<std::vector<uint8_t>>(size*n_copies);
    msg->output = msg->packed->data();
    msg->output_size = size*n_copies;
    msg->unpack_dst = dst;
    msg->unpack_size = size;
    msg->unpack_n = n_copies;
    msg->unpack_stride = stride_data;
    GGML_ASSERT(queue.push(msg));
}

ggml_backend_event_t rpc_dispatcher::event_new(ggml_backend_dev_t dev) {
    rpc_event * ev = new rpc_event;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ ev,
    };
}

void rpc_dispatcher::event_free(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    delete ev;
}

void rpc_dispatcher::event_synchronize(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->sf.wait();
}

void rpc_dispatcher::event_record(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
}

void rpc_dispatcher::synchronize() {
    // to ensure all messages are processed, submit dummy message and wait for it to complete
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = RPC_CMD_NONE;
    GGML_ASSERT(queue.push(msg));
    msg->completion.get_future().wait();
}

void rpc_dispatcher::busy_spin_acquire() {
    busy_spin_users.fetch_add(1, std::memory_order_relaxed);
}

void rpc_dispatcher::busy_spin_release() {
    const unsigned previous = busy_spin_users.fetch_sub(1, std::memory_order_relaxed);
    GGML_ASSERT(previous > 0);
}

bool rpc_dispatcher::start(const std::string & endpoint) {
    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        LOG_ERROR("Failed to parse endpoint: %s\n", endpoint.c_str());
        return false;
    }
    if (!rpc_transport_init()) {
        LOG_ERROR("RPC transport initialization failed\n");
        return false;
    }

    sock = socket_t::connect(host.c_str(), port);
    if (sock == nullptr) {
        LOG_ERROR("Failed to connect to %s\n", endpoint.c_str());
        return false;
    }
    if (!negotiate_hello(sock, flags)) {
        LOG_ERROR("RPC handshake failed for %s\n", endpoint.c_str());
        return false;
    }
    LOG_DBG("[%s] connected to %s\n", __func__, endpoint.c_str());
    this->endpoint = endpoint;
    running = true;
    thread = std::thread(rpc_dispatcher_trampoline, this);
    return true;
}

// GGML_RPC_SET_BATCH=1 (or flag:<path>, re-checked at most every 100 ms): the writes queued behind a write go to the
// server with it as one RPC_CMD_SET_TENSOR_MULTI instead of one message each, so a graph's inputs cost one message. A
// server from a build without that command closes the connection on it: use the switch only with servers from this build.
static bool rpc_set_batch() {
    static const std::string mode = [] {
        const char * e = std::getenv("GGML_RPC_SET_BATCH");
        return std::string(e != nullptr ? e : "");
    }();
    if (mode.rfind("flag:", 0) == 0) {
        static std::atomic<int64_t> next_check_us{0};
        static std::atomic<bool>    on{false};
        const int64_t now = ggml_time_us();
        if (now >= next_check_us.load(std::memory_order_relaxed)) {
            on.store(fs::exists(mode.substr(5)), std::memory_order_relaxed);
            next_check_us.store(now + 100000, std::memory_order_relaxed);
        }
        return on.load(std::memory_order_relaxed);
    }
    return std::atoi(mode.c_str()) != 0;
}

// GGML_RPC_READ_PIPELINE=1 (or flag:<path>, re-checked at most every 100 ms): a command with a reply that has more such
// commands queued behind it goes to the server without waiting for its reply, and the replies are read in order once
// the run ends, so reads queued back to back (a graph's outputs) cost one round trip instead of one each. The server
// answers in the order it receives commands, and only commands with a reply produce one. Only a run of commands with
// replies is pipelined, up to RPC_READ_PIPELINE_MAX_BYTES of replies, so neither side waits on a full socket buffer.
static bool rpc_read_pipeline() {
    static const std::string mode = [] {
        const char * e = std::getenv("GGML_RPC_READ_PIPELINE");
        return std::string(e != nullptr ? e : "");
    }();
    if (mode.rfind("flag:", 0) == 0) {
        static std::atomic<int64_t> next_check_us{0};
        static std::atomic<bool>    on{false};
        const int64_t now = ggml_time_us();
        if (now >= next_check_us.load(std::memory_order_relaxed)) {
            on.store(fs::exists(mode.substr(5)), std::memory_order_relaxed);
            next_check_us.store(now + 100000, std::memory_order_relaxed);
        }
        return on.load(std::memory_order_relaxed);
    }
    return std::atoi(mode.c_str()) != 0;
}

static constexpr size_t RPC_READ_PIPELINE_MAX_BYTES = 1u << 20;
// replies in flight at once, below the 24 receives the RoCE transport keeps posted (RDMA_RX_DEPTH), so a run of small
// reads never waits on the receiver-not-ready retry
static constexpr size_t RPC_READ_PIPELINE_MAX_MSGS  = 16;

static constexpr size_t RPC_SET_BATCH_MAX_WRITES = 256;
static constexpr size_t RPC_SET_BATCH_MAX_BYTES  = 64u << 20;
// how long a batch waits for the next write while the queue is empty (GGML_RPC_SET_BATCH_LINGER_US, default 100): a
// graph's input writes come in a burst followed by the command that computes it, which ends the wait
static std::chrono::microseconds rpc_set_batch_linger() {
    static const std::chrono::microseconds v = [] {
        const char * e = std::getenv("GGML_RPC_SET_BATCH_LINGER_US");
        return std::chrono::microseconds(e != nullptr ? std::atoll(e) : 100);
    }();
    return v;
}

// sends first with the writes queued right behind it, and completes those; the caller completes first. A write's request
// is its input followed by its payload, which a synchronous write sends without copying it into the input
void rpc_dispatcher::send_set_tensor_batch(const rpc_msg_ptr & first) {
    std::vector<rpc_msg_ptr> batch = { first };
    size_t data_size = first->input_size + first->payload_size;
    rpc_msg_ptr next;
    const auto linger_end = std::chrono::steady_clock::now() + rpc_set_batch_linger();
    while (batch.size() < RPC_SET_BATCH_MAX_WRITES && data_size < RPC_SET_BATCH_MAX_BYTES) {
        const auto r = queue.try_pop_if(&next, [](const rpc_msg_ptr & m) { return m->cmd == RPC_CMD_SET_TENSOR && m->output == nullptr; });
        if (r == rpc_msg_queue::pop_result::popped) {
            data_size += next->input_size + next->payload_size;
            batch.push_back(next);
            continue;
        }
        if (r == rpc_msg_queue::pop_result::rejected || std::chrono::steady_clock::now() >= linger_end) {
            break;
        }
        rpc_cpu_relax();
    }
    bool status;
    if (batch.size() == 1) {
        status = send_rpc_cmd_payload(sock, RPC_CMD_SET_TENSOR, first->input.get(), first->input_size, first->payload,
                                      first->payload_size);
    } else {
        // | n_writes (4 bytes) | n_writes x (| size (8 bytes) | SET_TENSOR request (size bytes) |) |
        const uint32_t n_writes = (uint32_t) batch.size();
        std::vector<uint8_t> input(sizeof(n_writes) + batch.size() * sizeof(uint64_t) + data_size);
        uint8_t * p = input.data();
        memcpy(p, &n_writes, sizeof(n_writes));
        p += sizeof(n_writes);
        for (const rpc_msg_ptr & m : batch) {
            const uint64_t size = m->input_size + m->payload_size;
            memcpy(p, &size, sizeof(size));
            p += sizeof(size);
            memcpy(p, m->input.get(), m->input_size);
            p += m->input_size;
            if (m->payload_size > 0) {
                memcpy(p, m->payload, m->payload_size);
                p += m->payload_size;
            }
        }
        LOG_DBG2("[%s] %u writes, %s\n", __func__, n_writes, rpc_log_format_size(data_size).c_str());
        status = send_rpc_cmd(sock, RPC_CMD_SET_TENSOR_MULTI, input.data(), input.size());
    }
    if (!status) {
        fail();
    }
    for (size_t i = 1; i < batch.size(); i++) {
        batch[i]->completion.set_value();
    }
}

// A send or a receive to the server failed: it stopped, or the connection to it broke, or it answered with something
// other than the reply. The process goes on: every command queued since completes without reaching the server, its
// reply not written, and the backends of this connection report GGML_STATUS_FAILED, so what read those replies fails
// on the status rather than use them.
void rpc_dispatcher::fail() {
    if (!has_failed.exchange(true, std::memory_order_acq_rel)) {
        LOG_ERROR("RPC server %s stopped answering or returned a malformed response; every later command to it fails\n",
                  endpoint.c_str());
    }
}

void rpc_dispatcher::work() {
    auto last_cmd = std::chrono::steady_clock::now();
    // a strided read's reply lands packed (send_async_unpacked) and is copied out to its destination row by row before
    // the message completes, whether its reply is read right away or after a pipelined run
    auto unpack = [](const rpc_msg & m) {
        for (size_t i = 0; m.packed && i < m.unpack_n; i++) {
            memcpy((char *) m.unpack_dst + i*m.unpack_stride, m.packed->data() + i*m.unpack_size, m.unpack_size);
        }
    };
    // commands sent with GGML_RPC_READ_PIPELINE whose replies are not read yet, and the bytes those replies hold
    std::vector<rpc_msg_ptr> pending;
    size_t pending_bytes = 0;
    auto read_replies = [&]() {
        for (const rpc_msg_ptr & m : pending) {
            if (!failed()) {
                uint64_t out_size = 0;
                const bool status = sock->recv_data(&out_size, sizeof(out_size)) && out_size == m->output_size &&
                                    sock->recv_data(m->output, m->output_size);
                if (status) {
                    unpack(*m);
                } else {
                    fail();
                }
            }
            m->completion.set_value();
        }
        pending.clear();
        pending_bytes = 0;
    };
    while (running) {
        rpc_msg_ptr msg_ptr;
        // spin only while commands keep coming, so an idle dispatcher does not keep a core busy
        const bool spin = busy_spin_users.load(std::memory_order_relaxed) != 0 &&
                          std::chrono::steady_clock::now() - last_cmd < RPC_BUSY_SPIN_IDLE_TIME;
        if (!pending.empty()) {
            // the replies of a pipelined run are read as soon as nothing more is queued behind them
            if (!queue.try_pop(&msg_ptr)) {
                read_replies();
                continue;
            }
        } else if (spin) {
            if (!queue.try_pop(&msg_ptr)) {
                rpc_cpu_relax();
                continue;
            }
        } else if (!queue.pop(&msg_ptr)) {
            break;
        }
        if (failed()) {
            read_replies();
            msg_ptr->completion.set_value();
            continue;
        }
        const bool pipelined = msg_ptr->cmd != RPC_CMD_NONE && msg_ptr->output != nullptr && rpc_read_pipeline() &&
                               pending.size() < RPC_READ_PIPELINE_MAX_MSGS &&
                               pending_bytes + msg_ptr->output_size <= RPC_READ_PIPELINE_MAX_BYTES;
        if (!pipelined && !pending.empty()) {
            // anything else, a barrier included, goes after the replies of the run before it
            read_replies();
            if (failed()) {
                msg_ptr->completion.set_value();
                continue;
            }
        }
        if (pipelined) {
            LOG_DBG2("[%s] %s pipelined (in: %s, out: %s)\n", __func__, rpc_cmd_name(msg_ptr->cmd),
                     rpc_log_format_size(msg_ptr->input_size).c_str(), rpc_log_format_size(msg_ptr->output_size).c_str());
            const bool status = send_rpc_cmd_payload(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size,
                                                     msg_ptr->payload, msg_ptr->payload_size);
            if (!status) {
                fail();
                read_replies();
                msg_ptr->completion.set_value();
                continue;
            }
            pending.push_back(msg_ptr);
            pending_bytes += msg_ptr->output_size;
            last_cmd = std::chrono::steady_clock::now();
            continue;
        }
        if (msg_ptr->cmd != RPC_CMD_NONE) {
            LOG_DBG2("[%s] %s (in: %s, out: %s)\n", __func__, rpc_cmd_name(msg_ptr->cmd),
                     rpc_log_format_size(msg_ptr->input_size).c_str(), rpc_log_format_size(msg_ptr->output_size).c_str());
            const bool trace = rpc_log_debug_level() >= 3;
            const auto t0 = std::chrono::steady_clock::now();
            if (msg_ptr->output) {
                bool status = send_rpc_cmd(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->output, msg_ptr->output_size);
                if (status) {
                    unpack(*msg_ptr);
                } else {
                    fail();
                }
            } else if (msg_ptr->cmd == RPC_CMD_SET_TENSOR && rpc_set_batch()) {
                send_set_tensor_batch(msg_ptr);
            } else {
                bool status = send_rpc_cmd_payload(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->payload, msg_ptr->payload_size);
                if (!status) {
                    fail();
                }
            }
            if (trace) {
                const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - t0;
                LOG_DBG3("[%s] %s done in %.3f ms\n", __func__, rpc_cmd_name(msg_ptr->cmd), elapsed.count());
            }
        } else {
            LOG_DBG3("[%s] sync barrier\n", __func__);
        }
        msg_ptr->completion.set_value();
        last_cmd = std::chrono::steady_clock::now();
    }
}

rpc_dispatcher::~rpc_dispatcher() {
    running = false;
    queue.interrupt();
    sock = nullptr;
    if (thread.joinable()) {
        thread.join();
    }
}

// each endpoint's connection, which its backends and buffers share
struct rpc_dispatchers {
    std::mutex mutex;
    std::unordered_map<std::string, std::weak_ptr<rpc_dispatcher>> by_endpoint;
};

static rpc_dispatchers & get_dispatchers() {
    static rpc_dispatchers dispatchers;
    return dispatchers;
}

static std::shared_ptr<rpc_dispatcher> get_dispatcher(const std::string & endpoint) {
    rpc_dispatchers & dispatchers = get_dispatchers();
    std::lock_guard<std::mutex> lock(dispatchers.mutex);

    // a failed connection stays the endpoint's connection while anything holds it: the work of a model on it fails at
    // once, without a connect that can block for minutes on a lost host or a buffer on a new server that holds none of
    // the model's tensors; what loads once nothing holds it connects again
    auto it = dispatchers.by_endpoint.find(endpoint);
    if (it != dispatchers.by_endpoint.end()) {
        if (auto dispatcher = it->second.lock()) {
            return dispatcher;
        }
    }

    auto dispatcher = std::make_shared<rpc_dispatcher>();
    if (!dispatcher->start(endpoint)) {
        return nullptr;
    }
    dispatchers.by_endpoint[endpoint] = dispatcher;
    return dispatcher;
}

bool ggml_backend_rpc_connection_failed(const char * endpoint) {
    rpc_dispatchers & dispatchers = get_dispatchers();
    std::lock_guard<std::mutex> lock(dispatchers.mutex);
    auto it = dispatchers.by_endpoint.find(endpoint);
    if (it == dispatchers.by_endpoint.end()) {
        return false;
    }
    auto dispatcher = it->second.lock();
    return dispatcher && dispatcher->failed();
}

static void ggml_backend_rpc_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, ctx->remote_ptr);
    ctx->dispatcher->free_buffer(ctx->remote_ptr);
    delete ctx;
}

static void * ggml_backend_rpc_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (ctx->base_ptr != nullptr) {
        return ctx->base_ptr;
    }
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, ctx->remote_ptr);
    const auto response = ctx->dispatcher->call<RPC_CMD_BUFFER_GET_BASE>({ ctx->remote_ptr });
    ctx->base_ptr = reinterpret_cast<void *>(response.base_ptr);
    return ctx->base_ptr;
}

static bool ggml_backend_buffer_is_rpc(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_rpc_buffer_free_buffer;
}

static rpc_tensor serialize_tensor(const ggml_tensor * tensor, const rpc_dispatcher * dispatcher = nullptr) {
    rpc_tensor result;
    if (!tensor) {
        memset(&result, 0, sizeof(result));
        return result;
    }

    result.id = reinterpret_cast<uint64_t>(tensor);
    result.type = tensor->type;
    if (tensor->buffer && ggml_backend_buffer_is_rpc(tensor->buffer)) {
        ggml_backend_buffer_t buffer = tensor->buffer;
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        // ref: https://github.com/ggml-org/llama.cpp/pull/26500
        if (ctx != nullptr && (dispatcher == nullptr || ctx->dispatcher.get() == dispatcher)) {
            result.buffer = ctx->remote_ptr;
            result.data = reinterpret_cast<uint64_t>(tensor->data);
        } else {
            result.buffer = 0;
            result.data = 0;
        }
    } else {
        result.buffer = 0;
        result.data   = 0;
    }
    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result.ne[i] = tensor->ne[i];
        result.nb[i] = tensor->nb[i];
    }
    result.op = tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result.op_params[i] = tensor->op_params[i];
    }
    result.flags = tensor->flags;
    for (uint32_t i = 0; i < GGML_MAX_SRC; i++) {
        result.src[i] = reinterpret_cast<uint64_t>(tensor->src[i]);
    }
    result.view_src = reinterpret_cast<uint64_t>(tensor->view_src);
    result.view_offs = tensor->view_offs;

    // The name up to its terminator, then zeros: the bytes after a name's terminator can be left over from an older
    // name, and uninitialized data must not go over the wire. A bounded copy rather than snprintf, which is called for
    // every tensor of every graph serialized.
    const size_t name_len = strnlen(tensor->name, sizeof(result.name) - 1);
    memcpy(result.name, tensor->name, name_len);
    memset(result.name + name_len, 0, sizeof(result.name) - name_len);
    result.use_count = 0;
    return result;
}

// serializes the op and its direct srcs only; view_srcs, if given, receives the view_src of the op and of each src
static void serialize_op(const ggml_tensor * op, rpc_tensor & tensor, rpc_tensor (&srcs)[GGML_MAX_SRC],
                         rpc_tensor * view_srcs = nullptr, const rpc_dispatcher * dispatcher = nullptr) {
    tensor = serialize_tensor(op, dispatcher);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        srcs[i] = serialize_tensor(op->src[i], dispatcher);
    }
    if (view_srcs != nullptr) {
        view_srcs[0] = serialize_tensor(op->view_src, dispatcher);
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            view_srcs[1 + i] = serialize_tensor(op->src[i] ? op->src[i]->view_src : nullptr, dispatcher);
        }
    }
}

static enum ggml_status ggml_backend_rpc_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;

    // CUDA backend on the server pads everything to 512 due to CUDA limitations.
    // Due to bandwidth constraints, we only call the server init tensor functions if necessary.
    // In particular, only quantized tensors need padding
    if (ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr)) {
        LOG_DBG2("[%s] tensor: %s\n", __func__, rpc_log_format_tensor(tensor).c_str());
        ctx->dispatcher->call<RPC_CMD_INIT_TENSOR>({ serialize_tensor(tensor) });
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_rpc_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, value: %u\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str(), value);
    ctx->dispatcher->call<RPC_CMD_MEMSET_TENSOR>({ serialize_tensor(tensor), offset, size, value });
}

// the hash cache is meant for weights, so that a model reload can skip re-sending them.
// compute-buffer inputs (the activations ggml_backend_sched copies between backends) must not
// take this path, otherwise with `rpc-server -c` every ubatch above the threshold is written
// to the cache directory and later served from there.
// hashing is slow (~1 GB/s), so only do it when the server asks for tensor hashes.
static bool rpc_use_hash_cache(const rpc_dispatcher & dispatcher, const ggml_tensor * tensor, size_t size) {
    return dispatcher.get_send_tensor_hash() && size > HASH_THRESHOLD && tensor->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// GGML_RPC_SET_ASYNC=1: a buffer write returns once it is queued; the request owns a copy of the data and the
// server handles commands in order, so a later graph compute or read on that server sees it. A write into a weight
// buffer still waits: model loading writes the whole model that way, and nothing else would bound the queued copies
static bool rpc_set_async(ggml_backend_buffer_t buffer) {
    static const bool v = [] {
        const char * e = std::getenv("GGML_RPC_SET_ASYNC");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// true if the server loaded the data from its cache; on a miss, cache_flag asks it to cache the data sent next
static bool rpc_set_tensor_from_cache(rpc_dispatcher & dispatcher, const ggml_tensor * tensor, const rpc_tensor & wire,
                                      const void * data, size_t offset, size_t size, uint8_t & cache_flag) {
    cache_flag = 0;
    if (!rpc_use_hash_cache(dispatcher, tensor, size)) {
        return false;
    }
    // TODO: make this async
    const rpc_msg_set_tensor_hash_req request = { wire, offset, fnv_hash((const uint8_t *) data, size) };
    const auto response = dispatcher.call<RPC_CMD_SET_TENSOR_HASH>(request);
    LOG_DBG2("[%s] tensor: %s, hash: 0x%" PRIx64 ", cache: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
             request.hash, response.result ? "hit" : "miss");
    cache_flag = response.result ? 0 : 1;
    return response.result != 0;
}

static void ggml_backend_rpc_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    const rpc_tensor wire = serialize_tensor(tensor);
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    uint8_t cache_flag;
    if (rpc_set_tensor_from_cache(*ctx->dispatcher, tensor, wire, data, offset, size, cache_flag)) {
        return;
    }
    if (rpc_set_async(buffer)) {
        // the message outlives this call, so it carries its own copy of the data: | rpc_msg_set_tensor_req | data (size bytes) |
        rpc_writer writer(sizeof(rpc_msg_set_tensor_req) + size);
        writer.write(rpc_msg_set_tensor_req{ wire, cache_flag, offset });
        writer.write_bytes(data, size);
        ctx->dispatcher->send_async(RPC_CMD_SET_TENSOR, writer.data(), writer.size());
    } else {
        // | rpc_msg_set_tensor_req | data (size bytes) |
        auto request = std::make_shared<rpc_msg_set_tensor_req>(rpc_msg_set_tensor_req{ wire, cache_flag, offset });
        ctx->dispatcher->send(RPC_CMD_SET_TENSOR, request, sizeof(*request), data, size, nullptr, 0);
    }
}

static void ggml_backend_rpc_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, n_copies: %zu, stride: %zu\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), offset, rpc_log_format_size(size).c_str(), n_copies, stride_tensor);
    // | rpc_msg_tensor_2d_req | data (size * n_copies bytes) |
    rpc_writer writer(sizeof(rpc_msg_tensor_2d_req) + size*n_copies);
    writer.write(rpc_msg_tensor_2d_req{ serialize_tensor(tensor), offset, size, n_copies, stride_tensor });
    for (size_t i = 0; i < n_copies; i++) {
        writer.write_bytes((const char *) data + i*stride_data, size);
    }
    if (rpc_set_async(buffer)) {
        ctx->dispatcher->send_async(RPC_CMD_SET_TENSOR_2D, writer.data(), writer.size());
    } else {
        ctx->dispatcher->send(RPC_CMD_SET_TENSOR_2D, writer.data(), writer.size(), nullptr, 0, nullptr, 0);
    }
}

static void ggml_backend_rpc_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, n_copies: %zu, stride: %zu\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), offset, rpc_log_format_size(size).c_str(), n_copies, stride_tensor);
    auto request = std::make_shared<rpc_msg_tensor_2d_req>();
    request->tensor   = serialize_tensor(tensor);
    request->offset   = offset;
    request->size     = size;
    request->n_copies = n_copies;
    request->stride   = stride_tensor;
    if (stride_data == size) {
        ctx->dispatcher->send(RPC_CMD_GET_TENSOR_2D, request, sizeof(*request), nullptr, 0, data, size*n_copies);
    } else {
        std::vector<uint8_t> packed(size*n_copies);
        ctx->dispatcher->send(RPC_CMD_GET_TENSOR_2D, request, sizeof(*request), nullptr, 0, packed.data(), packed.size());
        for (size_t i = 0; i < n_copies; i++) {
            memcpy((char *)data + i*stride_data, packed.data() + i*size, size);
        }
    }
}

static void ggml_backend_rpc_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send(RPC_CMD_GET_TENSOR, request, sizeof(*request), nullptr, 0, data, size);
}

static bool ggml_backend_rpc_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_rpc(src->buffer)) {
        // check if src and dst are on the same server
        ggml_backend_buffer_t src_buffer = src->buffer;
        ggml_backend_rpc_buffer_context * src_ctx = (ggml_backend_rpc_buffer_context *)src_buffer->context;
        ggml_backend_buffer_t dst_buffer = dst->buffer;
        ggml_backend_rpc_buffer_context * dst_ctx = (ggml_backend_rpc_buffer_context *)dst_buffer->context;
        if (src_ctx->dispatcher != dst_ctx->dispatcher) {
            LOG_DBG2("[%s] src and dst are on different servers, falling back to a host copy\n", __func__);
            return false;
        }
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        LOG_DBG2("[%s] src: %s -> dst: %s\n", __func__, rpc_log_format_tensor(src).c_str(), rpc_log_format_tensor(dst).c_str());
        return ctx->dispatcher->call<RPC_CMD_COPY_TENSOR>({ serialize_tensor(src), serialize_tensor(dst) }).result;
    }
    return false;
}

static void ggml_backend_rpc_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 ", value: %u\n", __func__, ctx->remote_ptr, value);
    ctx->dispatcher->call<RPC_CMD_BUFFER_CLEAR>({ ctx->remote_ptr, value });
}

static ggml_backend_buffer_i ggml_backend_rpc_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_rpc_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_rpc_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_rpc_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_rpc_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_rpc_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_rpc_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_rpc_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_rpc_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_rpc_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_rpc_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const char * ggml_backend_rpc_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_rpc_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    auto dispatcher = get_dispatcher(buft_ctx->endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    const auto response = dispatcher->call<RPC_CMD_ALLOC_BUFFER>({ buft_ctx->device, size });
    if (response.remote_ptr != 0) {
        LOG_DBG("[%s] endpoint: %s, device: %u, size: %s -> remote_ptr: 0x%" PRIx64 ", remote_size: %s\n",
                __func__, buft_ctx->endpoint.c_str(), buft_ctx->device, rpc_log_format_size(size).c_str(),
                response.remote_ptr, rpc_log_format_size(response.remote_size).c_str());
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft,
            ggml_backend_rpc_buffer_interface,
            new ggml_backend_rpc_buffer_context{dispatcher, nullptr, response.remote_ptr},
            response.remote_size);
        return buffer;
    } else {
        LOG_WARN("[%s] endpoint: %s, device: %u, size: %s -> failed\n",
                __func__, buft_ctx->endpoint.c_str(), buft_ctx->device, rpc_log_format_size(size).c_str());
        return nullptr;
    }
}

static size_t get_alignment(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    const auto response = dispatcher->call<RPC_CMD_GET_ALIGNMENT>({ device });
    LOG_DBG2("[%s] device: %u, alignment: %s\n", __func__, device, rpc_log_format_size(response.alignment).c_str());
    return response.alignment;
}

static size_t ggml_backend_rpc_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->alignment;
}

static size_t get_max_size(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    const auto response = dispatcher->call<RPC_CMD_GET_MAX_SIZE>({ device });
    LOG_DBG2("[%s] device: %u, max_size: %s\n", __func__, device, rpc_log_format_size(response.max_size).c_str());
    return response.max_size;
}

static size_t ggml_backend_rpc_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->max_size;
}

static size_t ggml_backend_rpc_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // should we query the remote server for the actual size
    bool rpc_get = false;

    // See comments in init_tensor.
    rpc_get |= ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr);

    // [TAG_ALLOC_SIZE_EXPAND]
    // ops that may require additional memory for fleeting data on certain backends
    // ref: https://github.com/ggml-org/llama.cpp/pull/15966
    rpc_get |= ggml_op_alloc_size_may_expand(tensor->op);

    if (rpc_get) {
        ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;

        // the reported size must never be below ggml_nbytes: rpc_tensor stores nb[] as uint32_t,
        // so a stride over 4 GiB is truncated on the wire and the remote size comes back too small
        // TODO: change rpc_tensor nb to 64-bit int
        const size_t min_size = ggml_nbytes(tensor);

        // alloc sizes are immutable for a given layout of the tensor and its srcs
        // the srcs must be part of the key: some backends reserve extra memory that scales with a src,
        // e.g. FLASH_ATTN_EXT with the KV length or TOP_K with nelements(src0)
        // ref: https://github.com/ggml-org/llama.cpp/issues/30794
        const uint64_t key = op_layout_key(tensor);
        {
            std::lock_guard<std::mutex> lock(buft_ctx->alloc_size_mutex);
            auto it = buft_ctx->alloc_size_cache.find(key);
            if (it != buft_ctx->alloc_size_cache.end()) {
                LOG_DBG3("[%s] cache hit: %s -> %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
                         rpc_log_format_size(it->second).c_str());
                return std::max<size_t>(it->second, min_size);
            }
        }

        rpc_msg_get_alloc_size_req request = {};
        request.device = buft_ctx->device;
        serialize_op(tensor, request.tensor, request.srcs);

        LOG_DBG2("[%s] cache miss: %s, querying server\n", __func__, rpc_log_format_tensor(tensor).c_str());
        auto dispatcher = get_dispatcher(buft_ctx->endpoint);
        if (dispatcher == nullptr) {
            return min_size;
        }
        const auto response = dispatcher->call<RPC_CMD_GET_ALLOC_SIZE>(request);
        if (dispatcher->failed()) {
            return min_size;
        }

        {
            std::lock_guard<std::mutex> lock(buft_ctx->alloc_size_mutex);
            buft_ctx->alloc_size_cache[key] = response.alloc_size;
        }

        LOG_DBG2("[%s] %s -> alloc_size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
                 rpc_log_format_size(response.alloc_size).c_str());

        return std::max<size_t>(response.alloc_size, min_size);
    }

    return ggml_nbytes(tensor);
}

static ggml_backend_buffer_type_i ggml_backend_rpc_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_rpc_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_rpc_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_rpc_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_rpc_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_rpc_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

static const char * ggml_backend_rpc_name(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;

    return rpc_ctx->name.c_str();
}

static void ggml_backend_rpc_free(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    delete rpc_ctx;
    delete backend;
}

static void ggml_backend_rpc_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    const rpc_tensor wire = serialize_tensor(tensor);
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    uint8_t cache_flag;
    if (rpc_set_tensor_from_cache(*ctx->dispatcher, tensor, wire, data, offset, size, cache_flag)) {
        return;
    }
    // the caller may reuse data once this returns, so it is copied into the request
    rpc_writer writer(sizeof(rpc_msg_set_tensor_req) + size);
    writer.write(rpc_msg_set_tensor_req{ wire, cache_flag, offset });
    writer.write_bytes(data, size);
    ctx->dispatcher->send_async(RPC_CMD_SET_TENSOR, writer.data(), writer.size());
}

static void ggml_backend_rpc_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send_async(RPC_CMD_GET_TENSOR, request, sizeof(*request), data, size);
}

static void ggml_backend_rpc_synchronize(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->synchronize();
}

// The tensors serialize_graph has added, an open-addressing set reused for every graph serialized on a thread:
// std::unordered_set allocates a node per insert, and building one per graph was a large part of serializing a graph
// the server has not stored yet.
class rpc_visited_set {
public:
    // Empties the set, with room for `expected` tensors before it grows.
    void clear(size_t expected) {
        size_t capacity = 64;
        while (capacity < 2 * expected) {
            capacity *= 2;
        }
        if (slots.size() < capacity) {
            slots.assign(capacity, nullptr);
        } else {
            std::fill(slots.begin(), slots.end(), nullptr);
        }
        count = 0;
    }

    // Adds `tensor`; false when it is already in the set.
    bool insert(const ggml_tensor * tensor) {
        if (2 * (count + 1) > slots.size()) {
            grow();
        }
        if (!place(tensor)) {
            return false;
        }
        count++;
        return true;
    }

private:
    // a power of two in size, at most half full, so a probe always reaches an empty slot
    std::vector<const ggml_tensor *> slots;
    size_t count = 0;

    bool place(const ggml_tensor * tensor) {
        const size_t mask = slots.size() - 1;
        // Fibonacci hashing of the address
        for (size_t i = (size_t) (((uint64_t) (uintptr_t) tensor * 0x9E3779B97F4A7C15ull) >> 32) & mask;; i = (i + 1) & mask) {
            if (slots[i] == tensor) {
                return false;
            }
            if (slots[i] == nullptr) {
                slots[i] = tensor;
                return true;
            }
        }
    }

    void grow() {
        std::vector<const ggml_tensor *> old = std::move(slots);
        slots.assign(std::max<size_t>(64, 2 * old.size()), nullptr);
        for (const ggml_tensor * tensor : old) {
            if (tensor != nullptr) {
                place(tensor);
            }
        }
    }
};

// adds the tensor after its sources and view_src, so that the server can build the graph in one pass
static void add_tensor(ggml_tensor * tensor, const ggml_cgraph * cgraph, const rpc_dispatcher * dispatcher, std::vector<rpc_tensor> & tensors, rpc_visited_set & visited) {
    if (tensor == nullptr) {
        return;
    }
    if (!visited.insert(tensor)) {
        return;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        add_tensor(tensor->src[i], cgraph, dispatcher, tensors, visited);
    }
    add_tensor(tensor->view_src, cgraph, dispatcher, tensors, visited);
    rpc_tensor result = serialize_tensor(tensor, dispatcher);
    const size_t hash_pos = ggml_hash_find(&cgraph->visited_hash_set, tensor);
    if (hash_pos != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, hash_pos)) {
        result.use_count = cgraph->use_counts[hash_pos];
    }
    tensors.push_back(result);
}

// | rpc_msg_graph_compute_req | nodes (n_nodes * uint64_t) | n_tensors (uint32_t) | tensors (n_tensors * rpc_tensor) |
static rpc_writer serialize_graph(uint32_t device, const ggml_cgraph * cgraph, const rpc_dispatcher * dispatcher) {
    const uint32_t n_nodes = cgraph->n_nodes;
    // kept across graphs on this thread, so serializing one allocates only its output
    static thread_local std::vector<rpc_tensor> tensors;
    static thread_local rpc_visited_set visited;
    tensors.clear();
    visited.clear(4 * (size_t) n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        add_tensor(cgraph->nodes[i], cgraph, dispatcher, tensors, visited);
    }
    const uint32_t n_tensors = tensors.size();
    rpc_writer writer(sizeof(rpc_msg_graph_compute_req) + n_nodes*sizeof(uint64_t) + sizeof(n_tensors) + n_tensors*sizeof(rpc_tensor));
    writer.write(rpc_msg_graph_compute_req{ device, cgraph->uid, n_nodes });
    for (uint32_t i = 0; i < n_nodes; i++) {
        writer.write(reinterpret_cast<uint64_t>(cgraph->nodes[i]));
    }
    writer.write(n_tensors);
    writer.write_bytes(tensors.data(), n_tensors*sizeof(rpc_tensor));
    return writer;
}

void rpc_dispatcher::graph_compute(uint32_t device, const ggml_cgraph * cgraph) {
    std::lock_guard<std::mutex> lock(graph_mutex);
    GGML_ASSERT(cgraph->n_nodes > 0);
    auto & device_graph_uids = graph_uids[device];
    bool reuse = cgraph->uid != 0 && device_graph_uids.count(cgraph->uid) > 0;
    LOG_DBG("[%s] device: %u, uid: %" PRIu64 ", n_nodes: %u, reuse: %s\n", __func__, device, cgraph->uid, cgraph->n_nodes, reuse ? "yes" : "no");
    if (reuse) {
        call_async<RPC_CMD_GRAPH_RECOMPUTE>({ device, cgraph->uid });
    } else {
        if (cgraph->uid != 0) {
            if (device_graph_uids.size() >= GRAPH_CACHE_MAX) {
                LOG_DBG("[%s] clearing graph cache for device %u (%zu entries)\n",
                        __func__, device, device_graph_uids.size());
                device_graph_uids.clear();
            }
            device_graph_uids.insert(cgraph->uid);
        }
        rpc_writer writer = serialize_graph(device, cgraph, this);
        LOG_DBG2("[%s] serialized graph: %s\n", __func__, rpc_log_format_size(writer.size()).c_str());
        send_async(RPC_CMD_GRAPH_COMPUTE, writer.data(), writer.size());
    }
}

void rpc_dispatcher::free_buffer(uint64_t remote_ptr) {
    // the server discards all of its cached graphs when a buffer is freed, forget them here too
    std::lock_guard<std::mutex> lock(graph_mutex);
    graph_uids.clear();
    call<RPC_CMD_FREE_BUFFER>({ remote_ptr });
}

static enum ggml_status ggml_backend_rpc_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    if (rpc_ctx->dispatcher->failed()) {
        return GGML_STATUS_FAILED;
    }
    rpc_ctx->dispatcher->graph_compute(rpc_ctx->device, cgraph);
    return GGML_STATUS_SUCCESS;
}

// a graph queued before the connection failed was not computed, or its results did not come back
static enum ggml_status ggml_backend_rpc_get_status(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    return rpc_ctx->dispatcher->failed() ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS;
}

static void ggml_backend_rpc_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->event_record(event);
}

static void ggml_backend_rpc_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    // this is noop for RPC as we have a single stream
    GGML_UNUSED(backend);
    GGML_UNUSED(event);
}

static void ggml_backend_rpc_set_tensor_2d_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_tensor_set_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
    GGML_UNUSED(backend);
}

// GGML_RPC_GET_ASYNC=1 (or flag:<path>, re-checked at most every 100 ms): a 2D read on a backend's queue is queued like
// a 1D one and completes by the backend's synchronize, instead of a round trip of its own. A tensor split across
// ranks is read with one 2D read per rank, so the ranks' reads overlap instead of following one another.
static bool rpc_get_async() {
    static const std::string mode = [] {
        const char * e = std::getenv("GGML_RPC_GET_ASYNC");
        return std::string(e != nullptr ? e : "");
    }();
    if (mode.rfind("flag:", 0) == 0) {
        static std::atomic<int64_t> next_check_us{0};
        static std::atomic<bool>    on{false};
        const int64_t now = ggml_time_us();
        if (now >= next_check_us.load(std::memory_order_relaxed)) {
            on.store(fs::exists(mode.substr(5)), std::memory_order_relaxed);
            next_check_us.store(now + 100000, std::memory_order_relaxed);
        }
        return on.load(std::memory_order_relaxed);
    }
    return mode == "1";
}

static void ggml_backend_rpc_get_tensor_2d_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    if (!rpc_get_async()) {
        ggml_backend_tensor_get_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, n_copies: %zu, stride: %zu\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), offset, rpc_log_format_size(size).c_str(), n_copies, stride_tensor);
    auto request = std::make_shared<rpc_msg_tensor_2d_req>();
    request->tensor   = serialize_tensor(tensor);
    request->offset   = offset;
    request->size     = size;
    request->n_copies = n_copies;
    request->stride   = stride_tensor;
    if (stride_data == size || n_copies == 1) {
        ctx->dispatcher->send_async(RPC_CMD_GET_TENSOR_2D, request, sizeof(*request), data, size*n_copies);
    } else {
        ctx->dispatcher->send_async_unpacked(RPC_CMD_GET_TENSOR_2D, request, sizeof(*request), data, size, n_copies, stride_data);
    }
}

static ggml_backend_i ggml_backend_rpc_interface = {
    /* .get_name                = */ ggml_backend_rpc_name,
    /* .free                    = */ ggml_backend_rpc_free,
    /* .set_tensor_async        = */ ggml_backend_rpc_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_rpc_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_rpc_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_rpc_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_rpc_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_rpc_graph_compute,
    /* .event_record            = */ ggml_backend_rpc_event_record,
    /* .event_wait              = */ ggml_backend_rpc_event_wait,
    /* .graph_optimize          = */ NULL,
    /* .get_status              = */ ggml_backend_rpc_get_status,
};

static ggml_backend_dev_t rpc_get_device(const char * endpoint, uint32_t device) {
    ggml_backend_reg_t reg = ggml_backend_rpc_add_server(endpoint);
    if (reg == nullptr || device >= ggml_backend_reg_dev_count(reg)) {
        return nullptr;
    }
    return ggml_backend_reg_dev_get(reg, device);
}

ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::string buft_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    // NOTE: buffer types are allocated and never freed; this is by design
    static std::unordered_map<std::string, ggml_backend_buffer_type_t> buft_map;
    auto it = buft_map.find(buft_name);
    if (it != buft_map.end()) {
        return it->second;
    }
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = rpc_get_device(endpoint, device);
    if (dev == nullptr) {
        return nullptr;
    }
    size_t alignment = get_alignment(dispatcher, device);
    size_t max_size = get_max_size(dispatcher, device);
    if (dispatcher->failed()) {
        return nullptr;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = new ggml_backend_rpc_buffer_type_context {
        /* .endpoint         = */ endpoint,
        /* .device           = */ device,
        /* .name             = */ buft_name,
        /* .alignment        = */ alignment,
        /* .max_size         = */ max_size,
        /* .alloc_size_mutex = */ {},
        /* .alloc_size_cache = */ {},
    };
    ggml_backend_buffer_type_t buft = new ggml_backend_buffer_type {
        /* .iface   = */ ggml_backend_rpc_buffer_type_interface,
        /* .device  = */ dev,
        /* .context = */ buft_ctx
    };
    buft_map[buft_name] = buft;
    LOG_DBG("[%s] created %s (alignment: %s, max_size: %s)\n", __func__, buft_name.c_str(),
            rpc_log_format_size(alignment).c_str(), rpc_log_format_size(max_size).c_str());
    return buft;
}

ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device) {
    std::string dev_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = rpc_get_device(endpoint, device);
    if (dev == nullptr) {
        return nullptr;
    }
    ggml_backend_rpc_context * ctx = new ggml_backend_rpc_context {
        /* .dispatcher = */ dispatcher,
        /* .endpoint   = */ endpoint,
        /* .device     = */ device,
        /* .name       = */ dev_name,
    };
    LOG_DBG("[%s] %s\n", __func__, dev_name.c_str());
    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_rpc_guid(),
        /* .iface   = */ ggml_backend_rpc_interface,
        /* .device  = */ dev,
        /* .context = */ ctx
    };
    return backend;
}

bool ggml_backend_is_rpc(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_rpc_guid());
}

void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total) {
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        *free  = 0;
        *total = 0;
        return;
    }
    const auto response = dispatcher->call<RPC_CMD_GET_DEVICE_MEMORY>({ device });
    LOG_DBG2("[%s] device: %u, free: %s, total: %s\n", __func__, device,
             rpc_log_format_size(response.free_mem).c_str(), rpc_log_format_size(response.total_mem).c_str());
    *free = response.free_mem;
    *total = response.total_mem;
}

// RPC server-side implementation

struct rpc_comm_async;
static bool rpc_comm_async_broken(const rpc_comm_async & async);
struct rpc_comm_async_deleter {
    void operator()(rpc_comm_async * async) const;
};

// The tensors of a graph being deserialized: an open-addressing index from a tensor's id to its position in the
// request, and the tensor made for each position so far. Kept by the server across graphs, so deserializing one
// allocates nothing here: std::unordered_map allocates a node per insert, and graph_compute filled two per graph, one
// entry per tensor, for every graph the server had not stored.
class rpc_graph_tensors {
public:
    // Indexes `n` tensors; false if one has a zero id or the id of another.
    bool reset(const rpc_tensor * tensors, uint32_t n) {
        size_t capacity = 64;
        while (capacity < 2 * (size_t) n) {
            capacity *= 2;
        }
        if (ids.size() < capacity) {
            ids.resize(capacity);
        }
        slots.assign(capacity, 0);
        made.assign(n, nullptr);
        this->tensors = tensors;
        for (uint32_t i = 0; i < n; i++) {
            const uint64_t id = tensors[i].id;
            if (id == 0) {
                return false;
            }
            size_t k = probe_start(id);
            while (slots[k] != 0 && ids[k] != id) {
                k = (k + 1) & (slots.size() - 1);
            }
            if (slots[k] != 0) {
                return false;
            }
            ids[k]   = id;
            slots[k] = i + 1;
        }
        return true;
    }

    // The position of the tensor with `id`, or -1 when the request has none.
    int64_t find(uint64_t id) const {
        for (size_t k = probe_start(id);; k = (k + 1) & (slots.size() - 1)) {
            if (slots[k] == 0) {
                return -1;
            }
            if (ids[k] == id) {
                return (int64_t) slots[k] - 1;
            }
        }
    }

    const rpc_tensor * tensors = nullptr;
    // the tensor made for each position, nullptr until it is made
    std::vector<ggml_tensor *> made;

private:
    // a power of two in size, at most half full, so a probe always reaches an empty slot
    std::vector<uint64_t> ids;
    // a slot's position + 1, 0 for an empty slot
    std::vector<uint32_t> slots;

    size_t probe_start(uint64_t id) const {
        // Fibonacci hashing of the id (the client's address of the tensor)
        return (size_t) ((id * 0x9E3779B97F4A7C15ull) >> 32) & (slots.size() - 1);
    }
};

// ggml_nbytes on the wire values, false if it overflows
static bool rpc_tensor_nbytes(const rpc_tensor & tensor, uint64_t & nbytes) {
    nbytes = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (tensor.ne[i] == 0) {
            return true;
        }
    }
    // ne and nb are 32-bit on the wire, so every product fits in 64 bits and only the sums can overflow
    const ggml_type type      = (ggml_type) tensor.type;
    const uint64_t  blck_size = ggml_blck_size(type);
    uint64_t n = blck_size == 1 ? ggml_type_size(type) + (uint64_t) (tensor.ne[0] - 1)*tensor.nb[0]
                                : (uint64_t) tensor.ne[0]*tensor.nb[0]/blck_size;
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        const uint64_t term = (uint64_t) (tensor.ne[i] - 1)*tensor.nb[i];
        if (term > UINT64_MAX - n) {
            return false;
        }
        n += term;
    }
    if (n != (size_t) n) {
        return false;
    }
    nbytes = n;
    return true;
}

static bool rpc_in_buffer(ggml_backend_buffer_t buffer, uint64_t addr, uint64_t size) {
    const uint64_t base     = (uint64_t) ggml_backend_buffer_get_base(buffer);
    const uint64_t buf_size = (uint64_t) ggml_backend_buffer_get_size(buffer);
    return addr >= base && addr - base <= buf_size && size <= buf_size - (addr - base);
}

// checks [offset, offset + (n_copies - 1)*stride + size) against the tensor size, which ggml_backend_tensor_set/get assert on
static bool rpc_check_region(const char * func, const ggml_tensor * tensor, uint64_t offset, uint64_t size,
                             uint64_t n_copies = 1, uint64_t stride = 0) {
    if (tensor == nullptr || tensor->buffer == nullptr || tensor->data == nullptr) {
        LOG_ERROR("[%s] invalid or unallocated tensor\n", func);
        return false;
    }
    // rows must not overlap, so size * n_copies <= span
    if (n_copies == 0 || (n_copies > 1 && stride < size) ||
        (n_copies > 1 && stride != 0 && n_copies - 1 > (UINT64_MAX - size) / stride)) {
        LOG_ERROR("[%s] invalid region: size=%" PRIu64 ", n_copies=%" PRIu64 ", stride=%" PRIu64 "\n", func, size, n_copies, stride);
        return false;
    }
    const uint64_t span   = (n_copies - 1)*stride + size;
    const uint64_t nbytes = ggml_nbytes(tensor);
    if (offset > nbytes || span > nbytes - offset) {
        LOG_ERROR("[%s] region (offset=%" PRIu64 ", span=%" PRIu64 ") out of tensor '%s' bounds (%" PRIu64 ")\n",
                  func, offset, span, tensor->name, nbytes);
        return false;
    }
    return true;
}

// some backends address a view through view_src->data + view_offs, so that range must lie inside view_src's buffer
static bool rpc_check_view(const ggml_tensor * tensor) {
    const ggml_tensor * view_src = tensor->view_src;
    if (view_src == nullptr || tensor->buffer == nullptr || ggml_nbytes(tensor) == 0) {
        return true;
    }
    if (view_src->buffer == nullptr) {
        return false;
    }
    const uint64_t addr = (uint64_t) view_src->data;
    return tensor->view_offs <= UINT64_MAX - addr && rpc_in_buffer(view_src->buffer, addr + tensor->view_offs, ggml_nbytes(tensor));
}

// a computed node and its sources must be allocated on this server
// the op params of these ops are client pointers: a function and its userdata, or the id string of an internal op
static bool rpc_op_has_client_pointers(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_MAP_CUSTOM1:
        case GGML_OP_MAP_CUSTOM2:
        case GGML_OP_MAP_CUSTOM3:
        case GGML_OP_CUSTOM:
            return true;
        default:
            return false;
    }
}

static bool rpc_check_node(const ggml_tensor * node) {
    if (rpc_op_has_client_pointers(node)) {
        return false;
    }
    if (ggml_op_is_empty(node->op)) {
        return true;
    }
    if (ggml_nelements(node) > 0 && node->buffer == nullptr) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = node->src[i];
        if (src != nullptr && ggml_nelements(src) > 0 && src->buffer == nullptr) {
            return false;
        }
    }
    return true;
}

class rpc_server {
public:
    rpc_server(std::vector<ggml_backend_t> all_backends, const char * cache_dir)
        : backends(std::move(all_backends)), cache_dir(cache_dir) {
        stored_graphs.resize(backends.size());
        comm_states.resize(backends.size());
        ggml_init_params params {
            /*.mem_size   =*/ ggml_tensor_overhead()*2*(1 + GGML_MAX_SRC),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        req_ctx.reset(ggml_init(params));
        GGML_ASSERT(req_ctx != nullptr);
    }
    ~rpc_server();

    void hello(rpc_msg_hello_rsp & response);
    bool alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response);
    bool get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response);
    bool get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response);
    bool buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response);
    bool free_buffer(const rpc_msg_free_buffer_req & request);
    bool buffer_clear(const rpc_msg_buffer_clear_req & request);
    bool memset_tensor(const rpc_msg_memset_tensor_req & request);
    bool set_tensor(socket_ptr sock, uint64_t input_size);
    bool set_tensor_multi(const std::vector<uint8_t> & input);
    bool set_tensor_2d(const std::vector<uint8_t> & input);
    bool set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response);
    bool get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response);
    bool get_tensor_2d(const rpc_msg_tensor_2d_req & request, std::vector<uint8_t> & response);
    bool copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response);
    bool graph_compute(const std::vector<uint8_t> & input);
    bool graph_recompute(const rpc_msg_graph_recompute_req & request);
    bool comm_init(const rpc_msg_comm_init_req & request, rpc_msg_comm_init_rsp & response);
    bool comm_allreduce(const rpc_msg_comm_allreduce_req & request);
    bool comm_free(const rpc_msg_comm_free_req & request);
    bool init_tensor(const rpc_msg_init_tensor_req & request);
    bool get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response);
    bool supports_op_batch(const std::vector<uint8_t> & input, std::vector<uint8_t> & response);
    bool supports_op(const rpc_msg_supports_op_req & request, rpc_msg_supports_op_rsp & response);
    bool get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response);
    // aborts every NCCL communicator this client left open; safe to call from another thread (the client watchdog)
    void abort_comms();

    struct stored_graph {
        std::vector<uint8_t>   buffer;
        ggml_cgraph          * graph;
    };

private:
    // empty context for the tensors of one request, valid until the next call
    ggml_context * request_ctx() {
        ggml_reset(req_ctx.get());
        return req_ctx.get();
    }
    // nullptr if the buffer was not allocated by this server
    ggml_backend_buffer_t find_buffer(uint64_t remote_ptr) const {
        ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(remote_ptr);
        return buffers.find(buffer) != buffers.end() ? buffer : nullptr;
    }
    void sync_all_backends();
    bool set_tensor_impl(const uint8_t * input, size_t input_size); // one SET_TENSOR request, without the sync
    bool comm_failed(const char * func) const;
    bool get_cached_file(uint64_t hash, std::vector<uint8_t> & data);
    ggml_tensor * deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor);
    ggml_tensor * deserialize_op(struct ggml_context * ctx, const rpc_tensor & tensor, const rpc_tensor (&srcs)[GGML_MAX_SRC],
                                 const rpc_tensor * view_srcs = nullptr);
    bool deserialize_tensors(struct ggml_context * ctx, const rpc_tensor * tensors, uint32_t n_tensors);
    // the tensors of the request deserialize_tensors last read
    rpc_graph_tensors graph_tensors;


    // pairwise allreduce over a direct connection to the peer server
    struct comm_state {
        socket_ptr              peer;
        uint32_t                rank = 0;
        uint32_t                world = 0;
        ggml_backend_buffer_ptr scratch;
        size_t                  scratch_size = 0;
        std::vector<uint8_t>    send_buf;
        std::vector<uint8_t>    recv_buf;
        bool                    wire_f32 = false;              // send every host-path partial as F32 (RPC_COMM_FLAG_WIRE_F32)
        void *                  nccl = nullptr;                // NCCL communicator with the peer (RPC_COMM_FLAG_NCCL)
        bool                  (*nccl_allreduce)(ggml_backend_t, void *, ggml_tensor *) = nullptr;
        void                  (*nccl_free)(void *) = nullptr;   // COMM_FREE: both ranks free the communicator together
        void                  (*nccl_abort)(void *) = nullptr;  // disconnect without COMM_FREE: the peer may not take part
        bool                    nccl_aborted = false;          // the communicator was aborted: all-reduces fail from now on
        bool                    nccl_wire_bf16 = false;        // both ranks asked for the BF16 wire (GGML_NCCL_WIRE_BF16)
        // world > 2: a direct connection to every other rank (peers[rank] stays empty), each rank's partial behind its
        // rpc_comm_part_hdr, the sum, and how many all-reduces this rank has run
        std::vector<socket_ptr>           peers;
        std::vector<std::vector<uint8_t>> parts;
        std::vector<float>                sum;
        uint64_t                          seq = 0;
        bool                              mesh_eager = false; // every link is RDMA: small partials go to all peers at once
        bool                              mesh_chunked = false; // every rank agreed to send large partials in pieces
        bool                              mesh_scatter = false; // and to reduce them by a reduce-scatter and an all-gather
        // GGML_RPC_COMM_ASYNC: the all-reduces queued on the backend's stream, exchanged by a thread of their own
        std::unique_ptr<struct rpc_comm_async, rpc_comm_async_deleter> async;
    };

    // guards nccl and nccl_aborted in comm_states, which abort_comms changes from the client watchdog thread
    std::mutex comm_mutex;

    bool comm_init_mesh(const rpc_msg_comm_init_req & request, comm_state & state);
    bool comm_allreduce_mesh(comm_state & state, ggml_backend_t backend, ggml_tensor * t_dst, bool zero);
    bool comm_allreduce_mesh_async(comm_state & state, ggml_backend_t backend, ggml_tensor * t_dst, bool zero);

    std::vector<ggml_backend_t> backends;
    const char * cache_dir;
    std::unordered_set<ggml_backend_buffer_t> buffers;
    // computed graphs cached per backend, keyed by uid
    std::vector<std::unordered_map<uint64_t, stored_graph>> stored_graphs;
    std::vector<comm_state> comm_states;
    // SET_TENSOR data is received in chunks through this buffer
    std::vector<uint8_t> set_tensor_buf;
    ggml_context_ptr req_ctx;
};

void rpc_server::hello(rpc_msg_hello_rsp & response) {
    response.major = RPC_PROTO_MAJOR_VERSION;
    response.minor = RPC_PROTO_MINOR_VERSION;
    response.patch = RPC_PROTO_PATCH_VERSION;
    response.flags = cache_dir ? RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH : 0;
    LOG_DBG("[%s] version: %d.%d.%d\n", __func__, response.major, response.minor, response.patch);
}

bool rpc_server::get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft;
    ggml_context * ctx = request_ctx();

    ggml_tensor * tensor = deserialize_op(ctx, request.tensor, request.srcs);
    if (tensor == nullptr) {
        LOG_ERROR("Null tensor pointer passed to server get_alloc_size function.\n");
        return false;
    }

    LOG_DBG2("[%s] device: %u, tensor: %s, buffer: %p, data: %p\n", __func__, dev_id, rpc_log_format_tensor(tensor).c_str(),
             (void*)tensor->buffer, tensor->data);
    if (tensor->buffer == nullptr) {
        //No buffer allocated.
        buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    } else {
        buft = tensor->buffer->buft;
    }

    response.alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);

    return true;
}

// Rebuilds the tensors of a request into graph_tensors, in request order. They must be in topological order (see
// add_tensor): a source sent after its user is rejected; a tensor may be its own source (ggml_cast).
// Returns false on a malformed request.
bool rpc_server::deserialize_tensors(struct ggml_context * ctx, const rpc_tensor * tensors, uint32_t n_tensors) {
    if (!graph_tensors.reset(tensors, n_tensors)) {
        LOG_ERROR("[%s] a tensor has a zero or duplicate id\n", __func__);
        return false;
    }
    // a tensor made before the one being made, or that one itself; nullptr for id 0
    auto lookup = [&](uint64_t id, ggml_tensor ** out) {
        if (id == 0) {
            *out = nullptr;
            return true;
        }
        const int64_t pos = graph_tensors.find(id);
        if (pos < 0 || graph_tensors.made[pos] == nullptr) {
            return false;
        }
        *out = graph_tensors.made[pos];
        return true;
    };
    for (uint32_t i = 0; i < n_tensors; i++) {
        const rpc_tensor & wire = tensors[i];
        ggml_tensor * result = deserialize_tensor(ctx, &wire);
        if (result == nullptr) {
            return false;
        }
        if (result->buffer == nullptr && result->data != nullptr) {
            LOG_ERROR("[%s] tensor %u (id=%" PRIu64 ") has a data pointer but no buffer\n", __func__, i, wire.id);
            return false;
        }
        graph_tensors.made[i] = result;
        bool found = lookup(wire.view_src, &result->view_src);
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            found = found && lookup(wire.src[s], &result->src[s]);
        }
        if (!found) {
            LOG_ERROR("[%s] tensor %u (id=%" PRIu64 ") references a tensor that was not sent before it\n", __func__, i, wire.id);
            return false;
        }
        result->view_offs = wire.view_offs;
        if (!rpc_check_view(result)) {
            LOG_ERROR("[%s] view %u (id=%" PRIu64 ", view_offs=%" PRIu64 ") out of view_src bounds\n", __func__, i, wire.id, wire.view_offs);
            return false;
        }
    }
    return true;
}

bool rpc_server::supports_op_batch(const std::vector<uint8_t> & input, std::vector<uint8_t> & response) {
    // the request has the same format as GRAPH_COMPUTE, see serialize_graph
    rpc_reader reader(input);
    rpc_msg_graph_compute_req request;
    const uint8_t * node_ids;
    uint32_t        n_tensors;
    const uint8_t * tensor_data;
    if (!reader.read(request) || !reader.read_bytes(node_ids, request.n_nodes, sizeof(uint64_t)) ||
        !reader.read(n_tensors) || !reader.read_bytes(tensor_data, n_tensors, sizeof(rpc_tensor)) || !reader.empty()) {
        LOG_ERROR("[%s] malformed request\n", __func__);
        return false;
    }
    const uint32_t device  = request.device;
    const uint32_t n_nodes = request.n_nodes;
    if (device >= backends.size()) {
        return false;
    }
    const rpc_tensor * tensors = (const rpc_tensor *) tensor_data;
    ggml_backend_dev_t dev = ggml_backend_get_device(backends[device]);

    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead()*((size_t)n_tensors + 1),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (ctx_ptr == nullptr) {
        LOG_ERROR("[%s] failed to allocate context for %u tensors\n", __func__, n_tensors);
        return false;
    }
    ggml_context * ctx = ctx_ptr.get();

    if (!deserialize_tensors(ctx, tensors, n_tensors)) {
        return false;
    }

    LOG_DBG2("[%s] device: %u, n_nodes: %u, n_tensors: %u\n", __func__, device, n_nodes, n_tensors);
    response.assign(n_nodes, 0);
    for (uint32_t i = 0; i < n_nodes; i++) {
        uint64_t id;
        memcpy(&id, node_ids + (size_t)i*sizeof(id), sizeof(id));
        const int64_t pos = id != 0 ? graph_tensors.find(id) : -1;
        if (pos < 0) {
            LOG_ERROR("[%s] node %u (id=%" PRIu64 ") is not in the tensor list\n", __func__, i, id);
            return false;
        }
        const ggml_tensor * node = graph_tensors.made[pos];
        response[i] = !rpc_op_has_client_pointers(node) && ggml_backend_dev_supports_op(dev, node);
    }
    return true;
}

bool rpc_server::supports_op(const rpc_msg_supports_op_req & request, rpc_msg_supports_op_rsp & response) {
    if (request.device >= backends.size()) {
        return false;
    }
    ggml_tensor * op = deserialize_op(request_ctx(), request.tensor, request.srcs, request.view_srcs);
    if (op == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backends[request.device]);
    // as SUPPORTS_OP_BATCH: an op whose params hold the client's pointers is never supported here
    response.result = !rpc_op_has_client_pointers(op) && ggml_backend_dev_supports_op(dev, op);
    LOG_DBG2("[%s] device: %u, op: %s -> %d\n", __func__, request.device, rpc_log_format_tensor(op).c_str(), response.result);
    return true;
}

bool rpc_server::alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, request.size);
    response.remote_ptr = 0;
    response.remote_size = 0;
    if (buffer != nullptr) {
        response.remote_ptr = reinterpret_cast<uint64_t>(buffer);
        response.remote_size = buffer->size;
        LOG_DBG("[%s] device: %u, size: %s -> remote_ptr: 0x%" PRIx64 ", remote_size: %s\n",
                __func__, dev_id, rpc_log_format_size(request.size).c_str(), response.remote_ptr,
                rpc_log_format_size(response.remote_size).c_str());
        buffers.insert(buffer);
    } else {
        LOG_WARN("[%s] device: %u, size: %s -> failed\n", __func__, dev_id, rpc_log_format_size(request.size).c_str());
    }
    return true;
}

bool rpc_server::get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t alignment = ggml_backend_buft_get_alignment(buft);
    LOG_DBG2("[%s] device: %u, alignment: %s\n", __func__, dev_id, rpc_log_format_size(alignment).c_str());
    response.alignment = alignment;
    return true;
}

bool rpc_server::get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t max_size = ggml_backend_buft_get_max_size(buft);
    LOG_DBG2("[%s] device: %u, max_size: %s\n", __func__, dev_id, rpc_log_format_size(max_size).c_str());
    response.max_size = max_size;
    return true;
}

bool rpc_server::buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response) {
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = find_buffer(request.remote_ptr);
    if (buffer == nullptr) {
        LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    void * base = ggml_backend_buffer_get_base(buffer);
    response.base_ptr = reinterpret_cast<uint64_t>(base);
    return true;
}

bool rpc_server::free_buffer(const rpc_msg_free_buffer_req & request) {
    sync_all_backends();
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = find_buffer(request.remote_ptr);
    if (buffer == nullptr) {
        LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    // Discard all cached graphs to avoid use-after-free in graph_recompute,
    // since their nodes may hold pointers to the buffer being freed. The client
    // will have to re-serialize its graphs from now on.
    // Erase the entries, so that the cache size stays in step with the client,
    // which forgets its graph uids too.
    for (auto & sgs : stored_graphs) {
        sgs.clear();
    }
    ggml_backend_buffer_free(buffer);
    buffers.erase(buffer);
    return true;
}

bool rpc_server::buffer_clear(const rpc_msg_buffer_clear_req & request) {
    sync_all_backends();
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 ", value: %u\n", __func__, request.remote_ptr, request.value);
    ggml_backend_buffer_t buffer = find_buffer(request.remote_ptr);
    if (buffer == nullptr) {
        LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    ggml_backend_buffer_clear(buffer, request.value);
    return true;
}

bool rpc_server::memset_tensor(const rpc_msg_memset_tensor_req & request) {
    sync_all_backends();
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, request.size)) {
        return false;
    }

    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, value: %u\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void *) tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(request.size).c_str(), request.value);
    ggml_backend_tensor_memset(tensor, request.value, request.offset, request.size);
    return true;
}

// rejects the values that ggml_new_tensor or the backends would assert on
ggml_tensor * rpc_server::deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor) {
    if (tensor->type >= GGML_TYPE_COUNT || ggml_blck_size((ggml_type) tensor->type) == 0) {
        LOG_ERROR("[%s] invalid tensor type: %u\n", __func__, tensor->type);
        return nullptr;
    }
    const ggml_type type = (ggml_type) tensor->type;
    if (tensor->op >= GGML_OP_COUNT) {
        LOG_ERROR("[%s] invalid tensor op: %u\n", __func__, tensor->op);
        return nullptr;
    }
    if (tensor->ne[0] % ggml_blck_size(type) != 0) {
        LOG_ERROR("[%s] ne[0] = %u is not a multiple of the %s block size\n", __func__, tensor->ne[0], ggml_type_name(type));
        return nullptr;
    }
    // same element count check as ggml_new_tensor
    uint64_t nelements = tensor->ne[0];
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (tensor->ne[i] > 1) {
            if ((uint64_t) INT64_MAX / tensor->ne[i] <= nelements) {
                LOG_ERROR("[%s] element count overflows int64_t\n", __func__);
                return nullptr;
            }
            nelements *= tensor->ne[i];
        }
    }
    uint64_t nbytes;
    if (!rpc_tensor_nbytes(*tensor, nbytes)) {
        LOG_ERROR("[%s] tensor size overflows\n", __func__);
        return nullptr;
    }

    ggml_backend_buffer_t buffer = find_buffer(tensor->buffer);
    if (buffer && nbytes > 0 && !rpc_in_buffer(buffer, tensor->data, nbytes)) {
        LOG_ERROR("[%s] tensor '%.*s' (op %s, type %s) data 0x%" PRIx64 " with size %" PRIu64 " out of buffer bounds "
                  "(base %p, size %zu)\n", __func__, (int) sizeof(tensor->name), tensor->name, ggml_op_name((ggml_op) tensor->op),
                  ggml_type_name(type), tensor->data, nbytes, ggml_backend_buffer_get_base(buffer), ggml_backend_buffer_get_size(buffer));
        return nullptr;
    }

    ggml_tensor * result = ggml_new_tensor_4d(ctx, type, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);
    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result->nb[i] = tensor->nb[i];
    }
    result->buffer = buffer;
    result->op = (ggml_op) tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result->op_params[i] = tensor->op_params[i];
    }
    result->flags = tensor->flags;
    result->data = reinterpret_cast<void *>(tensor->data);
    ggml_set_name(result, tensor->name);
    return result;
}

// the op with its srcs set; srcs with a zero id stay null
// with view_srcs (see rpc_msg_supports_op_req), also sets view_src and view_offs of the op and of each src
ggml_tensor * rpc_server::deserialize_op(struct ggml_context * ctx, const rpc_tensor & tensor, const rpc_tensor (&srcs)[GGML_MAX_SRC],
                                         const rpc_tensor * view_srcs) {
    ggml_tensor * result = deserialize_tensor(ctx, &tensor);
    if (result == nullptr) {
        return nullptr;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (srcs[i].id != 0) {
            result->src[i] = deserialize_tensor(ctx, &srcs[i]);
            if (result->src[i] == nullptr) {
                return nullptr;
            }
        }
    }
    if (view_srcs == nullptr) {
        return result;
    }
    const rpc_tensor * wires[1 + GGML_MAX_SRC];
    ggml_tensor *      tensors[1 + GGML_MAX_SRC];
    for (int i = 0; i < 1 + GGML_MAX_SRC; i++) {
        wires[i]   = i == 0 ? &tensor : &srcs[i - 1];
        tensors[i] = i == 0 ? result  : result->src[i - 1];
    }
    for (int i = 0; i < 1 + GGML_MAX_SRC; i++) {
        if (tensors[i] == nullptr || wires[i]->view_src == 0) {
            continue;
        }
        if (view_srcs[i].id != wires[i]->view_src) {
            LOG_ERROR("[%s] view_src %d has id %" PRIu64 ", expected %" PRIu64 "\n", __func__, i, view_srcs[i].id, wires[i]->view_src);
            return nullptr;
        }
        // reuse the op or a src if it is the view_src
        ggml_tensor * view_src = nullptr;
        for (int j = 0; j < 1 + GGML_MAX_SRC && view_src == nullptr; j++) {
            if (tensors[j] != nullptr && wires[j]->id == wires[i]->view_src) {
                view_src = tensors[j];
            }
        }
        if (view_src == nullptr) {
            view_src = deserialize_tensor(ctx, &view_srcs[i]);
            if (view_src == nullptr) {
                return nullptr;
            }
        }
        tensors[i]->view_src  = view_src;
        tensors[i]->view_offs = wires[i]->view_offs;
        if (view_src == tensors[i] || !rpc_check_view(tensors[i])) {
            LOG_ERROR("[%s] invalid view %d (view_offs=%" PRIu64 ")\n", __func__, i, wires[i]->view_offs);
            return nullptr;
        }
    }
    return result;
}

bool rpc_server::set_tensor(socket_ptr sock, uint64_t input_size) {
    sync_all_backends();
    // | rpc_msg_set_tensor_req | data (size bytes) |
    rpc_msg_set_tensor_req request;
    if (input_size < sizeof(request) || !sock->recv_data(&request, sizeof(request))) {
        return false;
    }
    const uint8_t  cache_flag = request.cache_flag;
    const uint64_t offset     = request.offset;
    const size_t   size       = input_size - sizeof(request);

    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, offset, size)) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, offset,
            rpc_log_format_size(size).c_str());

    if (cache_dir && cache_flag) {
        // the whole data is needed to compute the hash
        std::vector<uint8_t> data(size);
        if (!sock->recv_data(data.data(), size)) {
            return false;
        }
        uint64_t hash = fnv_hash(data.data(), size);
        char hash_str[17];
        snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
        // save to cache_dir/hash_str
        fs::path cache_file = fs::path(cache_dir) / hash_str;
        std::ofstream ofs(cache_file, std::ios::binary);
        ofs.write((const char *)data.data(), size);
        LOG_INFO("[%s] saved to '%s'\n", __func__, cache_file.string().c_str());
        ggml_backend_tensor_set(tensor, data.data(), offset, size);
        return true;
    }

    // a buffer of the tensor size would be allocated and page faulted for every tensor, which is slow
    const size_t chunk_size = 16*1024*1024;
    if (set_tensor_buf.size() < std::min(size, chunk_size)) {
        set_tensor_buf.resize(std::min(size, chunk_size));
    }
    for (size_t done = 0; done < size; ) {
        const size_t n = std::min(size - done, chunk_size);
        if (!sock->recv_data(set_tensor_buf.data(), n)) {
            return false;
        }
        ggml_backend_tensor_set(tensor, set_tensor_buf.data(), offset + done, n);
        done += n;
    }
    return true;
}

bool rpc_server::set_tensor_multi(const std::vector<uint8_t> & input) {
    // serialization format: | n_writes (4 bytes) | n_writes x (| size (8 bytes) | SET_TENSOR request (size bytes) |) |
    sync_all_backends();
    uint32_t n_writes;
    if (input.size() < sizeof(n_writes)) {
        return false;
    }
    memcpy(&n_writes, input.data(), sizeof(n_writes));
    size_t pos = sizeof(n_writes);
    for (uint32_t i = 0; i < n_writes; i++) {
        uint64_t size;
        if (input.size() - pos < sizeof(size)) {
            return false;
        }
        memcpy(&size, input.data() + pos, sizeof(size));
        pos += sizeof(size);
        if (input.size() - pos < size) {
            return false;
        }
        if (!set_tensor_impl(input.data() + pos, size)) {
            return false;
        }
        pos += size;
    }
    return pos == input.size();
}

bool rpc_server::set_tensor_impl(const uint8_t * input, size_t input_size) {
    // | rpc_msg_set_tensor_req | data (size bytes) |
    rpc_msg_set_tensor_req request;
    if (input_size < sizeof(request)) {
        return false;
    }
    memcpy(&request, input, sizeof(request));
    const uint8_t  cache_flag = request.cache_flag;
    const uint64_t offset     = request.offset;
    const size_t   size       = input_size - sizeof(request);

    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, offset, size)) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, offset,
            rpc_log_format_size(size).c_str());

    const void * data = input + sizeof(request);
    if (cache_dir && cache_flag) {
        uint64_t hash = fnv_hash((const uint8_t*)data, size);
        char hash_str[17];
        snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
        // save to cache_dir/hash_str
        fs::path cache_file = fs::path(cache_dir) / hash_str;
        std::ofstream ofs(cache_file, std::ios::binary);
        ofs.write((const char *)data, size);
        LOG_INFO("[%s] saved to '%s'\n", __func__, cache_file.string().c_str());
    }
    ggml_backend_tensor_set(tensor, data, offset, size);
    return true;
}

bool rpc_server::set_tensor_2d(const std::vector<uint8_t> & input) {
    sync_all_backends();
    // | rpc_msg_tensor_2d_req | data (size * n_copies bytes) |
    rpc_reader reader(input);
    rpc_msg_tensor_2d_req request;
    if (!reader.read(request)) {
        return false;
    }

    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, request.size, request.n_copies, request.stride)) {
        return false;
    }
    const uint8_t * data;
    if (!reader.read_bytes(data, request.n_copies, request.size) || !reader.empty()) {
        LOG_ERROR("[%s] data size does not match size * n_copies\n", __func__);
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, n_copies: %" PRIu64 ", stride: %" PRIu64 "\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(request.size).c_str(), request.n_copies, request.stride);

    ggml_backend_tensor_set_2d(tensor, data, request.offset, request.size, request.n_copies, request.stride, request.size);
    return true;
}

bool rpc_server::get_cached_file(uint64_t hash, std::vector<uint8_t> & data) {
    if (!cache_dir) {
        return false;
    }
    char hash_str[17];
    snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
    fs::path cache_file = fs::path(cache_dir) / hash_str;
    std::error_code ec;
    if (!fs::exists(cache_file, ec)) {
        return false;
    }
    std::ifstream ifs(cache_file, std::ios::binary);
    ifs.seekg(0, std::ios::end);
    size_t size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    data.resize(size);
    ifs.read((char *)data.data(), size);
    return true;
}

bool rpc_server::set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response)
{
    sync_all_backends();
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, 0)) {
        return false;
    }

    std::vector<uint8_t> cached_file;
    if (!get_cached_file(request.hash, cached_file)) {
        LOG_DBG2("[%s] tensor: %s, offset: %" PRIu64 ", hash: 0x%" PRIx64 ", cache miss\n",
                __func__, rpc_log_format_tensor(tensor).c_str(), request.offset, request.hash);
        response.result = 0;
        return true;
    }
    size_t size = cached_file.size();
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, hash: 0x%" PRIx64 ", cache hit\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(size).c_str(), request.hash);

    if (!rpc_check_region(__func__, tensor, request.offset, size)) {
        return false;
    }
    ggml_backend_tensor_set(tensor, cached_file.data(), request.offset, size);
    response.result = 1;
    return true;
}

bool rpc_server::init_tensor(const rpc_msg_init_tensor_req & request) {
    sync_all_backends();
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (tensor == nullptr) {
        LOG_ERROR("Null tensor pointer passed to server init_tensor function.\n");
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p\n", __func__, rpc_log_format_tensor(tensor).c_str(),
            (void*)tensor->buffer, tensor->data);
    // Call the backend's buffer_init_tensor function
    ggml_backend_buffer_t buffer = tensor->buffer;
    if (buffer && buffer->iface.init_tensor) {
        buffer->iface.init_tensor(buffer, tensor);
    } else {
        if (!buffer) {
            LOG_ERROR("Tensor with null buffer passed to init_tensor function\n");
        }
    }

    if (tensor->extra != nullptr) {
        // This pointer can either be passed around client/server, or probably better stored server-side and kept track of.
        // Currently unimplemented.
        LOG_ERROR("tensor->extra populated by the backend, this is currently unsupported.\n");
        return false;
    }

    return true;
}

bool rpc_server::get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response) {
    sync_all_backends();
    if (comm_failed(__func__)) {
        return false;
    }
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, request.size)) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
             rpc_log_format_size(request.size).c_str());

    response.resize(request.size, 0);
    ggml_backend_tensor_get(tensor, response.data(), request.offset, request.size);
    return true;
}

bool rpc_server::get_tensor_2d(const rpc_msg_tensor_2d_req & request, std::vector<uint8_t> & response) {
    sync_all_backends();
    if (comm_failed(__func__)) {
        return false;
    }
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, request.size, request.n_copies, request.stride)) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, n_copies: %" PRIu64 ", stride: %" PRIu64 "\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(request.size).c_str(), request.n_copies, request.stride);

    response.resize(request.size * request.n_copies, 0);
    ggml_backend_tensor_get_2d(tensor, response.data(), request.offset, request.size, request.n_copies, request.stride, request.size);
    return true;
}

bool rpc_server::copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response) {
    sync_all_backends();
    ggml_context * ctx = request_ctx();

    ggml_tensor * src = deserialize_tensor(ctx, &request.src);
    ggml_tensor * dst = deserialize_tensor(ctx, &request.dst);
    if (src == nullptr || src->buffer == nullptr || !rpc_check_region(__func__, dst, 0, ggml_nbytes(src))) {
        LOG_ERROR("[%s] invalid tensors\n", __func__);
        return false;
    }

    LOG_DBG2("[%s] src: %s -> dst: %s\n", __func__, rpc_log_format_tensor(src).c_str(), rpc_log_format_tensor(dst).c_str());

    response.result = ggml_backend_buffer_copy_tensor(src, dst);
    return true;
}

bool rpc_server::graph_compute(const std::vector<uint8_t> & input) {
    // | rpc_msg_graph_compute_req | nodes (n_nodes * uint64_t) | n_tensors (uint32_t) | tensors (n_tensors * rpc_tensor) |
    rpc_reader reader(input);
    rpc_msg_graph_compute_req request;
    const uint8_t * node_ids;
    uint32_t        n_tensors;
    const uint8_t * tensor_data;
    if (!reader.read(request) || !reader.read_bytes(node_ids, request.n_nodes, sizeof(uint64_t)) ||
        !reader.read(n_tensors) || !reader.read_bytes(tensor_data, n_tensors, sizeof(rpc_tensor)) || !reader.empty()) {
        LOG_ERROR("[%s] malformed request\n", __func__);
        return false;
    }
    const uint32_t device  = request.device;
    const uint64_t uid     = request.uid;
    const uint32_t n_nodes = request.n_nodes;
    if (device >= backends.size()) {
        return false;
    }
    const rpc_tensor * tensors = (const rpc_tensor *) tensor_data;
    LOG_DBG("[%s] device: %u, uid: %" PRIu64 ", n_nodes: %u, n_tensors: %u\n", __func__, device, uid, n_nodes, n_tensors);

    // graphs with uid == 0 are not cached, see GRAPH_CACHE_MAX for the eviction policy
    if (uid != 0 && stored_graphs[device].size() >= GRAPH_CACHE_MAX) {
        LOG_DBG("[%s] clearing graph cache for device %u (%zu entries)\n",
                __func__, device, stored_graphs[device].size());
        stored_graphs[device].clear();
    }
    stored_graph sg_tmp;
    stored_graph & sg = uid != 0 ? stored_graphs[device][uid] : sg_tmp;

    size_t buf_size = ggml_tensor_overhead()*(n_nodes + n_tensors) + ggml_graph_overhead_custom(n_nodes, false);
    if (sg.buffer.size() < buf_size) {
        sg.buffer.resize(buf_size);
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ sg.buffer.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
    graph->n_nodes = n_nodes;

    // the compute itself is asynchronous, so building the graph is the only server-side cost
    // observable here - the round trip is timed on the client
    const auto t_deserialize = std::chrono::steady_clock::now();

    if (!deserialize_tensors(ctx, tensors, n_tensors)) {
        return false;
    }
    for (uint32_t i = 0; i < n_nodes; i++) {
        uint64_t id;
        memcpy(&id, node_ids + i*sizeof(id), sizeof(id));
        const int64_t pos = id != 0 ? graph_tensors.find(id) : -1;
        if (pos < 0) {
            LOG_ERROR("[%s] graph node %u (id=%" PRIu64 ") is not in the tensor list\n", __func__, i, id);
            return false;
        }
        ggml_tensor * node = graph_tensors.made[pos];
        if (!rpc_check_node(node)) {
            LOG_ERROR("[%s] graph node %u (%s) is a custom op, or it or one of its sources is not allocated on this server\n", __func__, i, node->name);
            return false;
        }
        const size_t hash_pos = ggml_hash_insert(&graph->visited_hash_set, node);
        if (hash_pos == GGML_HASHSET_ALREADY_EXISTS) {
            LOG_ERROR("[%s] graph node %u (id=%" PRIu64 ") is a duplicate\n", __func__, i, id);
            return false;
        }
        graph->nodes[i] = node;
        graph->use_counts[hash_pos] = tensors[pos].use_count;
        LOG_DBG3("[%s] node %u: id=%" PRIu64 ", %s\n", __func__, i, id, rpc_log_format_tensor(node).c_str());
    }
    const std::chrono::duration<double, std::milli> deserialize_ms = std::chrono::steady_clock::now() - t_deserialize;

    ggml_status status = ggml_backend_graph_compute_async(backends[device], graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    sg.graph = graph;
    LOG_DBG3("[%s] device: %u, graph build: %.3f ms\n", __func__, device, deserialize_ms.count());
    return true;
}

bool rpc_server::graph_recompute(const rpc_msg_graph_recompute_req & request) {
    uint32_t device = request.device;
    if (device >= backends.size()) {
        return false;
    }
    auto it = stored_graphs[device].find(request.uid);
    if (it == stored_graphs[device].end() || it->second.graph == nullptr) {
        LOG_ERROR("[%s] device: %u, graph with uid %" PRIu64 " not found\n", __func__, device, request.uid);
        return false;
    }
    ggml_cgraph * graph = it->second.graph;
    LOG_DBG("[%s] device: %u, uid: %" PRIu64 "\n", __func__, device, request.uid);
    ggml_status status = ggml_backend_graph_compute_async(backends[device], graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    return true;
}

// graph compute is asynchronous; commands that read or write buffer data synchronize first
void rpc_server::sync_all_backends() {
    for (ggml_backend_t backend : backends) {
        ggml_backend_synchronize(backend);
    }
}

// An all-reduce queued on a stream (GGML_RPC_COMM_ASYNC) whose exchange failed let the stream go on with NaN in place
// of the sum: data read after that must not reach the client, which is dropped instead.
bool rpc_server::comm_failed(const char * func) const {
    for (size_t device = 0; device < comm_states.size(); device++) {
        const comm_state & state = comm_states[device];
        if (state.async != nullptr && rpc_comm_async_broken(*state.async)) {
            LOG_ERROR("[%s] device %zu: an all-reduce failed, so this rank's results are not valid; dropping the client\n",
                      func, device);
            return true;
        }
    }
    return false;
}

// The comm link between two servers uses the same caps negotiation as the client HELLO,
// so it gets the same transport upgrades (e.g. RDMA).
// NCCL between the two servers of the pairwise comm, through the CUDA backend's exports
typedef bool   (*rpc_nccl_unique_id_t)(void * out, size_t size);
typedef void * (*rpc_nccl_comm_init_rank_t)(ggml_backend_t backend, const void * id, int nranks, int rank);
typedef void   (*rpc_nccl_comm_free_t)(void * comm);
typedef void   (*rpc_nccl_comm_abort_t)(void * comm);
typedef bool   (*rpc_nccl_allreduce_t)(ggml_backend_t backend, void * comm, ggml_tensor * t);

static void * rpc_backend_proc(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg != nullptr ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

bool rpc_server::comm_init(const rpc_msg_comm_init_req & request, rpc_msg_comm_init_rsp & response) {
    response.ok = 0;
    if (request.device >= backends.size() || request.world < 2 || request.world > RPC_COMM_MAX_WORLD ||
            request.rank >= request.world) {
        return true;
    }
    comm_state & state = comm_states[request.device];
    if (state.peer != nullptr || !state.peers.empty()) {
        response.ok = 1;
        return true;
    }
    if (request.world > 2 || (request.flags & RPC_COMM_FLAG_MESH) != 0) {
        response.ok = comm_init_mesh(request, state) ? 1 : 0;
        return true;
    }
    uint8_t local_caps[RPC_CONN_CAPS_SIZE] = {};
    uint8_t remote_caps[RPC_CONN_CAPS_SIZE] = {};
    if (request.rank == 0) {
        socket_ptr srv = socket_t::create_server("0.0.0.0", request.port);
        if (srv == nullptr) {
            LOG_ERROR("[%s] failed to listen on comm port %u\n", __func__, request.port);
            return true;
        }
        state.peer = srv->accept();
        if (state.peer == nullptr) {
            return true;
        }
        if (!state.peer->recv_data(remote_caps, sizeof(remote_caps))) {
            state.peer = nullptr;
            return true;
        }
        state.peer->get_caps(local_caps);
        if (!state.peer->send_data(local_caps, sizeof(local_caps))) {
            state.peer = nullptr;
            return true;
        }
        state.peer->update_caps(remote_caps);
    } else {
        const std::string host(request.host, strnlen(request.host, sizeof(request.host)));
        // rank 0 may not be listening yet, retry for a few seconds
        for (int i = 0; i < 100 && state.peer == nullptr; i++) {
            state.peer = socket_t::connect(host.c_str(), request.port);
            if (state.peer == nullptr) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        if (state.peer == nullptr) {
            LOG_ERROR("[%s] failed to connect to peer %s:%u\n", __func__, host.c_str(), request.port);
            return true;
        }
        state.peer->get_caps(local_caps);
        if (!state.peer->send_data(local_caps, sizeof(local_caps)) ||
            !state.peer->recv_data(remote_caps, sizeof(remote_caps))) {
            state.peer = nullptr;
            return true;
        }
        state.peer->update_caps(remote_caps);
    }
    state.rank     = request.rank;
    state.world    = request.world;
    state.wire_f32 = (request.flags & RPC_COMM_FLAG_WIRE_F32) != 0;

    // RPC_COMM_FLAG_NCCL: reduce on the device with NCCL, queued on the backend's stream, instead of copying each
    // partial to the host and exchanging it over the peer connection. The client sends the same flags to both ranks,
    // so both take this branch, and they agree on whether NCCL is available before initializing it, because
    // ncclCommInitRank waits for every rank to join.
    if ((request.flags & RPC_COMM_FLAG_NCCL) != 0) {
        ggml_backend_t backend = backends[request.device];
        auto unique_id = (rpc_nccl_unique_id_t)      rpc_backend_proc(backend, "ggml_backend_cuda_nccl_unique_id");
        auto init_rank = (rpc_nccl_comm_init_rank_t) rpc_backend_proc(backend, "ggml_backend_cuda_nccl_comm_init_rank");
        state.nccl_allreduce = (rpc_nccl_allreduce_t)  rpc_backend_proc(backend, "ggml_backend_cuda_nccl_allreduce");
        state.nccl_free      = (rpc_nccl_comm_free_t)  rpc_backend_proc(backend, "ggml_backend_cuda_nccl_comm_free");
        state.nccl_abort     = (rpc_nccl_comm_abort_t) rpc_backend_proc(backend, "ggml_backend_cuda_nccl_comm_abort");
        uint8_t ok = unique_id != nullptr && init_rank != nullptr && state.nccl_allreduce != nullptr && state.nccl_free != nullptr &&
                     state.nccl_abort != nullptr;
        uint8_t peer_ok = 0;
        uint8_t id[128] = {};
        bool sent;
        if (request.rank == 0) {
            ok = ok && unique_id(id, sizeof(id));
            sent = state.peer->send_data(&ok, 1) && state.peer->send_data(id, sizeof(id)) && state.peer->flush() &&
                   state.peer->recv_data(&peer_ok, 1);
        } else {
            sent = state.peer->recv_data(&peer_ok, 1) && state.peer->recv_data(id, sizeof(id)) &&
                   state.peer->send_data(&ok, 1) && state.peer->flush();
        }
        if (!sent) {
            // the peer connection failed mid-handshake, so the ranks may now disagree: this COMM_INIT fails
            state.peer = nullptr;
            return true;
        }
        if (ok && peer_ok) {
            void * nccl = init_rank(backend, id, (int) request.world, (int) request.rank);
            {
                std::lock_guard<std::mutex> lock(comm_mutex);
                state.nccl = nccl;
            }
            // ncclCommInitRank can succeed on one rank and fail on the other, so the ranks agree on its result as
            // well: unless both have a communicator, neither keeps one, and both copy through the host. The same byte
            // carries this rank's wish for the BF16 wire (GGML_NCCL_WIRE_BF16, read by the backend): NCCL sums one
            // datatype per collective, so the wire is BF16 only when both ranks sent the same wish (rpc_nccl_wire_agree):
            // with gathers kept F32 when both backends can, rounded on both when neither can, F32 otherwise
            const rpc_nccl_wire_procs procs = {
                (rpc_nccl_wire_bf16_wanted_t)   rpc_backend_proc(backend, "ggml_backend_cuda_nccl_wire_bf16_wanted"),
                (rpc_nccl_comm_set_wire_bf16_t) rpc_backend_proc(backend, "ggml_backend_cuda_nccl_comm_set_wire_bf16"),
                // a backend that keeps gathers F32 on the BF16 wire exports this setter; one that does not rounds them
                (rpc_nccl_comm_set_wire_bf16_t) rpc_backend_proc(backend, "ggml_backend_cuda_nccl_comm_set_wire_bf16_exact"),
            };
            const bool    inited      = nccl != nullptr;
            const bool    wire_wanted = rpc_nccl_wire_wanted(inited, procs);
            const uint8_t word        = rpc_nccl_word(inited, wire_wanted, procs);
            uint8_t peer_word = 0;
            const bool agreed = request.rank == 0 ?
                state.peer->send_data(&word, 1) && state.peer->flush() && state.peer->recv_data(&peer_word, 1) :
                state.peer->recv_data(&peer_word, 1) && state.peer->send_data(&word, 1) && state.peer->flush();
            const bool peer_inited = (peer_word & RPC_NCCL_INITED) != 0;
            if (!agreed || !peer_inited) {
                std::lock_guard<std::mutex> lock(comm_mutex);
                if (state.nccl != nullptr) {
                    state.nccl_abort(state.nccl);
                    state.nccl = nullptr;
                }
            }
            if (!agreed) {
                state.peer = nullptr;
                return true;
            }
            if (inited && peer_inited) {
                const bool          peer_wire = (peer_word & (RPC_NCCL_WIRE_BF16 | RPC_NCCL_WIRE_BF16_EXACT)) != 0;
                const rpc_nccl_wire wire      = rpc_nccl_wire_agree(word, peer_word);
                if (wire_wanted && peer_wire && wire == RPC_NCCL_WIRE_AGREED_F32) {
                    LOG_WARN("[%s] device %u one rank of this pair keeps gathers F32 on the BF16 wire and the other rounds them, so the all-reduce wire stays F32 on both ranks; run the same build on every rank\n",
                             __func__, request.device);
                } else if (wire_wanted != peer_wire) {
                    LOG_WARN("[%s] device %u GGML_NCCL_WIRE_BF16 is set on %s rank of this pair, so the all-reduce wire stays F32 on both ranks; set it on every rank, or on none\n",
                             __func__, request.device, wire_wanted ? "this rank but not the peer" : "the peer but not this");
                }
                std::lock_guard<std::mutex> lock(comm_mutex);
                state.nccl_wire_bf16 = wire != RPC_NCCL_WIRE_AGREED_F32;
                rpc_nccl_wire_set(state.nccl, procs, wire);
            }
        }
        bool nccl_on;
        bool nccl_wire_bf16;
        {
            // the client watchdog may abort the communicator at any time from here on
            std::lock_guard<std::mutex> lock(comm_mutex);
            nccl_on        = state.nccl != nullptr;
            nccl_wire_bf16 = state.nccl_wire_bf16;
        }
        LOG_INFO("[%s] device %u NCCL all-reduce %s\n", __func__, request.device,
                 !nccl_on ? "unavailable, copying through the host" : nccl_wire_bf16 ? "on, BF16 wire for large F32 reductions" : "on");
    }
    LOG_INFO("[%s] device %u joined pairwise comm as rank %u\n", __func__, request.device, request.rank);
    response.ok = 1;
    return true;
}

bool rpc_server::comm_allreduce(const rpc_msg_comm_allreduce_req & request) {
    if (request.device >= backends.size()) {
        return false;
    }
    comm_state & state = comm_states[request.device];
    if (state.peer == nullptr && state.peers.empty()) {
        LOG_ERROR("[%s] no communicator for device %u\n", __func__, request.device);
        return false;
    }
    ggml_backend_t backend = backends[request.device];

    size_t ctx_size = 16*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(8, false);
    struct ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * t_dst = deserialize_tensor(ctx, &request.tensor);
    if (t_dst == nullptr || t_dst->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    const size_t  nbytes = ggml_nbytes(t_dst);
    const int64_t ne     = ggml_nelements(t_dst);
    if (nbytes == 0) {
        return true;
    }
    // Every path below reduces ne floats laid out densely from t_dst->data: NCCL in place, the mesh and the pairwise
    // exchange through scratch sized from nbytes and dense ADD and CPY nodes. deserialize_tensor checked only the
    // nbytes the client's strides span, so the tensor must be a dense F32 one whose floats are exactly those bytes; for
    // a huge ne, ggml_nbytes wraps and is smaller. The meta backend builds only dense partials (its own fallback
    // reduction asserts it), so only a client other than ggml_backend_rpc_comm_allreduce_tensor sends another.
    if (t_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(t_dst) || nbytes / sizeof(float) != (size_t) ne) {
        LOG_ERROR("[%s] an all-reduce needs a contiguous F32 tensor whose size matches its element count, got %s with %" PRId64 " elements in %zu bytes\n",
                  __func__, ggml_type_name(t_dst->type), ne, nbytes);
        return false;
    }
    if (!state.peers.empty()) {
        return comm_allreduce_mesh(state, backend, t_dst, request.zero != 0);
    }
    if (request.zero != 0) {
        LOG_ERROR("[%s] device %u: only the mesh comm takes a zero partial\n", __func__, request.device);
        return false;
    }
    std::unique_lock<std::mutex> comm_lock(comm_mutex);
    if (state.nccl_aborted) {
        LOG_ERROR("[%s] device %u: the NCCL communicator was aborted after the client left\n", __func__, request.device);
        return false;
    }
    if (state.nccl != nullptr) {
        return state.nccl_allreduce(backend, state.nccl, t_dst);
    }
    comm_lock.unlock();
    // reduce large partials in bf16 to halve the wire bytes; small (decode-sized) ones
    // stay f32 since the extra casts and sync cost more than the bytes saved
    // a meta-backend gather (ggml_backend_meta_gather: a PAD by nothing whose op param 9 holds "GTHR") must come
    // out the same on every rank, as the logits each rank samples from do; rounded to bf16 on the wire, each rank
    // would hold its own slice exact and the others rounded, so it is reduced exactly whatever its size
    const bool   gather     = ggml_is_meta_gather(t_dst);
    const bool   wire_bf16  = !state.wire_f32 && !gather && t_dst->type == GGML_TYPE_F32 && ne >= 32768;
    const size_t wire_bytes = wire_bf16 ? (size_t) ne*2 : nbytes;
    const size_t need       = wire_bf16 ? 2*nbytes : nbytes;
    if (state.scratch_size < need) {
        state.scratch.reset(ggml_backend_alloc_buffer(backend, need));
        state.scratch_size = need;
    }
    char * scratch_base = (char *) ggml_backend_buffer_get_base(state.scratch.get());
    state.send_buf.resize(wire_bytes);
    state.recv_buf.resize(wire_bytes);

    auto new_scratch_tensor = [&](ggml_type type, size_t offset) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, type, t_dst->ne[0], t_dst->ne[1], t_dst->ne[2], t_dst->ne[3]);
        t->buffer = state.scratch.get();
        t->data   = scratch_base + offset;
        return t;
    };
    auto new_cpy_node = [&](ggml_tensor * src, ggml_tensor * dst) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, dst->type, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
        t->op     = GGML_OP_CPY;
        t->src[0] = src;
        t->src[1] = dst;
        t->buffer = dst->buffer;
        t->data   = dst->data;
        t->flags |= GGML_TENSOR_FLAG_COMPUTE;
        return t;
    };
    auto compute_nodes = [&](ggml_tensor * n0, ggml_tensor * n1) {
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 2, false);
        graph->nodes[0] = n0;
        graph->nodes[1] = n1;
        graph->n_nodes  = n1 != nullptr ? 2 : 1;
        ggml_status status = ggml_backend_graph_compute_async(backend, graph);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    };

    // wait for the pending subgraph that produced this partial
    ggml_backend_synchronize(backend);

    ggml_tensor * t_wire_send = nullptr;
    ggml_tensor * t_wire_recv = nullptr;
    if (wire_bf16) {
        t_wire_send = new_scratch_tensor(GGML_TYPE_BF16, 0);
        t_wire_recv = new_scratch_tensor(GGML_TYPE_BF16, ne*2);
        compute_nodes(new_cpy_node(t_dst, t_wire_send), nullptr);
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(t_wire_send, state.send_buf.data(), 0, wire_bytes);
    } else {
        ggml_backend_tensor_get(t_dst, state.send_buf.data(), 0, wire_bytes);
    }

    // rank 0 sends first, rank 1 receives first, so large payloads cannot deadlock
    if (state.rank == 0) {
        if (!state.peer->send_data(state.send_buf.data(), wire_bytes) || !state.peer->flush() ||
            !state.peer->recv_data(state.recv_buf.data(), wire_bytes)) {
            return false;
        }
    } else {
        if (!state.peer->recv_data(state.recv_buf.data(), wire_bytes) ||
            !state.peer->send_data(state.send_buf.data(), wire_bytes) || !state.peer->flush()) {
            return false;
        }
    }

    ggml_tensor * t_peer = new_scratch_tensor(t_dst->type, wire_bf16 ? (size_t) ne*4 : 0);
    ggml_tensor * t_cast = nullptr;
    if (wire_bf16) {
        ggml_backend_tensor_set(t_wire_recv, state.recv_buf.data(), 0, wire_bytes);
        t_cast = new_cpy_node(t_wire_recv, t_peer);
    } else {
        ggml_backend_tensor_set(t_peer, state.recv_buf.data(), 0, wire_bytes);
    }

    ggml_tensor * t_red = ggml_new_tensor_4d(ctx, t_dst->type, t_dst->ne[0], t_dst->ne[1], t_dst->ne[2], t_dst->ne[3]);
    t_red->op     = GGML_OP_ADD;
    t_red->src[0] = t_dst;
    t_red->src[1] = t_peer;
    t_red->buffer = t_dst->buffer;
    t_red->data   = t_dst->data;
    t_red->flags |= GGML_TENSOR_FLAG_COMPUTE;

    if (t_cast != nullptr) {
        compute_nodes(t_cast, t_red);
    } else {
        compute_nodes(t_red, nullptr);
    }
    return true;
}

// More than two ranks: every pair of ranks gets its own connection, so a partial reaches each peer in one hop over the
// link the two share (three Sparks cabled as a triangle have a link per pair). Rank r listens on port + r and connects
// to each lower rank j at hosts[j], port + j, naming itself first so that the listener knows which rank arrived. Each
// link negotiates its transport like the pairwise one, so a host on an RDMA link's subnet gets RDMA.
// world > 2: a rank's IPv4 links, which a lower rank sends to a rank that connects to it, so that the two can move to the
// fastest link they share: the address the client gave may route over a slower one, or over loopback identities that
// RDMA cannot use (RDMA needs the address of the cable's own port)
struct rpc_comm_link {
    uint32_t addr;  // network order
    uint32_t mask;  // network order
    uint32_t speed; // Mbit/s, 0 when not known
};

// the first word a connecting rank sends: its rank, with this bit when it connects over a link already chosen
static constexpr uint32_t RPC_COMM_CHOSEN_LINK = 0x80000000u;

// the most links a rank sends, and the most a connecting rank reads: a host with more (many VLANs or address aliases)
// sends its fastest ones
static constexpr uint32_t RPC_COMM_MAX_LINKS = 64;

static std::vector<rpc_comm_link> rpc_comm_local_links() {
    std::vector<rpc_comm_link> links;
#if !defined(_WIN32)
    struct ifaddrs * ifs = nullptr;
    if (getifaddrs(&ifs) != 0) {
        return links;
    }
    for (struct ifaddrs * it = ifs; it != nullptr; it = it->ifa_next) {
        if (it->ifa_addr == nullptr || it->ifa_netmask == nullptr || it->ifa_addr->sa_family != AF_INET ||
                (it->ifa_flags & IFF_LOOPBACK) != 0 || (it->ifa_flags & IFF_UP) == 0 || (it->ifa_flags & IFF_RUNNING) == 0) {
            continue;
        }
        rpc_comm_link link = {};
        link.addr = ((const struct sockaddr_in *) it->ifa_addr)->sin_addr.s_addr;
        link.mask = ((const struct sockaddr_in *) it->ifa_netmask)->sin_addr.s_addr;
        if (link.mask == 0xffffffffu) {
            continue; // a /32 is an identity, not a link to a peer
        }
        std::ifstream speed_file(std::string("/sys/class/net/") + it->ifa_name + "/speed");
        long speed = 0;
        if (speed_file >> speed && speed > 0) {
            link.speed = (uint32_t) speed;
        }
        links.push_back(link);
    }
    freeifaddrs(ifs);
#endif
    if (links.size() > RPC_COMM_MAX_LINKS) {
        std::stable_sort(links.begin(), links.end(),
                         [](const rpc_comm_link & a, const rpc_comm_link & b) { return a.speed > b.speed; });
        links.resize(RPC_COMM_MAX_LINKS);
    }
    return links;
}

// the peer's address on the fastest subnet both ranks are on; an address both have (an identical bridge on every
// node, such as Docker's) is no link between them
static std::string rpc_comm_best_link(const std::vector<rpc_comm_link> & ours, const std::vector<rpc_comm_link> & theirs) {
    std::string best;
#if !defined(_WIN32)
    bool found = false;
    uint32_t best_speed = 0;
    for (const auto & t : theirs) {
        for (const auto & o : ours) {
            const bool same_subnet = (t.addr & o.mask) == (o.addr & o.mask) && (t.addr & t.mask) == (o.addr & t.mask);
            if (t.addr == o.addr || !same_subnet) {
                continue;
            }
            const uint32_t speed = std::min(t.speed, o.speed);
            if (!found || speed > best_speed) {
                char text[INET_ADDRSTRLEN] = {};
                struct in_addr in = {};
                in.s_addr = t.addr;
                if (inet_ntop(AF_INET, &in, text, sizeof(text)) != nullptr) {
                    found = true;
                    best_speed = speed;
                    best = text;
                }
            }
        }
    }
#endif
    return best;
}

// Whether a mesh may send small partials to every peer before receiving any: only when every link is Linux RDMA, whose
// 24-slot receive ring takes two exchanges of a RPC_COMM_MESH_EAGER_BYTES partial without the peer reading (and whose
// reliable connection retries a send the ring cannot take yet). A TCP link buffers only its two sockets' buffers, so
// ranks all sending first would each block on a peer that is sending too.
static bool rpc_comm_mesh_eager(const std::vector<socket_ptr> & peers) {
#ifdef GGML_RPC_RDMA_APPLE
    // Apple's RDMA (transport-apple.cpp) posts 16 receive frames of a 128 KiB stride per connection and has no
    // retransmission (UC). A rank can start the next exchange while a peer has not yet read its last partial, and two
    // eager 1 MiB partials with their headers need about 20 frames, more than the peer has posted. The pair-by-pair
    // exchange never sends a peer a partial before it has read the previous one.
    GGML_UNUSED(peers);
    return false;
#else
    for (const auto & peer : peers) {
        if (peer != nullptr && strcmp(peer->transport_name(), "RDMA") != 0) {
            return false;
        }
    }
    return true;
#endif
}

// Sends this rank's partial (`nbytes` at `own`) to every peer and receives theirs into `parts`, then sums all of them
// in rank order into `sum`, so every rank holds the same bits. Each partial goes behind its rpc_comm_part_hdr, as a
// separate message: the RDMA transport delivers messages whole, so a read must take exactly what one send wrote.
// GGML_RPC_COMM_SEND_DEFER (on unless "0"; or flag:<path>, re-checked at most every 100 ms): an eager all-reduce posts
// its partial to every peer without waiting for each send to complete; over RDMA a send's completion only frees the
// connection's send buffer, so it is waited for when that buffer or the send queue is needed again, not before the
// peers' partials are read. Only a tensor split's all-reduce reaches it.
static bool rpc_comm_send_defer() {
    static const std::string mode = [] {
        const char * e = std::getenv("GGML_RPC_COMM_SEND_DEFER");
        return std::string(e != nullptr ? e : "");
    }();
    if (mode.rfind("flag:", 0) == 0) {
        static std::atomic<int64_t> next_check_us{0};
        static std::atomic<bool>    on{false};
        const int64_t now = ggml_time_us();
        if (now >= next_check_us.load(std::memory_order_relaxed)) {
            on.store(fs::exists(mode.substr(5)), std::memory_order_relaxed);
            next_check_us.store(now + 100000, std::memory_order_relaxed);
        }
        return on.load(std::memory_order_relaxed);
    }
    return mode != "0";
}

// GGML_RPC_COMM_CHUNKED (on unless "0"; or flag:<path>, on while the file exists): whether this rank wants a partial
// larger than RPC_COMM_MESH_EAGER_BYTES to go as pieces of at most that size, each sent to every peer before any is
// received, instead of pair by pair. Each pair of ranks has its own link, so the pieces travel on all of them at once
// rather than on one link at a time. A rank sends piece k+1 only after it has read piece k from every peer, so a link
// never holds more than two unread pieces: the bound the eager exchange of two consecutive partials already relies on.
// The pieces change what a partial looks like on the wire, so the ranks agree on it when the mesh forms
// (rpc_comm_mesh_agree) and the switch is read then, not per all-reduce. Only a tensor split's all-reduce reaches it.
static bool rpc_comm_mesh_chunked() {
    static const std::string mode = [] {
        const char * e = std::getenv("GGML_RPC_COMM_CHUNKED");
        return std::string(e != nullptr ? e : "");
    }();
    if (mode.rfind("flag:", 0) == 0) {
        static std::atomic<int64_t> next_check_us{0};
        static std::atomic<bool>    on{false};
        const int64_t now = ggml_time_us();
        if (now >= next_check_us.load(std::memory_order_relaxed)) {
            on.store(fs::exists(mode.substr(5)), std::memory_order_relaxed);
            next_check_us.store(now + 100000, std::memory_order_relaxed);
        }
        return on.load(std::memory_order_relaxed);
    }
    return mode != "0";
}

// GGML_RPC_COMM_SCATTER (on unless "0"): whether this rank wants a partial larger than RPC_COMM_MESH_EAGER_BYTES reduced
// by a reduce-scatter and an all-gather (rpc_comm_mesh_scatter_gather) instead of every rank receiving and summing every
// partial whole. It needs the pieces (rpc_comm_mesh_chunked), and like them it changes what goes on the wire, so the
// ranks agree on it when the mesh forms. Only a tensor split's all-reduce reaches it.
static bool rpc_comm_mesh_scatter() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_RPC_COMM_SCATTER");
        return e == nullptr || std::string(e) != "0";
    }();
    return on;
}

// The floats of an all-reduce of `ne` that rank `r` of `world` sums in a reduce-scatter: [first, first + count). Every
// rank derives the same split from the partial's size alone; each share starts on a 64-byte boundary.
static void rpc_comm_mesh_share(int64_t ne, uint32_t world, uint32_t r, int64_t & first, int64_t & count) {
    const int64_t per = ((ne + world - 1) / world + 15) / 16 * 16;
    first = std::min<int64_t>(ne, (int64_t) r * per);
    count = std::min<int64_t>(ne, first + per) - first;
}

// A reduce-scatter, then an all-gather: rank r receives every peer's floats of its own share (rpc_comm_mesh_share),
// sums them with its own in rank order, ((p0 + p1) + p2) + ..., and sends that sum to every peer, while it receives the
// sum of every other share from the rank it belongs to. Every rank ends with the same bits as when each sums every
// partial whole, in the same order, but each sends, receives and sums a share instead of the whole partial. Both phases
// go as pieces of at most RPC_COMM_MESH_EAGER_BYTES, each sent to every peer before any is received, as the chunked
// exchange does. A link then holds at most two unread pieces, as there, plus one more where the shares differ in their
// number of pieces: a rank with nothing to receive in a phase's last round sends that round's pieces and goes on to
// send the first piece of the next phase, or of the next all-reduce, before its peers have read either. That extra
// piece is the difference between two shares, under 17 x world floats, so a link holds at most 12 messages (5 for each
// full piece behind its header, 2 for the short one) of the 24 the RDMA transport keeps posted. Every piece goes behind
// the partial's rpc_comm_part_hdr, so a peer on another all-reduce, or with a partial of another size, fails at its
// first piece.
static bool rpc_comm_mesh_scatter_gather(const std::vector<socket_ptr> & peers, uint32_t rank, uint32_t world,
                                         const rpc_comm_part_hdr & hdr, const float * own,
                                         std::vector<std::vector<uint8_t>> & parts, float * sum, bool defer) {
    const int64_t ne    = (int64_t) (hdr.nbytes / sizeof(float));
    const int64_t piece = (int64_t) (RPC_COMM_MESH_EAGER_BYTES / sizeof(float));
    std::vector<int64_t> first(world), count(world);
    for (uint32_t r = 0; r < world; r++) {
        rpc_comm_mesh_share(ne, world, r, first[r], count[r]);
    }
    auto lost = [&](uint32_t j) {
        LOG_ERROR("[%s] rank %u lost rank %u during all-reduce %" PRIu64 "\n", __func__, rank, j, hdr.seq);
        return false;
    };
    auto send = [&](uint32_t j, const float * src, int64_t n) {
        return defer ? peers[j]->send_data_deferred(&hdr, sizeof(hdr)) && peers[j]->send_data_deferred(src, n * sizeof(float)) &&
                           peers[j]->flush()
                     : peers[j]->send_data(&hdr, sizeof(hdr)) && peers[j]->send_data(src, n * sizeof(float)) && peers[j]->flush();
    };
    auto recv = [&](uint32_t j, float * dst, int64_t n) {
        rpc_comm_part_hdr got;
        if (!peers[j]->recv_data(&got, sizeof(got))) {
            return lost(j);
        }
        if (got.seq != hdr.seq || got.nbytes != hdr.nbytes) {
            LOG_ERROR("[%s] rank %u expected a piece of all-reduce %" PRIu64 " of %" PRIu64 " bytes from rank %u, got one "
                      "of all-reduce %" PRIu64 " of %" PRIu64 " bytes\n", __func__, rank, hdr.seq, hdr.nbytes, j, got.seq,
                      got.nbytes);
            return false;
        }
        return peers[j]->recv_data(dst, n * sizeof(float)) || lost(j);
    };
    auto wait_sends = [&]() {
        for (uint32_t j = 0; defer && j < world; j++) {
            if (j != rank && !peers[j]->wait_sends()) {
                return lost(j);
            }
        }
        return true;
    };
    // the floats of a share at piece offset `off`
    auto piece_of = [&](uint32_t r, int64_t off) { return std::max<int64_t>(0, std::min(piece, count[r] - off)); };
    const int64_t longest = count[0];
    // reduce-scatter: each peer's floats of this rank's share into parts[peer], at the share's own offset
    for (int64_t off = 0; off < longest; off += piece) {
        for (uint32_t j = 0; j < world; j++) {
            if (j != rank && piece_of(j, off) > 0 && !send(j, own + first[j] + off, piece_of(j, off))) {
                return lost(j);
            }
        }
        for (uint32_t j = 0; j < world; j++) {
            if (j != rank && piece_of(rank, off) > 0 &&
                !recv(j, (float *) parts[j].data() + first[rank] + off, piece_of(rank, off))) {
                return false;
            }
        }
        if (!wait_sends()) {
            return false;
        }
    }
    float * mine = sum + first[rank];
    for (uint32_t j = 0; j < world; j++) {
        const float * part = (j == rank ? own : (const float *) parts[j].data()) + first[rank];
        if (j == 0) {
            memcpy(mine, part, count[rank] * sizeof(float));
            continue;
        }
        for (int64_t k = 0; k < count[rank]; k++) {
            mine[k] += part[k];
        }
    }
    // all-gather: this rank's summed share to every peer, every other share's sum from its rank into `sum`
    for (int64_t off = 0; off < longest; off += piece) {
        for (uint32_t j = 0; j < world; j++) {
            if (j != rank && piece_of(rank, off) > 0 && !send(j, mine + off, piece_of(rank, off))) {
                return lost(j);
            }
        }
        for (uint32_t j = 0; j < world; j++) {
            if (j != rank && piece_of(j, off) > 0 && !recv(j, sum + first[j] + off, piece_of(j, off))) {
                return false;
            }
        }
        if (!wait_sends()) {
            return false;
        }
    }
    return true;
}

// `eager`: every link is RDMA (rpc_comm_mesh_eager), so a partial up to RPC_COMM_MESH_EAGER_BYTES may be sent to every
// peer before any is received; `chunked`: every rank of the mesh agreed (rpc_comm_mesh_agree) to send a larger one
// piece by piece the same way; `scatter`: every rank also agreed to reduce a larger one by a reduce-scatter and an
// all-gather (rpc_comm_mesh_scatter_gather)
static bool rpc_comm_mesh_exchange(const std::vector<socket_ptr> & peers, uint32_t rank, uint32_t world, uint64_t seq,
                                   size_t nbytes, const uint8_t * own, std::vector<std::vector<uint8_t>> & parts, float * sum,
                                   bool eager, bool chunked, bool scatter) {
    const rpc_comm_part_hdr hdr = { seq, (uint64_t) nbytes };
    for (auto & part : parts) {
        if (part.size() < nbytes) {
            part.resize(nbytes);
        }
    }
    if (chunked && scatter && nbytes > RPC_COMM_MESH_EAGER_BYTES) {
        return rpc_comm_mesh_scatter_gather(peers, rank, world, hdr, (const float *) own, parts, sum, rpc_comm_send_defer());
    }
    // the header first: a peer on another all-reduce, or with a partial of another size, fails here instead of being
    // read as this partial
    auto recv_part = [&](uint32_t j) {
        rpc_comm_part_hdr got;
        if (!peers[j]->recv_data(&got, sizeof(got))) {
            return false;
        }
        if (got.seq != hdr.seq || got.nbytes != hdr.nbytes) {
            LOG_ERROR("[%s] rank %u expected all-reduce %" PRIu64 " of %" PRIu64 " bytes from rank %u, got %" PRIu64
                      " of %" PRIu64 " bytes\n", __func__, rank, hdr.seq, hdr.nbytes, j, got.seq, got.nbytes);
            return false;
        }
        return peers[j]->recv_data(parts[j].data(), nbytes);
    };
    auto send_part = [&](uint32_t j) {
        return peers[j]->send_data(&hdr, sizeof(hdr)) && peers[j]->send_data(own, nbytes) && peers[j]->flush();
    };
    auto send_part_deferred = [&](uint32_t j) {
        return peers[j]->send_data_deferred(&hdr, sizeof(hdr)) && peers[j]->send_data_deferred(own, nbytes) && peers[j]->flush();
    };
    auto lost = [&](uint32_t j) {
        LOG_ERROR("[%s] rank %u lost rank %u during all-reduce %" PRIu64 "\n", __func__, rank, j, hdr.seq);
        return false;
    };
    if (eager && nbytes <= RPC_COMM_MESH_EAGER_BYTES) {
        const bool defer = rpc_comm_send_defer();
        for (uint32_t j = 0; j < world; j++) {
            if (j != rank && !(defer ? send_part_deferred(j) : send_part(j))) {
                return lost(j);
            }
        }
        for (uint32_t j = 0; j < world; j++) {
            if (j != rank && !recv_part(j)) {
                return lost(j);
            }
        }
        // the exchange has succeeded only once every peer has this rank's partial: a deferred send that failed fails
        // this all-reduce, not a later send that may never come
        for (uint32_t j = 0; defer && j < world; j++) {
            if (j != rank && !peers[j]->wait_sends()) {
                return lost(j);
            }
        }
    } else if (chunked) {
        // piece by piece, each piece to every peer before any is received; every piece lands at its offset, so the sum
        // below reads the same partials as after a pair-by-pair exchange. Each piece's header is the whole partial's,
        // its sequence number and size, so a peer on another all-reduce or with a partial of another size fails at the
        // first piece, as it does in the other exchanges; a piece's own size follows from its offset.
        const bool defer = rpc_comm_send_defer();
        for (size_t off = 0; off < nbytes; off += RPC_COMM_MESH_EAGER_BYTES) {
            const size_t n = std::min(RPC_COMM_MESH_EAGER_BYTES, nbytes - off);
            for (uint32_t j = 0; j < world; j++) {
                if (j == rank) {
                    continue;
                }
                const bool ok = defer
                    ? peers[j]->send_data_deferred(&hdr, sizeof(hdr)) && peers[j]->send_data_deferred(own + off, n) && peers[j]->flush()
                    : peers[j]->send_data(&hdr, sizeof(hdr)) && peers[j]->send_data(own + off, n) && peers[j]->flush();
                if (!ok) {
                    return lost(j);
                }
            }
            for (uint32_t j = 0; j < world; j++) {
                if (j == rank) {
                    continue;
                }
                rpc_comm_part_hdr got;
                if (!peers[j]->recv_data(&got, sizeof(got))) {
                    return lost(j);
                }
                if (got.seq != hdr.seq || got.nbytes != hdr.nbytes) {
                    LOG_ERROR("[%s] rank %u expected a piece of all-reduce %" PRIu64 " of %" PRIu64 " bytes from rank %u, got "
                              "one of all-reduce %" PRIu64 " of %" PRIu64 " bytes\n", __func__, rank, hdr.seq, hdr.nbytes, j,
                              got.seq, got.nbytes);
                    return false;
                }
                if (!peers[j]->recv_data(parts[j].data() + off, n)) {
                    return lost(j);
                }
            }
            // as in the eager exchange: a deferred send that failed fails this all-reduce
            for (uint32_t j = 0; defer && j < world; j++) {
                if (j != rank && !peers[j]->wait_sends()) {
                    return lost(j);
                }
            }
        }
    } else {
        // pair by pair in rank order, the lower rank of each pair sending first: the unfinished pair with the lowest
        // ranks always has both of its ranks waiting on it, so the exchange cannot deadlock
        for (uint32_t j = 0; j < world; j++) {
            if (j == rank) {
                continue;
            }
            const bool ok = rank < j ? send_part(j) && recv_part(j) : recv_part(j) && send_part(j);
            if (!ok) {
                return lost(j);
            }
        }
    }
    const int64_t ne = (int64_t) (nbytes / sizeof(float));
    for (uint32_t j = 0; j < world; j++) {
        const float * part = (const float *) (j == rank ? own : parts[j].data());
        if (j == 0) {
            memcpy(sum, part, nbytes);
            continue;
        }
        for (int64_t k = 0; k < ne; k++) {
            sum[k] += part[k];
        }
    }
    return true;
}

// GGML_RPC_COMM_ASYNC (on unless "0"; or flag:<path>, on while the file exists): the backend's stream copies each
// partial to host memory, signals `ready` and waits on `done`; this thread exchanges and sums the partials and signals
// `done`, so the server thread never waits for the stream and the next subgraph is already queued behind the wait. Only
// for a backend that exports ggml_backend_cuda_comm_stage (CUDA) and whose device can wait on host memory.
// The flags are std::atomic objects in that host memory, so that the host reads and writes them the same way on every
// compiler; the stream writes and waits on them as plain 32-bit words.
typedef void * (*rpc_comm_host_alloc_t)(size_t size);
typedef void   (*rpc_comm_host_free_t)(void * ptr);
typedef bool   (*rpc_comm_can_stage_t)(ggml_backend_t backend, std::atomic<uint32_t> * ready, std::atomic<uint32_t> * done);
typedef bool   (*rpc_comm_stage_t)(ggml_backend_t backend, ggml_tensor * t, void * out, const void * in,
                                   std::atomic<uint32_t> * ready, std::atomic<uint32_t> * done, uint32_t seq);
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && std::atomic<uint32_t>::is_always_lock_free,
              "the stream writes and waits on each flag as a plain 32-bit word");

// starts the lifetime of the two flags in host memory of 2 * sizeof(std::atomic<uint32_t>) bytes, both 0
static std::atomic<uint32_t> * rpc_comm_flags_create(void * mem) {
    if (mem == nullptr) {
        return nullptr;
    }
    std::atomic<uint32_t> * flags = new (mem) std::atomic<uint32_t>(0u);
    new (static_cast<char *>(mem) + sizeof(std::atomic<uint32_t>)) std::atomic<uint32_t>(0u);
    return flags;
}

struct rpc_comm_async {
    static constexpr uint32_t RING = 256;         // all-reduces that may be queued ahead of the exchange

    rpc_comm_host_free_t host_free = nullptr;
    rpc_comm_stage_t     stage     = nullptr;
    ggml_backend_t       backend   = nullptr;
    std::atomic<uint32_t> * flags = nullptr;      // [0] ready, [1] done: host memory the stream writes and waits on
    uint8_t  * out      = nullptr;                // this rank's partial, copied out by the stream
    float    * in       = nullptr;                // the sum, copied back by the stream
    size_t     capacity = 0;
    void *   (*host_alloc)(size_t) = nullptr;

    // jobs: the server thread queues, the exchange thread takes them in order
    struct job { uint32_t flag; uint64_t seq; size_t nbytes; bool zero; };
    job                   jobs[RING] = {};
    std::atomic<uint32_t> queued{0};              // the flag of the last queued all-reduce
    std::atomic<uint32_t> processed{0};           // the flag of the last one whose `done` was signalled
    std::atomic<bool>     stop{false};
    std::atomic<bool>     broken{false};          // an exchange failed: the client must be dropped
    uint32_t              next_flag = 0;
    std::thread           thread;

    // peers and their buffers, used by the exchange thread only while jobs are pending
    const std::vector<socket_ptr> * peers = nullptr;
    std::vector<std::vector<uint8_t>> * parts = nullptr;
    uint32_t rank = 0, world = 0;
    bool     eager = false;
    bool     chunked = false;
    bool     scatter = false;
    bool     links_cut = false;                   // the exchange thread shut the links down after a failure

    ~rpc_comm_async() {
        release();
        if (host_free != nullptr) {
            host_free(flags);
            host_free(out);
            host_free(in);
        }
    }

    bool idle() const {
        return processed.load(std::memory_order_acquire) == queued.load(std::memory_order_acquire);
    }

    void start() {
        stop.store(false, std::memory_order_release);
        thread = std::thread([this] { run(); });
    }

    // Stops the exchange thread, lets every all-reduce still queued on the stream through without its sum, and waits for
    // the stream, so that nothing on it uses the host buffers any more. The comm is marked broken first: a server never
    // returns data computed after this, and drops its client instead.
    void release() {
        broken.store(true, std::memory_order_release);
        stop.store(true, std::memory_order_release);
        if (thread.joinable()) {
            // an exchange in progress may wait on a peer that never sends; cutting the connections ends it
            if (peers != nullptr) {
                for (const auto & peer : *peers) {
                    if (peer != nullptr) {
                        peer->shutdown();
                    }
                }
            }
            thread.join();
        }
        if (flags != nullptr) {
            // the thread has stopped, so nothing changes `done` again. The stream compares cyclically
            // ((int32_t) (done - flag) >= 0, CU_STREAM_WAIT_VALUE_GEQ), so the value that satisfies every wait still
            // queued is the last flag handed out: each of them is at most RING below it. A larger one, such as
            // 0xffffffff, would read as below a small flag and leave its wait, and the synchronize below, blocked.
            flags[1].store(next_flag, std::memory_order_release);
            if (backend != nullptr) {
                ggml_backend_synchronize(backend);
            }
        }
    }

    // Before the flags wrap, with the stream and the exchange drained: the thread is stopped while the counters restart,
    // since it reads them without a lock and must not see one of them reset and the other not.
    void restart_flags() {
        stop.store(true, std::memory_order_release);
        if (thread.joinable()) {
            thread.join();
        }
        flags[0].store(0u, std::memory_order_release);
        flags[1].store(0u, std::memory_order_release);
        next_flag = 0;
        queued.store(0, std::memory_order_release);
        processed.store(0, std::memory_order_release);
        start();
    }

    void run() {
        uint32_t spins = 0;
        while (!stop.load(std::memory_order_acquire)) {
            const uint32_t last = processed.load(std::memory_order_relaxed);
            if (last == queued.load(std::memory_order_acquire)) {
                // spin while all-reduces keep coming, then back off, so an idle model does not hold a core
                if (++spins > 20000) {
                    std::this_thread::sleep_for(std::chrono::microseconds(spins > 200000 ? 1000 : 20));
                }
                continue;
            }
            spins = 0;
            const job & j = jobs[(last + 1) % RING];
            // wait for the stream to copy the partial out
            while (flags[0].load(std::memory_order_acquire) < j.flag) {
                if (stop.load(std::memory_order_acquire)) {
                    return;
                }
            }
            if (j.zero) {
                // the stream copied a disabled node's garbage out; this rank's share is zero
                memset(out, 0, j.nbytes);
            }
            if (broken.load(std::memory_order_relaxed) ||
                !rpc_comm_mesh_exchange(*peers, rank, world, j.seq, j.nbytes, out, *parts, in, eager, chunked, scatter)) {
                // the stream is released either way, so it drains; what it copies back is NaN rather than an older
                // sum, and the server drops the client before it returns any result
                broken.store(true, std::memory_order_release);
                std::fill(in, in + j.nbytes / sizeof(float), std::numeric_limits<float>::quiet_NaN());
                // This rank sends no partial from now on, so a peer waiting for one of this or a later all-reduce
                // would wait forever on a link that stays open (this server drops its client only at the next read).
                // Ending every link makes the peers' exchanges fail too, as a server on the synchronous path does
                // when it drops its client and closes them.
                if (!links_cut) {
                    links_cut = true;
                    for (const auto & peer : *peers) {
                        if (peer != nullptr) {
                            peer->shutdown();
                        }
                    }
                }
            }
            flags[1].store(j.flag, std::memory_order_release);
            processed.store(j.flag, std::memory_order_release);
        }
    }
};

void rpc_comm_async_deleter::operator()(rpc_comm_async * async) const {
    delete async;
}

static bool rpc_comm_async_broken(const rpc_comm_async & async) {
    return async.broken.load(std::memory_order_acquire);
}

// on unless GGML_RPC_COMM_ASYNC is "0" (see above); only a tensor split's all-reduce reaches it
static bool rpc_comm_async_enabled() {
    static const char * env = std::getenv("GGML_RPC_COMM_ASYNC");
    if (env == nullptr) {
        return true;
    }
    if (strncmp(env, "flag:", 5) == 0) {
        return std::filesystem::exists(env + 5);
    }
    return std::atoi(env) != 0;
}

// How long one rank may take to join the mesh. The client sends every rank its COMM_INIT before it reads any reply and
// waits for all of them, so a rank that never joins (it could not bind its comm port, or its host is unreachable) must
// make the others fail their COMM_INIT within this time, instead of waiting in accept() or in a handshake forever.
static constexpr int RPC_COMM_MESH_INIT_TIMEOUT_MS = 30000;

// What a rank sends every peer once the mesh has formed: whether it wants partials over RPC_COMM_MESH_EAGER_BYTES
// exchanged in pieces, and whether it wants them reduced by a reduce-scatter and an all-gather. Shaped as a
// rpc_comm_part_hdr of sequence 0, which no all-reduce uses. A peer of a build that sends none fails the agreement once
// the mesh's deadline passes, which bounds the receive over RDMA as over TCP; a peer of a build that knows no
// RPC_COMM_MESH_AGREE_SCATTER answers its bit as something else, so a mesh of such builds fails to form instead of
// exchanging partials two ways.
static constexpr uint64_t RPC_COMM_MESH_AGREE_MAGIC   = 0x434855'4e4b0000ull; // "CHUNK" in the high bytes
static constexpr uint64_t RPC_COMM_MESH_AGREE_CHUNKS  = 1u;
static constexpr uint64_t RPC_COMM_MESH_AGREE_SCATTER = 2u;

// Whether every rank of the mesh exchanges partials over RPC_COMM_MESH_EAGER_BYTES in pieces, and whether it reduces them
// by a reduce-scatter and an all-gather: each only when every rank wants it. A rank wants the pieces when every one of
// its links is RDMA and GGML_RPC_COMM_CHUNKED allows it, and the reduce-scatter when it wants the pieces and
// GGML_RPC_COMM_SCATTER allows it. Every rank hears from every other, so all of them reach the same answer. Pair by pair
// in rank order, the lower rank sending first, as the pair-by-pair exchange does. Sets `chunked` and `scatter`; false
// when a peer does not answer in time or answers something else.
static bool rpc_comm_mesh_agree(const std::vector<socket_ptr> & peers, uint32_t rank, uint32_t world, bool want_chunks,
                                bool want_scatter, std::chrono::steady_clock::time_point deadline, bool & chunked,
                                bool & scatter) {
    const rpc_comm_part_hdr mine = { 0, RPC_COMM_MESH_AGREE_MAGIC | (want_chunks ? RPC_COMM_MESH_AGREE_CHUNKS : 0) |
                                            (want_chunks && want_scatter ? RPC_COMM_MESH_AGREE_SCATTER : 0) };
    chunked = want_chunks;
    scatter = want_chunks && want_scatter;
    for (uint32_t j = 0; j < world; j++) {
        if (j == rank) {
            continue;
        }
        rpc_comm_part_hdr theirs = {};
        peers[j]->set_recv_deadline(deadline);
        const bool sent_received = rank < j ? peers[j]->send_data(&mine, sizeof(mine)) && peers[j]->flush() &&
                                                  peers[j]->recv_data(&theirs, sizeof(theirs))
                                            : peers[j]->recv_data(&theirs, sizeof(theirs)) &&
                                                  peers[j]->send_data(&mine, sizeof(mine)) && peers[j]->flush();
        if (!sent_received || !peers[j]->clear_recv_deadline()) {
            LOG_ERROR("[%s] rank %u: rank %u did not agree on the mesh's exchange in time, so the mesh comm is not "
                      "initialized; every rank must run a build that agrees on it\n", __func__, rank, j);
            return false;
        }
        if (theirs.seq != 0 ||
                (theirs.nbytes & ~(RPC_COMM_MESH_AGREE_CHUNKS | RPC_COMM_MESH_AGREE_SCATTER)) != RPC_COMM_MESH_AGREE_MAGIC) {
            LOG_ERROR("[%s] rank %u: rank %u answered the mesh's agreement with something else, so the mesh comm is not "
                      "initialized; every rank must run a build that agrees on it\n", __func__, rank, j);
            return false;
        }
        chunked = chunked && (theirs.nbytes & RPC_COMM_MESH_AGREE_CHUNKS) != 0;
        scatter = scatter && (theirs.nbytes & RPC_COMM_MESH_AGREE_SCATTER) != 0;
    }
    return true;
}

bool rpc_server::comm_init_mesh(const rpc_msg_comm_init_req & request, comm_state & state) {
    const uint32_t rank  = request.rank;
    const uint32_t world = request.world;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(RPC_COMM_MESH_INIT_TIMEOUT_MS);
    // the milliseconds left before the deadline, at least 1 while any are
    auto left_ms = [&]() {
        const int64_t left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        return left <= 0 ? 0 : (int) std::max<int64_t>(1, left);
    };
    std::vector<socket_ptr> peers(world);
    socket_ptr srv;
    if (rank + 1 < world) {
        // every higher rank may connect at once
        srv = socket_t::create_server("0.0.0.0", (int) (request.port + rank), (int) world);
        if (srv == nullptr) {
            LOG_ERROR("[%s] rank %u failed to listen on comm port %u\n", __func__, rank, request.port + rank);
            return false;
        }
    }
    uint8_t local_caps[RPC_CONN_CAPS_SIZE] = {};
    uint8_t remote_caps[RPC_CONN_CAPS_SIZE] = {};
    const std::vector<rpc_comm_link> our_links = rpc_comm_local_links();
    for (uint32_t j = 0; j < rank; j++) {
        std::string host(request.hosts[j], strnlen(request.hosts[j], sizeof(request.hosts[j])));
        socket_ptr peer;
        // the first connection, at the host the client gave, learns the lower rank's links; when another link the two
        // share is faster, the rank connects again over it, telling the first connection it moves
        bool chosen = false;
        // the lower rank may not be listening yet, or may drop a connection before the handshake ends: the whole
        // handshake is retried for a few seconds, and a rank that reconnects replaces its first connection there
        for (int i = 0; i < 100 && peer == nullptr && left_ms() > 0; i++) {
            if (i > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            socket_ptr attempt = socket_t::connect(host.c_str(), (int) (request.port + j));
            if (attempt == nullptr) {
                continue;
            }
            // the handshake's receives end at the deadline, however slowly their data arrives: whatever answers at
            // that port may not be a rank of this mesh, or may stop answering
            attempt->set_recv_deadline(deadline);
            const uint32_t word = rank | (chosen ? RPC_COMM_CHOSEN_LINK : 0u);
            if (!attempt->send_data(&word, sizeof(word))) {
                continue;
            }
            if (!chosen) {
                uint32_t n_links = 0;
                if (!attempt->recv_data(&n_links, sizeof(n_links)) || n_links > RPC_COMM_MAX_LINKS) {
                    continue;
                }
                std::vector<rpc_comm_link> their_links(n_links);
                if (n_links > 0 && !attempt->recv_data(their_links.data(), n_links * sizeof(rpc_comm_link))) {
                    continue;
                }
                const std::string best = rpc_comm_best_link(our_links, their_links);
                const uint8_t move = !best.empty() && best != host;
                if (!attempt->send_data(&move, sizeof(move))) {
                    continue;
                }
                chosen = true;
                if (move) {
                    LOG_INFO("[%s] device %u: rank %u moves to rank %u's link at %s (given %s)\n", __func__, request.device,
                             rank, j, best.c_str(), host.c_str());
                    host = best;
                    i = 0;
                    continue;
                }
            }
            attempt->get_caps(local_caps);
            if (!attempt->send_data(local_caps, sizeof(local_caps)) || !attempt->recv_data(remote_caps, sizeof(remote_caps))) {
                LOG_DBG("[%s] rank %u: the handshake with rank %u failed, retrying\n", __func__, rank, j);
                continue;
            }
            attempt->update_caps(remote_caps);
            if (!attempt->clear_recv_deadline()) {
                continue;
            }
            peer = attempt;
        }
        if (peer == nullptr) {
            LOG_ERROR("[%s] rank %u failed to connect to rank %u at %s:%u\n", __func__, rank, j, host.c_str(),
                      request.port + j);
            return false;
        }
        LOG_INFO("[%s] device %u: rank %u reaches rank %u at %s over %s\n", __func__, request.device, rank, j,
                 host.c_str(), peer->transport_name());
        peers[j] = peer;
    }
    for (uint32_t joined = 0; joined < world - 1 - rank; ) {
        const int wait_ms = left_ms();
        socket_ptr peer = wait_ms > 0 ? srv->accept(wait_ms) : nullptr;
        if (peer == nullptr) {
            LOG_ERROR("[%s] rank %u: %u of the %u higher ranks joined within %d s, so the mesh comm is not initialized\n",
                      __func__, rank, joined, world - 1 - rank, RPC_COMM_MESH_INIT_TIMEOUT_MS / 1000);
            return false;
        }
        peer->set_recv_deadline(deadline);
        uint32_t word = 0;
        if (!peer->recv_data(&word, sizeof(word))) {
            LOG_DBG("[%s] rank %u: a connection closed before naming its rank\n", __func__, rank);
            continue;
        }
        const uint32_t peer_rank = word & ~RPC_COMM_CHOSEN_LINK;
        if (peer_rank <= rank || peer_rank >= world) {
            LOG_ERROR("[%s] rank %u refused a connection naming rank %u of %u\n", __func__, rank, peer_rank, world);
            return false;
        }
        if ((word & RPC_COMM_CHOSEN_LINK) == 0) {
            // a first connection learns our links; when the rank moves to another one, this connection is done
            const uint32_t n_links = (uint32_t) our_links.size();
            uint8_t move = 0;
            if (!peer->send_data(&n_links, sizeof(n_links)) ||
                (n_links > 0 && !peer->send_data(our_links.data(), n_links * sizeof(rpc_comm_link))) ||
                !peer->recv_data(&move, sizeof(move))) {
                LOG_DBG("[%s] rank %u: rank %u closed while learning the links\n", __func__, rank, peer_rank);
                continue;
            }
            if (move) {
                continue;
            }
        }
        if (!peer->recv_data(remote_caps, sizeof(remote_caps))) {
            LOG_DBG("[%s] rank %u: rank %u closed during the handshake\n", __func__, rank, peer_rank);
            continue;
        }
        peer->get_caps(local_caps);
        if (!peer->send_data(local_caps, sizeof(local_caps))) {
            LOG_DBG("[%s] rank %u: rank %u closed during the handshake\n", __func__, rank, peer_rank);
            continue;
        }
        peer->update_caps(remote_caps);
        if (!peer->clear_recv_deadline()) {
            continue;
        }
        LOG_INFO("[%s] device %u: rank %u accepted rank %u over %s\n", __func__, request.device, rank, peer_rank,
                 peer->transport_name());
        if (peers[peer_rank] == nullptr) {
            joined++;
        }
        peers[peer_rank] = peer;
    }
    if ((request.flags & RPC_COMM_FLAG_NCCL) != 0) {
        LOG_INFO("[%s] device %u: NCCL all-reduce takes two ranks, so %u ranks reduce through the host\n", __func__,
                 request.device, world);
    }
    state.peers    = std::move(peers);
    state.rank     = rank;
    state.world    = world;
    state.wire_f32 = true;
    state.seq      = 0;
    state.parts.assign(world, {});
    state.mesh_eager = rpc_comm_mesh_eager(state.peers);
    const bool want_chunks = state.mesh_eager && rpc_comm_mesh_chunked();
    if (!rpc_comm_mesh_agree(state.peers, rank, world, want_chunks, rpc_comm_mesh_scatter(), deadline, state.mesh_chunked,
                             state.mesh_scatter)) {
        state.peers.clear();
        return false;
    }
    LOG_INFO("[%s] device %u joined a %u-rank mesh comm as rank %u\n", __func__, request.device, world, rank);
    if (state.mesh_scatter) {
        LOG_INFO("[%s] device %u: the mesh reduces partials over %zu bytes by a reduce-scatter and an all-gather, in "
                 "pieces sent to every peer at once; GGML_RPC_COMM_SCATTER=0 on any rank sends every partial whole\n",
                 __func__, request.device, RPC_COMM_MESH_EAGER_BYTES);
    } else if (state.mesh_chunked) {
        LOG_INFO("[%s] device %u: the mesh exchanges partials over %zu bytes in pieces sent to every peer at once; "
                 "GGML_RPC_COMM_CHUNKED=0 on any rank exchanges them pair by pair\n", __func__, request.device,
                 RPC_COMM_MESH_EAGER_BYTES);
    } else if (want_chunks) {
        LOG_INFO("[%s] device %u: a rank of the mesh has a TCP link or GGML_RPC_COMM_CHUNKED=0, so partials over %zu "
                 "bytes go pair by pair\n", __func__, request.device, RPC_COMM_MESH_EAGER_BYTES);
    }
    return true;
}

// Every rank sends its partial to every peer and sums all of them in rank order, ((p0 + p1) + p2) + ..., so that the
// ranks hold the same bits afterwards: the mirrored activations each rank computes from the sum must not drift apart.
// The wire is always F32, since a partial rounded for the wire would have to be rounded on its own rank as well.
bool rpc_server::comm_allreduce_mesh(comm_state & state, ggml_backend_t backend, ggml_tensor * t_dst, bool zero) {
    const size_t  nbytes = ggml_nbytes(t_dst);
    const int64_t ne     = ggml_nelements(t_dst);
    if (t_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(t_dst) || nbytes / sizeof(float) != (size_t) ne) {
        LOG_ERROR("[%s] the mesh all-reduce needs a contiguous F32 tensor whose size matches its element count, got %s "
                  "with %" PRId64 " elements in %zu bytes\n", __func__, ggml_type_name(t_dst->type), ne, nbytes);
        return false;
    }
    if (state.async != nullptr && state.async->broken.load(std::memory_order_acquire)) {
        return false;
    }
    if (rpc_comm_async_enabled() && comm_allreduce_mesh_async(state, backend, t_dst, zero)) {
        return true;
    }
    if (state.async != nullptr && state.async->broken.load(std::memory_order_acquire)) {
        return false;
    }
    // wait for the pending subgraph that produced this partial, and for any all-reduce still being exchanged off the
    // stream, which uses the same connections
    ggml_backend_synchronize(backend);
    while (state.async != nullptr && !state.async->idle()) {
        std::this_thread::yield();
    }
    state.seq++;
    std::vector<uint8_t> & own = state.parts[state.rank];
    if (own.size() < nbytes) {
        own.resize(nbytes);
    }
    state.sum.resize((size_t) ne);
    if (zero) {
        std::fill(own.begin(), own.begin() + nbytes, 0);
    } else {
        ggml_backend_tensor_get(t_dst, own.data(), 0, nbytes);
    }
    if (!rpc_comm_mesh_exchange(state.peers, state.rank, state.world, state.seq, nbytes, own.data(), state.parts,
                                state.sum.data(), state.mesh_eager, state.mesh_chunked, state.mesh_scatter)) {
        return false;
    }
    ggml_backend_tensor_set(t_dst, state.sum.data(), 0, nbytes);
    return true;
}

// Queues the all-reduce on the backend's stream and returns at once; false when the backend cannot, leaving the
// all-reduce to the synchronous path
bool rpc_server::comm_allreduce_mesh_async(comm_state & state, ggml_backend_t backend, ggml_tensor * t_dst, bool zero) {
    if (state.async == nullptr) {
        auto host_alloc = (rpc_comm_host_alloc_t) rpc_backend_proc(backend, "ggml_backend_cuda_comm_host_alloc");
        auto host_free  = (rpc_comm_host_free_t)  rpc_backend_proc(backend, "ggml_backend_cuda_comm_host_free");
        auto can_stage  = (rpc_comm_can_stage_t)  rpc_backend_proc(backend, "ggml_backend_cuda_comm_can_stage");
        auto stage      = (rpc_comm_stage_t)      rpc_backend_proc(backend, "ggml_backend_cuda_comm_stage");
        if (host_alloc == nullptr || host_free == nullptr || can_stage == nullptr || stage == nullptr) {
            return false;
        }
        // no queued work may still run on the stream while it is probed
        ggml_backend_synchronize(backend);
        std::unique_ptr<rpc_comm_async, rpc_comm_async_deleter> async(new rpc_comm_async());
        async->host_alloc = host_alloc;
        async->host_free  = host_free;
        async->stage      = stage;
        async->backend    = backend;
        async->flags      = rpc_comm_flags_create(host_alloc(2 * sizeof(std::atomic<uint32_t>)));
        if (async->flags == nullptr || !can_stage(backend, &async->flags[0], &async->flags[1])) {
            LOG_WARN("[%s] the device cannot queue all-reduces on its stream; they wait for it instead\n", __func__);
            host_free(async->flags);
            async->flags = nullptr;
            async->host_free = nullptr;
            // kept without flags, so the device is probed once
            state.async = std::move(async);
            return false;
        }
        async->peers = &state.peers;
        async->parts = &state.parts;
        async->rank  = state.rank;
        async->world = state.world;
        async->eager = state.mesh_eager;
        async->chunked = state.mesh_chunked;
        async->scatter = state.mesh_scatter;
        async->start();
        state.async = std::move(async);
        LOG_INFO("[%s] rank %u queues its all-reduces on the device's stream\n", __func__, state.rank);
    }
    rpc_comm_async & a = *state.async;
    if (a.flags == nullptr) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(t_dst);
    // a larger partial, or a flag about to wrap: drain the stream and the exchange first
    if (nbytes > a.capacity || a.next_flag >= 0xfffffff0u) {
        ggml_backend_synchronize(backend);
        while (!a.idle()) {
            std::this_thread::yield();
        }
        if (nbytes > a.capacity) {
            a.host_free(a.out);
            a.host_free(a.in);
            const size_t capacity = std::max(nbytes, 2 * a.capacity);
            a.out = (uint8_t *) a.host_alloc(capacity);
            a.in  = (float *)   a.host_alloc(capacity);
            if (a.out == nullptr || a.in == nullptr) {
                LOG_ERROR("[%s] could not allocate %zu bytes of host memory for the all-reduce\n", __func__, capacity);
                a.broken.store(true, std::memory_order_release);
                return false;
            }
            a.capacity = capacity;
        }
        if (a.next_flag >= 0xfffffff0u) {
            a.restart_flags();
        }
    }
    // no more than RING all-reduces ahead of the exchange
    while (a.next_flag - a.processed.load(std::memory_order_acquire) >= rpc_comm_async::RING - 1) {
        std::this_thread::yield();
    }
    const uint32_t flag = ++a.next_flag;
    state.seq++;
    a.jobs[flag % rpc_comm_async::RING] = { flag, state.seq, nbytes, zero };
    if (!a.stage(backend, t_dst, a.out, a.in, &a.flags[0], &a.flags[1], flag)) {
        LOG_ERROR("[%s] could not queue all-reduce %" PRIu64 " on the device's stream\n", __func__, state.seq);
        a.broken.store(true, std::memory_order_release);
        return false;
    }
    a.queued.store(flag, std::memory_order_release);
    return true;
}

bool rpc_server::comm_free(const rpc_msg_comm_free_req & request) {
    if (request.device >= backends.size()) {
        return false;
    }
    comm_state & state = comm_states[request.device];
    // The all-reduces the client queued before COMM_FREE complete before the comm goes: the exchange thread keeps
    // running while the stream drains, so their sums land. A comm with a failed all-reduce fails COMM_FREE, which drops
    // the client, since resetting the state below would forget that this rank's results are not valid.
    if (state.async != nullptr) {
        if (state.async->flags != nullptr) {
            ggml_backend_synchronize(backends[request.device]);
            while (!state.async->idle()) {
                std::this_thread::yield();
            }
        }
        if (rpc_comm_async_broken(*state.async)) {
            LOG_ERROR("[%s] device %u: an all-reduce failed, so this rank's results are not valid; dropping the client\n",
                      __func__, request.device);
            return false;
        }
    }
    // nothing is queued any more; the exchange stops before the connections it uses close
    state.async.reset();
    if (!state.peers.empty()) {
        LOG_INFO("[%s] device %u: rank %u of the %u-rank mesh ran %" PRIu64 " all-reduces\n", __func__, request.device,
                 state.rank, state.world, state.seq);
    }
    void * nccl = nullptr;
    {
        std::lock_guard<std::mutex> lock(comm_mutex);
        nccl = state.nccl;
        state.nccl = nullptr;
    }
    if (nccl != nullptr) {
        state.nccl_free(nccl);
    }
    {
        std::lock_guard<std::mutex> lock(comm_mutex);
        comm_states[request.device] = comm_state();
    }
    return true;
}

bool rpc_server::get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    size_t free, total;
    ggml_backend_dev_t dev = ggml_backend_get_device(backends[dev_id]);
    ggml_backend_dev_memory(dev, &free, &total);
    response.free_mem = free;
    response.total_mem = total;
    LOG_DBG2("[%s] device: %u, free: %s, total: %s\n", __func__, dev_id,
             rpc_log_format_size(response.free_mem).c_str(), rpc_log_format_size(response.total_mem).c_str());
    return true;
}

void rpc_server::abort_comms() {
    // a client that disconnects without COMM_FREE still leaves no NCCL communicator behind; abort it rather than
    // destroy it, since the client may have sent a collective to this rank only, which the peer never joins
    std::lock_guard<std::mutex> lock(comm_mutex);
    for (size_t device = 0; device < comm_states.size(); device++) {
        comm_state & state = comm_states[device];
        if (state.nccl != nullptr && state.nccl_abort != nullptr) {
            state.nccl_abort(state.nccl);
            state.nccl = nullptr;
            state.nccl_aborted = true;
            LOG_INFO("[%s] device %zu: aborted the NCCL communicator the client left open\n", __func__, device);
        }
    }
}

rpc_server::~rpc_server() {
    // an all-reduce still queued on a stream copies its sum into a tensor of one of the buffers freed below: the stream
    // is released and drained first
    for (auto & state : comm_states) {
        state.async.reset();
    }
    abort_comms();
    for (auto buffer : buffers) {
        ggml_backend_buffer_free(buffer);
    }
}

template <typename T>
static bool rpc_send_rsp(const socket_ptr & sock, const T & response) {
    return send_msg(sock, &response, sizeof(response));
}

static bool rpc_send_rsp(const socket_ptr & sock, const std::vector<uint8_t> & response) {
    return send_msg(sock, response.data(), response.size());
}

// receives the request of `cmd`, runs the handler and sends the response, if the command has one
template <rpc_cmd cmd, typename handler_t>
static bool rpc_serve(const socket_ptr & sock, rpc_server & server, handler_t handler) {
    using req_t = typename rpc_msg_types<cmd>::req;
    using rsp_t = typename rpc_msg_types<cmd>::rsp;
    req_t request;
    if (!recv_msg(sock, &request, sizeof(request))) {
        return false;
    }
    if constexpr (std::is_void_v<rsp_t>) {
        return (server.*handler)(request);
    } else {
        rsp_t response = {};
        return (server.*handler)(request, response) && rpc_send_rsp(sock, response);
    }
}

static void rpc_serve_client(const std::vector<ggml_backend_t> & backends, const char * cache_dir,
                             socket_ptr sock) {
    rpc_server server(backends, cache_dir);
    uint8_t cmd;
    if (!sock->recv_data(&cmd, 1)) {
        return;
    }
    if (cmd != RPC_CMD_HELLO) {
        LOG_ERROR("Expected HELLO command, update client\n");
        return;
    }

    // Read input_size and validate protocol version
    uint64_t hello_input_size;
    if (!sock->recv_data(&hello_input_size, sizeof(hello_input_size))) {
        return;
    }

    if (hello_input_size != sizeof(rpc_msg_hello_req)) {
        LOG_ERROR("HELLO request size mismatch (%zu vs %zu) — client needs upgrade to protocol v%d.x\n",
                       (size_t)hello_input_size, sizeof(rpc_msg_hello_req), RPC_PROTO_MAJOR_VERSION);
        return;
    }

    rpc_msg_hello_req req = {};
    if (!sock->recv_data(&req, sizeof(req))) {
        return;
    }

    rpc_msg_hello_rsp rsp = {};
    server.hello(rsp);
    // Advertise server transport capabilities based on client's caps
    sock->get_caps(rsp.conn_caps);
    if (!send_msg(sock, &rsp, sizeof(rsp))) {
        return;
    }

    // Activate transport upgrade using client's caps
    sock->update_caps(req.conn_caps);
    LOG_DBG("[%s] client connected, transport: %s\n", __func__, sock->transport_name());

    // A command can leave this thread waiting on a GPU stream that never finishes: a client that dies after sending an
    // NCCL all-reduce to this rank but not to the peer leaves that collective waiting for the peer, and a later command
    // (get_tensor, free_buffer, ...) synchronizes behind it. This thread then never reads the closed connection, so a
    // watchdog waits for it to close and aborts the NCCL communicators, which ends the collective. After the close it
    // keeps aborting, so a communicator this thread finishes creating afterwards is aborted too.
    // Not covered: a COMM_FREE whose ncclCommDestroy waits behind such a collective (the communicator is no longer
    // visible to abort), a COMM_INIT only one rank received, a peer server that dies while the client lives, and a
    // client host that vanishes without closing the connection.
    struct client_watchdog {
        std::atomic<bool> done{false};
        std::thread       thread;
        ~client_watchdog() {
            done = true;
            if (thread.joinable()) {
                thread.join();
            }
        }
    } watchdog;
    if (socket_t::detects_peer_close()) {
        watchdog.thread = std::thread([&server, &sock, &watchdog] {
            bool closed = false;
            while (!watchdog.done) {
                if (!closed) {
                    closed = sock->wait_peer_closed(100);
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                if (closed) {
                    server.abort_comms();
                }
            }
        });
    }
    std::vector<uint8_t> input;
    while (true) {
        if (!sock->recv_data(&cmd, 1)) {
            break;
        }
        if (cmd >= RPC_CMD_COUNT) {
            // fail fast if the command is invalid
            LOG_ERROR("Unknown command: %d\n", cmd);
            break;
        }
        LOG_DBG2("[%s] %s\n", __func__, rpc_cmd_name((enum rpc_cmd)cmd));
        bool ok = false;
        try {
            switch (cmd) {
                case RPC_CMD_DEVICE_COUNT: {
                    const rpc_msg_device_count_rsp response = { (uint32_t) backends.size() };
                    ok = recv_msg(sock, nullptr, 0) && send_msg(sock, &response, sizeof(response));
                    break;
                }
                case RPC_CMD_SET_TENSOR: {
                    // the handler streams the data from the socket
                    uint64_t input_size;
                    ok = sock->recv_data(&input_size, sizeof(input_size)) && server.set_tensor(sock, input_size);
                    break;
                }
                case RPC_CMD_SET_TENSOR_MULTI:  ok = recv_msg(sock, input) && server.set_tensor_multi(input); break;
                case RPC_CMD_SET_TENSOR_2D:     ok = recv_msg(sock, input) && server.set_tensor_2d(input); break;
                case RPC_CMD_GRAPH_COMPUTE:     ok = recv_msg(sock, input) && server.graph_compute(input); break;
                case RPC_CMD_SUPPORTS_OP_BATCH: {
                    std::vector<uint8_t> response;
                    ok = recv_msg(sock, input) && server.supports_op_batch(input, response) && send_msg(sock, response.data(), response.size());
                    break;
                }
                case RPC_CMD_ALLOC_BUFFER:      ok = rpc_serve<RPC_CMD_ALLOC_BUFFER>     (sock, server, &rpc_server::alloc_buffer);      break;
                case RPC_CMD_GET_ALIGNMENT:     ok = rpc_serve<RPC_CMD_GET_ALIGNMENT>    (sock, server, &rpc_server::get_alignment);     break;
                case RPC_CMD_GET_MAX_SIZE:      ok = rpc_serve<RPC_CMD_GET_MAX_SIZE>     (sock, server, &rpc_server::get_max_size);      break;
                case RPC_CMD_GET_ALLOC_SIZE:    ok = rpc_serve<RPC_CMD_GET_ALLOC_SIZE>   (sock, server, &rpc_server::get_alloc_size);    break;
                case RPC_CMD_SUPPORTS_OP:       ok = rpc_serve<RPC_CMD_SUPPORTS_OP>      (sock, server, &rpc_server::supports_op);       break;
                case RPC_CMD_GET_DEVICE_MEMORY: ok = rpc_serve<RPC_CMD_GET_DEVICE_MEMORY>(sock, server, &rpc_server::get_device_memory); break;
                case RPC_CMD_BUFFER_GET_BASE:   ok = rpc_serve<RPC_CMD_BUFFER_GET_BASE>  (sock, server, &rpc_server::buffer_get_base);   break;
                case RPC_CMD_FREE_BUFFER:       ok = rpc_serve<RPC_CMD_FREE_BUFFER>      (sock, server, &rpc_server::free_buffer);       break;
                case RPC_CMD_BUFFER_CLEAR:      ok = rpc_serve<RPC_CMD_BUFFER_CLEAR>     (sock, server, &rpc_server::buffer_clear);      break;
                case RPC_CMD_INIT_TENSOR:       ok = rpc_serve<RPC_CMD_INIT_TENSOR>      (sock, server, &rpc_server::init_tensor);       break;
                case RPC_CMD_MEMSET_TENSOR:     ok = rpc_serve<RPC_CMD_MEMSET_TENSOR>    (sock, server, &rpc_server::memset_tensor);     break;
                case RPC_CMD_SET_TENSOR_HASH:   ok = rpc_serve<RPC_CMD_SET_TENSOR_HASH>  (sock, server, &rpc_server::set_tensor_hash);   break;
                case RPC_CMD_GET_TENSOR:        ok = rpc_serve<RPC_CMD_GET_TENSOR>       (sock, server, &rpc_server::get_tensor);        break;
                case RPC_CMD_GET_TENSOR_2D:     ok = rpc_serve<RPC_CMD_GET_TENSOR_2D>    (sock, server, &rpc_server::get_tensor_2d);     break;
                case RPC_CMD_COPY_TENSOR:       ok = rpc_serve<RPC_CMD_COPY_TENSOR>      (sock, server, &rpc_server::copy_tensor);       break;
                case RPC_CMD_GRAPH_RECOMPUTE:   ok = rpc_serve<RPC_CMD_GRAPH_RECOMPUTE>  (sock, server, &rpc_server::graph_recompute);   break;
                case RPC_CMD_COMM_INIT: {
                    // longer than upstream's when it carries this branch's options (recv_comm_init_req)
                    rpc_msg_comm_init_req request;
                    rpc_msg_comm_init_rsp response = {};
                    ok = recv_comm_init_req(sock, request) && server.comm_init(request, response) &&
                         send_msg(sock, &response, sizeof(response));
                    break;
                }
                case RPC_CMD_COMM_ALLREDUCE: {
                    // longer than upstream's when it carries this branch's options (recv_comm_allreduce_req)
                    rpc_msg_comm_allreduce_req request;
                    ok = recv_comm_allreduce_req(sock, request) && server.comm_allreduce(request);
                    break;
                }
                case RPC_CMD_COMM_FREE:         ok = rpc_serve<RPC_CMD_COMM_FREE>        (sock, server, &rpc_server::comm_free);         break;
                default:
                    // HELLO is only valid as the first command
                    LOG_ERROR("Unhandled command: %s\n", rpc_cmd_name((enum rpc_cmd)cmd));
                    break;
            }
        } catch (const std::bad_alloc &) {
            // allocation sizes come from the client, e.g. a large GET_TENSOR response
            LOG_ERROR("[%s] %s: out of memory\n", __func__, rpc_cmd_name((enum rpc_cmd)cmd));
            ok = false;
        }
        if (!ok) {
            return;
        }
    }
}

void ggml_backend_rpc_start_server(const char * endpoint, const char * cache_dir,
                                   size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices) {
    if (n_devices == 0 || devices == nullptr) {
        LOG_ERROR("Invalid arguments to ggml_backend_rpc_start_server\n");
        return;
    }
#ifndef _WIN32
    // NCCL 2.22+ connects a channel the first time a collective uses it, inside that ncclAllReduce, waiting for the peer
    // without a timeout. A client lost between the two ranks' first all-reduce would leave a rank waiting there with
    // comm_mutex held, where the client watchdog cannot abort it, so NCCL communicators connect while they initialize
    // instead (unless NCCL_RUNTIME_CONNECT is set). Set before any thread starts, since NCCL reads it once per process.
    setenv("NCCL_RUNTIME_CONNECT", "0", 0);
#endif
    std::vector<ggml_backend_t> backends;
    LOG_INFO("Starting RPC server v%d.%d.%d\n",
        RPC_PROTO_MAJOR_VERSION,
        RPC_PROTO_MINOR_VERSION,
        RPC_PROTO_PATCH_VERSION);
    LOG_INFO("  endpoint       : %s\n", endpoint);
    LOG_INFO("  local cache    : %s\n", cache_dir ? cache_dir : "n/a");
    LOG_INFO("Devices:\n");
    for (size_t i = 0; i < n_devices; i++) {
        auto dev = devices[i];
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        LOG_INFO("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                 total / 1024 / 1024, free / 1024 / 1024);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LOG_ERROR("Failed to create backend for device %s\n", dev->iface.get_name(dev));
            return;
        }
        backends.push_back(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(backend, n_threads);
            }
        }
    }

    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        return;
    }

#ifdef GGML_RPC_RDMA
    LOG_INFO("  transport      : TCP (RDMA auto-negotiate enabled)\n");
#else
    LOG_INFO("  transport      : TCP\n");
#endif // GGML_RPC_RDMA
    if (!rpc_transport_init()) {
        LOG_ERROR("Failed to initialize RPC transport\n");
        return;
    }
    auto server_socket = socket_t::create_server(host.c_str(), port);
    if (server_socket == nullptr) {
        LOG_ERROR("Failed to create server socket\n");
        return;
    }
    while (true) {
        auto client_socket = server_socket->accept();
        if (client_socket == nullptr) {
            LOG_ERROR("Failed to accept client connection\n");
            return;
        }
        LOG_INFO("Accepted client connection\n");
        rpc_serve_client(backends, cache_dir, client_socket);
        LOG_INFO("Client connection closed\n");
    }
    rpc_transport_shutdown();
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
}

static const char * ggml_backend_rpc_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->name.c_str();
}

static const char * ggml_backend_rpc_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_rpc_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    ggml_backend_rpc_get_device_memory(ctx->endpoint.c_str(), ctx->device, free, total);
}

static enum ggml_backend_dev_type ggml_backend_rpc_device_get_type(ggml_backend_dev_t dev) {
    // TODO: obtain value from the server
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_rpc_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rpc_device_get_name(dev);
    props->description = ggml_backend_rpc_device_get_description(dev);
    props->type        = ggml_backend_rpc_device_get_type(dev);
    ggml_backend_rpc_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_rpc_device_init(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_init(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_rpc_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_buffer_type(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(dev);
}

// ask the server about the whole graph in a single round trip, unless every node already has an answer
static void ggml_backend_rpc_device_supports_op_prefetch(ggml_backend_dev_t dev, const struct ggml_cgraph * graph) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return;
    }

    std::vector<uint64_t> keys(graph->n_nodes);
    bool all_cached = true;
    {
        std::lock_guard<std::mutex> lock(ctx->supports_op_mutex);
        for (int i = 0; i < graph->n_nodes; i++) {
            keys[i] = op_layout_key(graph->nodes[i]);
            all_cached = all_cached && ctx->supports_op_cache.count(keys[i]) > 0;
        }
    }
    if (all_cached) {
        return;
    }

    rpc_writer writer = serialize_graph(ctx->device, graph, dispatcher.get());
    std::vector<uint8_t> response(graph->n_nodes);
    dispatcher->send(RPC_CMD_SUPPORTS_OP_BATCH, writer.data(), writer.size(), nullptr, 0, response.data(), response.size());
    if (dispatcher->failed()) {
        // no answer came back: the next connection asks again
        return;
    }

    std::lock_guard<std::mutex> lock(ctx->supports_op_mutex);
    for (int i = 0; i < graph->n_nodes; i++) {
        ctx->supports_op_cache[keys[i]] = response[i] != 0;
    }
}

// cached answer if the layout was seen, else ask the server about this op
static bool ggml_backend_rpc_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (rpc_op_has_client_pointers(op)) {
        return false;
    }
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    const uint64_t key = op_layout_key(op);
    {
        std::lock_guard<std::mutex> lock(ctx->supports_op_mutex);
        auto it = ctx->supports_op_cache.find(key);
        if (it != ctx->supports_op_cache.end()) {
            return it->second;
        }
    }

    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return false;
    }
    rpc_msg_supports_op_req request = {};
    request.device = ctx->device;
    serialize_op(op, request.tensor, request.srcs, request.view_srcs, dispatcher.get());
    const bool result = dispatcher->call<RPC_CMD_SUPPORTS_OP>(request).result != 0;
    if (dispatcher->failed()) {
        // no answer came back: the next connection asks again
        return false;
    }

    std::lock_guard<std::mutex> lock(ctx->supports_op_mutex);
    ctx->supports_op_cache[key] = result;
    return result;
}

// called once per graph before scheduling; fetch everything we will need from the server
static void ggml_backend_rpc_device_graph_preprocess(ggml_backend_dev_t dev, const struct ggml_cgraph * graph) {
    ggml_backend_rpc_device_supports_op_prefetch(dev, graph);
}

static bool ggml_backend_rpc_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (!buft || buft->iface.get_name != ggml_backend_rpc_buffer_type_name) {
        return false;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    ggml_backend_rpc_device_context * dev_ctx = (ggml_backend_rpc_device_context *)dev->context;
    return buft_ctx->endpoint == dev_ctx->endpoint && buft_ctx->device == dev_ctx->device;
}

static ggml_backend_event_t ggml_backend_rpc_device_event_new(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    return dispatcher->event_new(dev);
}

static void ggml_backend_rpc_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return;
    }
    dispatcher->event_free(event);
}

static void ggml_backend_rpc_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return;
    }
    dispatcher->event_synchronize(event);
}

static const struct ggml_backend_device_i ggml_backend_rpc_device_i = {
    /* .get_name             = */ ggml_backend_rpc_device_get_name,
    /* .get_description      = */ ggml_backend_rpc_device_get_description,
    /* .get_memory           = */ ggml_backend_rpc_device_get_memory,
    /* .get_type             = */ ggml_backend_rpc_device_get_type,
    /* .get_props            = */ ggml_backend_rpc_device_get_props,
    /* .init_backend         = */ ggml_backend_rpc_device_init,
    /* .get_buffer_type      = */ ggml_backend_rpc_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_rpc_device_supports_op,
    /* .supports_buft        = */ ggml_backend_rpc_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ ggml_backend_rpc_device_event_new,
    /* .event_free           = */ ggml_backend_rpc_device_event_free,
    /* .event_synchronize    = */ ggml_backend_rpc_device_event_synchronize,
};

// backend reg interface

struct ggml_backend_rpc_reg_context {
    std::string                     name;
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_rpc_reg_get_name(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->name.c_str() : "RPC";
}

static size_t ggml_backend_rpc_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->devices.size() : 0;
}

static ggml_backend_dev_t ggml_backend_rpc_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    if (ctx == nullptr) {
        GGML_ABORT("The RPC backend does not have enumerated devices - use ggml_backend_rpc_add_server instead");
    } else {
        GGML_ASSERT(index < ctx->devices.size());
        return ctx->devices[index];
    }
}

// Pairwise allreduce between two RPC servers over a direct server-to-server connection.
// The client only sends fire-and-forget COMM_ALLREDUCE commands; the tensor data is
// exchanged between the servers and never passes through the client.
struct ggml_backend_rpc_comm_context {
    struct rank_info {
        std::string                     endpoint;
        uint32_t                        device;
        std::shared_ptr<rpc_dispatcher> dispatcher;
    };
    std::vector<rank_info> ranks;
    bool                   mesh = false; // a rank whose node is disabled can contribute zeros
};

static void ggml_backend_rpc_comm_free(void * comm_ctx_v) {
    ggml_backend_rpc_comm_context * comm_ctx = (ggml_backend_rpc_comm_context *) comm_ctx_v;
    if (comm_ctx == nullptr) {
        return;
    }
    for (const auto & rank : comm_ctx->ranks) {
        rank.dispatcher->call<RPC_CMD_COMM_FREE>({ rank.device });
        rank.dispatcher->busy_spin_release();
    }
    delete comm_ctx;
}

// rank i reaches rank j (j < i) of a mesh at mesh_hosts[i][j]: rank j's serving host, unless GGML_RPC_COMM_HOSTS names
// another as a comma-separated "i:j=host" list, e.g. the address rank j has on the link the two share
static bool rpc_comm_mesh_hosts(const std::vector<std::string> & endpoints, std::vector<std::vector<std::string>> & mesh_hosts) {
    const size_t world = endpoints.size();
    mesh_hosts.assign(world, std::vector<std::string>(world));
    for (size_t j = 0; j < world; j++) {
        std::string host;
        int port;
        if (!parse_endpoint(endpoints[j], host, port)) {
            return false;
        }
        for (size_t i = j + 1; i < world; i++) {
            mesh_hosts[i][j] = host;
        }
    }
    if (const char * env = std::getenv("GGML_RPC_COMM_HOSTS")) {
        std::string list(env);
        size_t start = 0;
        while (start < list.size()) {
            size_t end = list.find(',', start);
            if (end == std::string::npos) {
                end = list.size();
            }
            const std::string entry = list.substr(start, end - start);
            start = end + 1;
            if (entry.empty()) {
                continue;
            }
            unsigned i = 0, j = 0;
            int consumed = 0;
            if (sscanf(entry.c_str(), "%u:%u=%n", &i, &j, &consumed) != 2 || consumed == 0 || i >= world || j >= i ||
                    (size_t) consumed >= entry.size()) {
                LOG_WARN("%s: GGML_RPC_COMM_HOSTS entry '%s' is not i:j=host with j < i < %zu\n", __func__, entry.c_str(), world);
                return false;
            }
            mesh_hosts[i][j] = entry.substr((size_t) consumed);
        }
    }
    for (size_t i = 0; i < world; i++) {
        for (size_t j = 0; j < i; j++) {
            if (mesh_hosts[i][j].empty() || mesh_hosts[i][j].size() >= sizeof(rpc_msg_comm_init_req::hosts[0])) {
                return false;
            }
        }
    }
    return true;
}

static void * ggml_backend_rpc_comm_init(ggml_backend_t * backends, size_t n_backends) {
    if (n_backends < 2 || n_backends > RPC_COMM_MAX_WORLD || std::getenv("GGML_RPC_NO_COMM") != nullptr) {
        return nullptr;
    }
    std::vector<ggml_backend_rpc_comm_context::rank_info> ranks;
    ranks.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_rpc(backends[i])) {
            return nullptr;
        }
        ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *) backends[i]->context;
        // one rank per endpoint: a server processes its socket sequentially, so a second
        // COMM_INIT on the same connection would deadlock behind the first
        for (const auto & rank : ranks) {
            if (rank.endpoint == rpc_ctx->endpoint) {
                LOG_WARN("%s: multiple ranks on endpoint %s are not supported\n", __func__, rpc_ctx->endpoint.c_str());
                return nullptr;
            }
        }
        ranks.push_back({rpc_ctx->endpoint, rpc_ctx->device, rpc_ctx->dispatcher});
    }

    // TODO: simplify this logic
    // rank 1 connects to rank 0 on its serving host; endpoints must be mutually reachable
    // (e.g. do not bind the servers to 127.0.0.1 when they run on different machines)
    std::string host0;
    int port0;
    if (!parse_endpoint(ranks[0].endpoint, host0, port0)) {
        return nullptr;
    }
    const uint32_t comm_port = (uint32_t) port0 + 1000;
    // GGML_RPC_COMM_NCCL=1 / GGML_RPC_COMM_WIRE_F32=1 here, on the client, decide for both ranks
    auto env_on = [](const char * name) {
        const char * v = std::getenv(name);
        return v != nullptr && std::atoi(v) != 0;
    };
    const bool     mesh       = n_backends > 2 || env_on("GGML_RPC_COMM_MESH");
    const uint32_t comm_flags = (env_on("GGML_RPC_COMM_NCCL")     ? RPC_COMM_FLAG_NCCL     : 0u) |
                                (env_on("GGML_RPC_COMM_WIRE_F32") ? RPC_COMM_FLAG_WIRE_F32 : 0u) |
                                (mesh                             ? RPC_COMM_FLAG_MESH     : 0u);
    // rank 1 reaches rank 0 at this address instead, e.g. rank 0 on the link the two share
    if (const char * comm_host = std::getenv("GGML_RPC_COMM_HOST")) {
        host0 = comm_host;
    }
    if (host0.size() >= 64) {
        return nullptr;
    }
    std::vector<std::vector<std::string>> mesh_hosts;
    if (mesh) {
        std::vector<std::string> endpoints;
        for (const auto & rank : ranks) {
            endpoints.push_back(rank.endpoint);
        }
        if (!rpc_comm_mesh_hosts(endpoints, mesh_hosts)) {
            return nullptr;
        }
    }

    for (const auto & rank : ranks) {
        rank.dispatcher->busy_spin_acquire();
    }

    // Send all init requests before reading any response: rank 0 blocks in accept
    // until rank 1 has connected.
    std::vector<rpc_msg_comm_init_rsp> responses(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        auto request = std::make_shared<rpc_msg_comm_init_req>();
        request->device = ranks[i].device;
        request->rank   = (uint32_t) i;
        request->world  = (uint32_t) n_backends;
        request->port   = comm_port;
        request->flags  = comm_flags;
        if (i > 0) {
            memcpy(request->host, host0.c_str(), host0.size());
        }
        for (size_t j = 0; mesh && j < i; j++) {
            memcpy(request->hosts[j], mesh_hosts[i][j].c_str(), mesh_hosts[i][j].size());
        }
        // with no flag set this is upstream's COMM_INIT, which a server without the flags also reads; two ranks never
        // send the mesh hosts, so a server without the mesh still reads a pairwise request with flags
        const size_t request_size = mesh ? sizeof(*request) :
                                    comm_flags != 0 ? RPC_COMM_INIT_REQ_SIZE_PAIR : RPC_COMM_INIT_REQ_SIZE_NO_FLAGS;
        ranks[i].dispatcher->send_async(RPC_CMD_COMM_INIT, request, request_size, &responses[i], sizeof(responses[i]));
    }
    for (size_t i = 0; i < n_backends; i++) {
        ranks[i].dispatcher->synchronize();
    }
    bool ok = true;
    for (size_t i = 0; i < n_backends; i++) {
        if (!responses[i].ok) {
            LOG_WARN("%s: rank %zu (%s) failed to initialize\n", __func__, i, ranks[i].endpoint.c_str());
            ok = false;
        }
    }
    if (!ok) {
        // A rank that initialized keeps its links until a COMM_FREE, and would answer the next COMM_INIT on this
        // connection as already initialized without listening again, so a retry could never form the comm (in a mesh,
        // rank 0 joins every other rank even when two of them cannot reach each other). Every rank that initialized
        // frees its part now.
        for (size_t i = 0; i < n_backends; i++) {
            if (responses[i].ok) {
                auto request = std::make_shared<rpc_msg_comm_free_req>();
                request->device = ranks[i].device;
                ranks[i].dispatcher->send(RPC_CMD_COMM_FREE, request, sizeof(*request), nullptr, 0, nullptr, 0);
            }
        }
        for (const auto & rank : ranks) {
            rank.dispatcher->busy_spin_release();
        }
        return nullptr;
    }
    if (!mesh) {
        LOG_INFO("%s: pairwise communicator initialized (%s <-> %s)\n", __func__,
                 ranks[0].endpoint.c_str(), ranks[1].endpoint.c_str());
    } else {
        LOG_INFO("%s: %zu-rank mesh communicator initialized\n", __func__, n_backends);
    }
    return new ggml_backend_rpc_comm_context{std::move(ranks), mesh};
}

static bool ggml_backend_rpc_comm_allreduce_tensor(void * comm_ctx_v, ggml_tensor ** tensors) {
    ggml_backend_rpc_comm_context * comm_ctx = (ggml_backend_rpc_comm_context *) comm_ctx_v;
    if (comm_ctx == nullptr) {
        return false;
    }
    const size_t n_ranks = comm_ctx->ranks.size();
    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne == 0) {
        return true;
    }
    for (size_t i = 0; i < n_ranks; i++) {
        if (tensors[i] == nullptr || tensors[i]->type != GGML_TYPE_F32 || ggml_nelements(tensors[i]) != ne ||
                !ggml_is_contiguously_allocated(tensors[i]) ||
                tensors[i]->buffer == nullptr || !ggml_backend_buffer_is_rpc(tensors[i]->buffer)) {
            return false;
        }
        // a rank with a disabled node (an empty share of the work, as when a layer has fewer KV heads than there are
        // ranks) has garbage in its partial and must contribute zeros: the mesh does that, the pairwise comm cannot,
        // so it leaves the reduction to the fallback, which copies every partial through this process
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 && !comm_ctx->mesh) {
            return false;
        }
    }
    for (size_t i = 0; i < n_ranks; i++) {
        auto request = std::make_shared<rpc_msg_comm_allreduce_req>();
        request->device = comm_ctx->ranks[i].device;
        request->tensor = serialize_tensor(tensors[i]);
        request->zero   = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ? 1 : 0;
        // only a zero partial, which only the mesh sends, needs the field; every other request keeps upstream's size
        const size_t request_size = request->zero != 0 ? sizeof(*request) : RPC_COMM_ALLREDUCE_REQ_SIZE_NO_ZERO;
        comm_ctx->ranks[i].dispatcher->send_async(RPC_CMD_COMM_ALLREDUCE, request, request_size);
    }
    return true;
}

static void * ggml_backend_rpc_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "ggml_backend_rpc_add_server") == 0) {
        return (void *)ggml_backend_rpc_add_server;
    }
    if (std::strcmp(name, "ggml_backend_rpc_start_server") == 0) {
        return (void *)ggml_backend_rpc_start_server;
    }
    if (std::strcmp(name, "ggml_backend_dev_graph_preprocess") == 0) {
        return (void *)ggml_backend_rpc_device_graph_preprocess;
    }
    if (std::strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_rpc_comm_init;
    }
    if (std::strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_rpc_comm_free;
    }
    if (std::strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_rpc_comm_allreduce_tensor;
    }
    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_rpc_reg_i = {
    /* .get_name         = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device       = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_reg(void) {
    static struct ggml_backend_reg ggml_backend_rpc_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_rpc_reg;
}

static uint32_t ggml_backend_rpc_get_device_count(const char * endpoint) {
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        return 0;
    }
    rpc_msg_device_count_rsp response = {};
    dispatcher->send(RPC_CMD_DEVICE_COUNT, nullptr, 0, nullptr, 0, &response, sizeof(response));
    return response.device_count;
}

static const ggml_backend_reg_i ggml_backend_rpc_reg_interface = {
    /* .get_name          = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count  = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device        = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint) {
    static std::unordered_map<std::string, ggml_backend_reg_t> reg_map;
    static std::mutex mutex;
    static uint32_t dev_id = 0;
    std::lock_guard<std::mutex> lock(mutex);
    if (reg_map.find(endpoint) != reg_map.end()) {
        LOG_DBG3("[%s] endpoint %s already registered\n", __func__, endpoint);
        return reg_map[endpoint];
    }
    uint32_t dev_count = ggml_backend_rpc_get_device_count(endpoint);
    LOG_DBG2("[%s] endpoint: %s, device count: %u\n", __func__, endpoint, dev_count);
    if (dev_count == 0) {
        return nullptr;
    }
    ggml_backend_rpc_reg_context * ctx = new ggml_backend_rpc_reg_context;
    ctx->name = "RPC[" + std::string(endpoint) + "]";
    for (uint32_t ind = 0; ind < dev_count; ind++) {
        std::string dev_name = "RPC" + std::to_string(dev_id);
        std::string dev_desc = std::string(endpoint);
        ggml_backend_rpc_device_context * dev_ctx = new ggml_backend_rpc_device_context {
            /* .endpoint          = */ endpoint,
            /* .device            = */ ind,
            /* .name              = */ dev_name,
            /* .description       = */ dev_desc,
            /* .supports_op_mutex = */ {},
            /* .supports_op_cache = */ {},
        };

        ggml_backend_dev_t dev = new ggml_backend_device {
            /* .iface   = */ ggml_backend_rpc_device_i,
            /* .reg     = */ ggml_backend_rpc_reg(),
            /* .context = */ dev_ctx,
        };
        ctx->devices.push_back(dev);
        dev_id++;
    }
    ggml_backend_reg_t reg = new ggml_backend_reg {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_interface,
        /* .context     = */ ctx
    };
    reg_map[endpoint] = reg;
    return reg;
}


GGML_BACKEND_DL_IMPL(ggml_backend_rpc_reg)
