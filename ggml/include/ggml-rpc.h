#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// Ops are sent by number, and the handshake compares only the major (and the minor against the client's), never the
// patch, so peers that differ in their ops or commands must differ in the major to refuse each other at connect rather
// than run each other's ops as others. This branch's ops (GGML_OP_ARGMAX_PART, GGML_OP_ARGMAX_MERGE) and commands differ
// from upstream's, so its major is upstream's plus 100 or more, and never equals one upstream sends. It also goes up
// whenever this branch's op or command numbers move: 110 at v1.0.0, 111 since b12600, where upstream's GGML_OP_SLEEP
// moved GGML_OP_ARGMAX_PART and GGML_OP_ARGMAX_MERGE up by one, 112 since v1.1.0, where upstream's
// GGML_OP_SIGMOID_BACK moved them up by one again, and 114 since b13358, where upstream's major went from 10 to 12 and
// its SUPPORTS_OP_BATCH and SUPPORTS_OP commands moved RPC_CMD_SET_TENSOR_MULTI up by two.
#define RPC_PROTO_MAJOR_VERSION    114
#define RPC_PROTO_MINOR_VERSION    0
#define RPC_PROTO_PATCH_VERSION    0

#ifdef  __cplusplus
static_assert(GGML_OP_COUNT == 103, "GGML_OP_COUNT has changed - update RPC_PROTO_MAJOR_VERSION (the handshake ignores the patch)");
#endif

#define GGML_RPC_MAX_SERVERS       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device);

GGML_BACKEND_API bool ggml_backend_is_rpc(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

GGML_BACKEND_API void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

// Whether this process's connection to the RPC server at endpoint failed: the server stopped, the connection broke, or
// the server answered with something other than the reply. The backends and buffers on it fail their work from then on
// (ggml_backend_get_status), and so does every new one, until none is left and the next one connects again. False while
// the connection works, or when the process holds none.
GGML_BACKEND_API bool ggml_backend_rpc_connection_failed(const char * endpoint);

GGML_BACKEND_API void ggml_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        ggml_backend_dev_t * devices);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_reg(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);

#ifdef  __cplusplus
}
#endif
