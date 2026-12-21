#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

// T: type of the experts and of dst (float or nv_bfloat16)
//
// The result is the one the MUL, VIEW and ADD nodes this replaces compute, bit for bit: each product and each partial
// sum is rounded to T as those nodes store it, the experts are summed in the same order, and no product is contracted
// into a fused multiply-add, which -use_fast_math would otherwise do. Whether the fusion applies depends on its
// memory-range check, which can pass for one allocation of a graph and fail for another (as when a graph is rebuilt
// instead of reused, or allocated by another process over RPC), so a result that depended on it would change with
// the allocation.
template <typename T>
static __device__ __forceinline__ float moe_weighted_reduction_round(const float x) {
    return ggml_cuda_cast<float>(ggml_cuda_cast<T>(x));
}

template <typename T>
static __device__ __forceinline__ float moe_weighted_reduction_product(const T expert, const float * expert_scale,
                                                                        const float weight, const uint64_t row) {
    float product = ggml_cuda_cast<float>(expert);
    if (expert_scale != nullptr) {
        product = moe_weighted_reduction_round<T>(__fmul_rn(product, expert_scale[row]));
    }
    return moe_weighted_reduction_round<T>(__fmul_rn(product, weight));
}

template <typename T>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row = (uint64_t) token * n_expert_used;
    float sum = moe_weighted_reduction_product<T>(experts[first_row * n_embd + col], expert_scale, weights[first_row], first_row);

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row = first_row + expert;
        sum = moe_weighted_reduction_round<T>(
            __fadd_rn(sum, moe_weighted_reduction_product<T>(experts[row * n_embd + col], expert_scale, weights[row], row)));
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
