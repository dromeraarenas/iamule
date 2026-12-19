// NVFP4 x Q8_1 matrix-vector product (one activation column).
//
// Same signature and launch geometry as `mul_mat_vec_q8_0_q8_1_cuda1` of
// candle-kernels: one block of 32x4 threads per output row. Self-contained on
// purpose: candle-kernels is not vendored, so this file is compiled to
// `nvfp4.ptx` by hand (`nvcc --ptx -O3 -arch=compute_75`) and loaded with
// `get_or_load_custom_func`.
//
// Block layouts (ggml):
//   block_nvfp4: 64 values = 4 sub-blocks of 16, one UE4M3 scale per sub-block
//                (stored as half the real scale) and 32 bytes of E2M1 nibbles.
//                Inside a sub-block, byte j holds value j (low nibble) and
//                value 8 + j (high nibble).
//   block_q8_1:  half2 ds (ds.x = delta) followed by 32 int8 quants.
#include <cuda_fp16.h>
#include <stdint.h>

#define WARP_SIZE 32
#define NWARPS 4
#define QK_NVFP4 64
#define QK_NVFP4_SUB 16
#define QK8_1 32

typedef struct {
    uint8_t d[QK_NVFP4 / QK_NVFP4_SUB];
    uint8_t qs[QK_NVFP4 / 2];
} block_nvfp4;

typedef struct {
    half2 ds;
    int8_t qs[QK8_1];
} block_q8_1;

// E2M1 magnitudes doubled (the scale carries the other half).
__constant__ int8_t kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static __device__ __forceinline__ float ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = exp == 0 ? ldexpf((float)man, -9) : ldexpf(1.0f + (float)man / 8.0f, exp - 7);
    return raw * 0.5f;
}

static __device__ __forceinline__ int load_int(const void *p, int i) {
    return ((const int *)p)[i];
}

// Four nibbles (one per byte of `q`, shifted by `shift`) mapped through the
// table and packed back into four int8 lanes.
static __device__ __forceinline__ int lookup4(int q, int shift) {
    const uint32_t u = (uint32_t)q >> shift;
    return (int)((uint32_t)(uint8_t)kvalues_fp4[u & 0xF] |
                 ((uint32_t)(uint8_t)kvalues_fp4[(u >> 8) & 0xF] << 8) |
                 ((uint32_t)(uint8_t)kvalues_fp4[(u >> 16) & 0xF] << 16) |
                 ((uint32_t)(uint8_t)kvalues_fp4[(u >> 24) & 0xF] << 24));
}

// Dot product of one weight row with one quantized activation column, by a
// block of NWARPS warps. The result is only valid in thread 0 of the block.
static __device__ float row_dot(const block_nvfp4 *x, const block_q8_1 *y, const int ncols_x) {
    const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int units_per_row = ncols_x / QK_NVFP4_SUB;

    float sum = 0.0f;
    // One unit = one sub-block of 16 weights (two ints of nibbles).
    for (int u = tid; u < units_per_row; u += WARP_SIZE * NWARPS) {
        const block_nvfp4 *bx = x + (u >> 2);
        const int s = u & 3;
        const int q0 = load_int(bx->qs, 2 * s);
        const int q1 = load_int(bx->qs, 2 * s + 1);
        const block_q8_1 *by = y + (u >> 1);
        const int i8 = (u & 1) * 4;
        int sumi = __dp4a(lookup4(q0, 0), load_int(by->qs, i8 + 0), 0);
        sumi = __dp4a(lookup4(q1, 0), load_int(by->qs, i8 + 1), sumi);
        sumi = __dp4a(lookup4(q0, 4), load_int(by->qs, i8 + 2), sumi);
        sumi = __dp4a(lookup4(q1, 4), load_int(by->qs, i8 + 3), sumi);
        sum += ue4m3_to_fp32(bx->d[s]) * __low2float(by->ds) * (float)sumi;
    }

    __shared__ float partial[NWARPS];
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, off);
    }
    if (threadIdx.x == 0) {
        partial[threadIdx.y] = sum;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < NWARPS; w++) {
        total += partial[w];
    }
    return total;
}

extern "C" __global__ void mul_mat_vec_nvfp4_q8_1_cuda1(
    const void *vx, const void *vy, float *dst,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst) {
    const int row = blockIdx.x;
    const block_nvfp4 *x = (const block_nvfp4 *)vx + (size_t)row * (ncols_x / QK_NVFP4);
    const float total = row_dot(x, (const block_q8_1 *)vy, ncols_x);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        dst[row] = total;
    }
}

// The experts a token routes to, in one launch: task `t` multiplies expert
// `indices[t]` of `all_weights` ([experts, n, k]) with its input column
// (`all_inputs`, quantized rows of `k_padded` values; a single shared row when
// `input_dim1` is 1). Same arguments as candle-kernels' `indexed_moe_forward_*`.
extern "C" __global__ void indexed_moe_forward_nvfp4_q8_1(
    const void *__restrict__ all_weights,
    const void *__restrict__ all_inputs,
    const unsigned int *__restrict__ indices,
    float *__restrict__ all_outputs,
    const int n, const int k, const int batch, const int topk,
    const int k_padded, const int input_dim1) {
    const int task = blockIdx.y * gridDim.z + blockIdx.z;
    const int input_idx = input_dim1 == 1 ? blockIdx.y : task;
    const int row = blockIdx.x;
    const size_t expert = indices[task];
    const block_nvfp4 *x =
        (const block_nvfp4 *)all_weights + (expert * n + row) * (size_t)(k / QK_NVFP4);
    const block_q8_1 *y = (const block_q8_1 *)all_inputs + (size_t)input_idx * (k_padded / QK8_1);
    const float total = row_dot(x, y, k);
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        all_outputs[(size_t)task * n + row] = total;
    }
}
