// conv_tiled.hip - v2
// Conv2d with shared memory tiling
// Fix: correctly load input tile with all threads

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define TILE_H 4
#define TILE_W 4
#define TILE_C 4
#define INP_TH 6  // input tile height (TILE_H*stride + R - 1, for stride=1, R=3)
#define INP_TW 6  // input tile width

// Each block: one output channel, TILE_HxTILE_W output positions
// Threads: TILE_W x TILE_H (one per output element)
__global__ void conv_tiled(
    const float* __restrict__ inp,
    const float* __restrict__ w,
    float* __restrict__ out,
    int N, int C, int H, int W,
    int K, int R, int S,
    int pad, int stride
) {
    int OH = (H + 2 * pad - R) / stride + 1;
    int OW = (W + 2 * pad - S) / stride + 1;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int bk = blockIdx.z;

    int tx = threadIdx.x;  // 0..TILE_W-1
    int ty = threadIdx.y;  // 0..TILE_H-1

    // Shared memory (compile-time constants for __shared__)
    __shared__ float inp_tile[TILE_C][INP_TH][INP_TW];
    __shared__ float w_tile[TILE_C][3][3];

    float sum = 0.0f;

    // Iterate over input channels in tiles of TILE_C
    for (int c_base = 0; c_base < C; c_base += TILE_C) {
        int c_remain = C - c_base;
        int c_tile = (c_remain < TILE_C) ? c_remain : TILE_C;

        // --- Load input tile for this channel tile ---
        int inp_total = INP_TH * INP_TW;
        for (int c = 0; c < c_tile; c++) {
            for (int i = threadIdx.y * TILE_W + threadIdx.x; i < inp_total; i += TILE_W * TILE_H) {
                int ti = i / INP_TW;
                int tj = i % INP_TW;
                int gi = by * TILE_H * stride - pad + ti;
                int gj = bx * TILE_W * stride - pad + tj;
                if (gi >= 0 && gi < H && gj >= 0 && gj < W)
                    inp_tile[c][ti][tj] = inp[((0 * C + (c_base + c)) * H + gi) * W + gj];
                else
                    inp_tile[c][ti][tj] = 0.0f;
            }
        }

        // --- Load weight tile ---
        int w_total = c_tile * 9;
        for (int i = threadIdx.y * TILE_W + threadIdx.x; i < w_total; i += TILE_W * TILE_H) {
            int c = i / 9;
            int rs = i % 9;
            int r = rs / 3;
            int s = rs % 3;
            w_tile[c][r][s] = w[((bk * C + (c_base + c)) * 3 + r) * 3 + s];
        }
        __syncthreads();

        // --- Compute partial sum ---
        int ow = bx * TILE_W + tx;
        int oh = by * TILE_H + ty;

        if (ow < OW && oh < OH) {
            for (int c = 0; c < c_tile; c++) {
                for (int r = 0; r < 3; r++) {
                    for (int s = 0; s < 3; s++) {
                        sum += inp_tile[c][ty + r][tx + s] * w_tile[c][r][s];
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write result
    if (blockIdx.z < K) {
        int ow = bx * TILE_W + tx;
        int oh = by * TILE_H + ty;
        if (ow < OW && oh < OH)
            out[((0 * K + blockIdx.z) * OH + oh) * OW + ow] = sum;
    }
}

int main() {
    printf("Conv2D HIP Kernel - Tiled v2\n");
    printf("=============================\n");

    int N = 1, C = 32, H = 128, W = 128;
    int K = 64, R = 3, S = 3;
    int pad = 1, stride = 1;
    int OH = (H + 2 * pad - R) / stride + 1;
    int OW = (W + 2 * pad - S) / stride + 1;

    printf("Input : %dx%dx%dx%d\n", N, C, H, W);
    printf("Weight: %dx%dx%dx%d\n", K, C, R, S);
    printf("Output: %dx%dx%dx%d\n", N, K, OH, OW);

    int in_size  = N * C * H * W;
    int w_size   = K * C * R * S;
    int out_size = N * K * OH * OW;

    float *h_inp = (float*)malloc(in_size * sizeof(float));
    float *h_w   = (float*)malloc(w_size * sizeof(float));
    float *h_out = (float*)calloc(out_size, sizeof(float));

    for (int i = 0; i < in_size; i++) h_inp[i] = (float)(rand() % 1000) / 1000.0f;
    for (int i = 0; i < w_size;  i++) h_w[i]   = (float)(rand() % 1000) / 1000.0f;

    float *d_inp, *d_w, *d_out;
    hipMalloc(&d_inp, in_size * sizeof(float));
    hipMalloc(&d_w,   w_size * sizeof(float));
    hipMalloc(&d_out, out_size * sizeof(float));

    hipMemcpy(d_inp, h_inp, in_size * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_w,   h_w,   w_size * sizeof(float),   hipMemcpyHostToDevice);

    dim3 block(TILE_W, TILE_H);
    dim3 grid((OW + TILE_W - 1) / TILE_W,
              (OH + TILE_H - 1) / TILE_H,
              K);
    printf("Grid: %dx%dx%d, Block: %dx%d\n", grid.x, grid.y, grid.z, block.x, block.y);

    // Warmup
    conv_tiled<<<grid, block>>>(d_inp, d_w, d_out, N, C, H, W, K, R, S, pad, stride);
    hipDeviceSynchronize();

    const int ITERS = 100;
    hipEvent_t start, stop;
    hipEventCreate(&start);
    hipEventCreate(&stop);

    hipEventRecord(start);
    for (int i = 0; i < ITERS; i++)
        conv_tiled<<<grid, block>>>(d_inp, d_w, d_out, N, C, H, W, K, R, S, pad, stride);
    hipEventRecord(stop);
    hipEventSynchronize(stop);

    float ms_total;
    hipEventElapsedTime(&ms_total, start, stop);
    float avg_ms = ms_total / ITERS;

    hipMemcpy(h_out, d_out, out_size * sizeof(float), hipMemcpyDeviceToHost);

    printf("\nPerformance:\n");
    printf("  Avg time: %.3f ms\n", avg_ms);
    double ops = 2.0 * N * K * OH * OW * C * R * S;
    printf("  GFLOPS:  %.2f\n", ops / (avg_ms * 1e6));

    // Save
    FILE* f = fopen("/tmp/conv_tiled_data.bin", "wb");
    int header[9] = {N, C, H, W, K, R, S, pad, stride};
    fwrite(header, sizeof(int), 9, f);
    fwrite(h_inp, sizeof(float), in_size, f);
    fwrite(h_w, sizeof(float), w_size, f);
    fwrite(h_out, sizeof(float), out_size, f);
    fclose(f);

    printf("Output [0,0,:4,:4]:\n");
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++)
            printf("%8.4f ", h_out[i * OW + j]);
        printf("\n");
    }
    printf("\nVerify: python3 verify_any.py /tmp/conv_tiled_data.bin\n");

    hipFree(d_inp); hipFree(d_w); hipFree(d_out);
    free(h_inp); free(h_w); free(h_out);
    hipEventDestroy(start);
    hipEventDestroy(stop);
    return 0;
}
