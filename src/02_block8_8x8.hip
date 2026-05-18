// conv_v3_block8.hip
// Step 1: 增大 tile 为 8x8 → 64线程/block（填满一个 wavefront）

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>

// Tile size: 8x8 output points per block (64 threads = 1 wavefront)
#define TILE_H 8
#define TILE_W 8
#define TILE_C 4
// For stride=1, R=3: input tile = (8+3-1) x (8+3-1) = 10 x 10
#define INP_TH (TILE_H + 3 - 1)
#define INP_TW (TILE_W + 3 - 1)

__global__ void conv_v3(
    const float* __restrict__ inp,
    const float* __restrict__ w,
    float* __restrict__ out,
    int C, int H, int W,
    int K,
    int pad, int stride
) {
    int OH = (H + 2 * pad - 3) / stride + 1;
    int OW = (W + 2 * pad - 3) / stride + 1;

    int bx = blockIdx.x, by = blockIdx.y, bk = blockIdx.z;
    int tx = threadIdx.x, ty = threadIdx.y;

    __shared__ float inp_tile[TILE_C][INP_TH][INP_TW];  // 4*10*10 = 400 floats
    __shared__ float w_tile[TILE_C][3][3];               // 4*3*3 = 36 floats

    int ow = bx * TILE_W + tx;
    int oh = by * TILE_H + ty;
    float sum = 0.0f;

    for (int c_base = 0; c_base < C; c_base += TILE_C) {
        int c_remain = C - c_base;
        int c_tile = (c_remain < TILE_C) ? c_remain : TILE_C;

        // --- Load input tile ---
        // 64 threads load 10*10=100 elements → each thread loads ~2 elements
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

        // --- Load weights ---
        int w_total = c_tile * 9;
        for (int i = threadIdx.y * TILE_W + threadIdx.x; i < w_total; i += TILE_W * TILE_H) {
            int c = i / 9;
            int rs = i % 9;
            int r = rs / 3;
            int s = rs % 3;
            w_tile[c][r][s] = w[((bk * C + (c_base + c)) * 3 + r) * 3 + s];
        }
        __syncthreads();

        // --- Compute ---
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

    if (bk < K && ow < OW && oh < OH)
        out[((0 * K + bk) * OH + oh) * OW + ow] = sum;
}

int main() {
    printf("Conv2D - Step 1: Block=8x8 (full wavefront)\n");
    printf("============================================\n");

    int N = 1, C = 32, H = 128, W = 128;
    int K = 64, pad = 1, stride = 1;
    int OH = (H + 2 * pad - 3) / stride + 1;
    int OW = (W + 2 * pad - 3) / stride + 1;

    printf("Input : %dx%dx%dx%d\n", N, C, H, W);
    printf("Block : %dx%d = %d threads\n", TILE_W, TILE_H, TILE_W * TILE_H);

    int in_size  = N * C * H * W;
    int w_size   = K * C * 3 * 3;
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
              (OH + TILE_H - 1) / TILE_H, K);

    // Warmup
    conv_v3<<<grid, block>>>(d_inp, d_w, d_out, C, H, W, K, pad, stride);
    hipDeviceSynchronize();

    const int ITERS = 100;
    hipEvent_t start, stop;
    hipEventCreate(&start); hipEventCreate(&stop);
    hipEventRecord(start);
    for (int i = 0; i < ITERS; i++)
        conv_v3<<<grid, block>>>(d_inp, d_w, d_out, C, H, W, K, pad, stride);
    hipEventRecord(stop);
    hipEventSynchronize(stop);

    float ms_total;
    hipEventElapsedTime(&ms_total, start, stop);
    float avg_ms = ms_total / ITERS;

    hipMemcpy(h_out, d_out, out_size * sizeof(float), hipMemcpyDeviceToHost);

    printf("\nPerformance:\n");
    printf("  Avg time: %.3f ms\n", avg_ms);
    double ops = 2.0 * N * K * OH * OW * C * 3 * 3;
    printf("  GFLOPS:  %.2f\n", ops / (avg_ms * 1e6));

    // Save for verification
    FILE* f = fopen("/tmp/conv_v3_data.bin", "wb");
    int header[9] = {N, C, H, W, K, 3, 3, pad, stride};
    fwrite(header, sizeof(int), 9, f);
    fwrite(h_inp, sizeof(float), in_size, f);
    fwrite(h_w, sizeof(float), w_size, f);
    fwrite(h_out, sizeof(float), out_size, f);
    fclose(f);

    hipFree(d_inp); hipFree(d_w); hipFree(d_out);
    free(h_inp); free(h_w); free(h_out);
    hipEventDestroy(start); hipEventDestroy(stop);

    printf("Data saved. Verify: python3 verify_any.py /tmp/conv_v3_data.bin\n");
    return 0;
}
