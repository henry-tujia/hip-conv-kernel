// conv_basic.hip
// A minimal FP32 Conv2d HIP kernel from scratch

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>

// Each thread computes one output element
__global__ void conv_naive(
    const float* __restrict__ inp,
    const float* __restrict__ w,
    float* __restrict__ out,
    int N, int C, int H, int W,
    int K, int R, int S,
    int pad, int stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int OH = (H + 2 * pad - R) / stride + 1;
    int OW = (W + 2 * pad - S) / stride + 1;
    int total = N * K * OH * OW;
    if (idx >= total) return;

    int ow = idx % OW;
    int oh = (idx / OW) % OH;
    int k = (idx / (OW * OH)) % K;
    int n = idx / (K * OH * OW);

    float sum = 0.0f;
    for (int c = 0; c < C; c++) {
        for (int r = 0; r < R; r++) {
            for (int s = 0; s < S; s++) {
                int hi = oh * stride - pad + r;
                int wi = ow * stride - pad + s;
                if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
                    sum += inp[((n * C + c) * H + hi) * W + wi]
                         * w[((k * C + c) * R + r) * S + s];
                }
            }
        }
    }
    out[idx] = sum;
}

int main() {
    printf("Conv2D HIP Kernel - Basic Version\n");
    printf("==================================\n");

    // Test config: 32x32 input, 16 output channels
    int N = 1, C = 3, H = 32, W = 32;
    int K = 16, R = 3, S = 3;
    int pad = 1, stride = 1;
    int OH = (H + 2 * pad - R) / stride + 1;
    int OW = (W + 2 * pad - S) / stride + 1;

    printf("Input : %dx%dx%dx%d\n", N, C, H, W);
    printf("Weight: %dx%dx%dx%d\n", K, C, R, S);
    printf("Output: %dx%dx%dx%d\n", N, K, OH, OW);

    int in_size  = N * C * H * W;
    int w_size   = K * C * R * S;
    int out_size = N * K * OH * OW;

    // Host data
    float *h_inp = (float*)malloc(in_size * sizeof(float));
    float *h_w   = (float*)malloc(w_size * sizeof(float));
    float *h_out = (float*)calloc(out_size, sizeof(float));

    for (int i = 0; i < in_size; i++) h_inp[i] = (float)(rand() % 100) / 100.0f;
    for (int i = 0; i < w_size;  i++) h_w[i]   = (float)(rand() % 100) / 100.0f;

    // Device data
    float *d_inp, *d_w, *d_out;
    hipMalloc(&d_inp, in_size * sizeof(float));
    hipMalloc(&d_w,   w_size * sizeof(float));
    hipMalloc(&d_out, out_size * sizeof(float));

    hipMemcpy(d_inp, h_inp, in_size * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_w,   h_w,   w_size * sizeof(float),   hipMemcpyHostToDevice);

    int block = 256;
    int grid = (out_size + block - 1) / block;

    // Warmup
    conv_naive<<<grid, block>>>(d_inp, d_w, d_out,
                                N, C, H, W, K, R, S, pad, stride);
    hipDeviceSynchronize();

    // Timed run (100 iterations)
    const int ITERS = 100;
    hipEvent_t start, stop;
    hipEventCreate(&start);
    hipEventCreate(&stop);

    hipEventRecord(start);
    for (int i = 0; i < ITERS; i++) {
        conv_naive<<<grid, block>>>(d_inp, d_w, d_out,
                                    N, C, H, W, K, R, S, pad, stride);
    }
    hipEventRecord(stop);
    hipEventSynchronize(stop);

    float ms_total;
    hipEventElapsedTime(&ms_total, start, stop);
    float avg_ms = ms_total / ITERS;

    hipMemcpy(h_out, d_out, out_size * sizeof(float), hipMemcpyDeviceToHost);

    // Print performance
    printf("\nPerformance:\n");
    printf("  Grid: %d, Block: %d\n", grid, block);
    printf("  Avg time: %.3f ms\n", avg_ms);
    float gop = (2.0 * N * K * OH * OW * C * R * S) / (avg_ms * 1e6);
    printf("  GFLOPS:  %.2f\n", gop);

    printf("\nOutput [0,0,:4,:4]:\n");
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++)
            printf("%8.4f ", h_out[i * OW + j]);
        printf("\n");
    }

    // Save data for Python verification
    FILE* f = fopen("/tmp/conv_data.bin", "wb");
    int header[9] = {N, C, H, W, K, R, S, pad, stride};
    fwrite(header, sizeof(int), 9, f);
    fwrite(h_inp, sizeof(float), in_size, f);
    fwrite(h_w, sizeof(float), w_size, f);
    fwrite(h_out, sizeof(float), out_size, f);
    fclose(f);
    printf("\nData saved to /tmp/conv_data.bin\n");
    printf("Run: python3 /home/tanhao/hip_conv/verify.py\n");

    hipFree(d_inp); hipFree(d_w); hipFree(d_out);
    free(h_inp); free(h_w); free(h_out);
    hipEventDestroy(start);
    hipEventDestroy(stop);

    return 0;
}
