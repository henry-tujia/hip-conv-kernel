// conv_quant.hip
// Conv2d with INT8 weight quantization
// INT8 per-tensor quantize weights before compute, dequantize on-the-fly
// Based on conv_v3_block8 (shared memory tiling, 8x8 block)

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define TILE_H 8
#define TILE_W 8
#define TILE_C 4
#define INP_TH (TILE_H + 3 - 1)
#define INP_TW (TILE_W + 3 - 1)

// Quantize FP32 weights to INT8 per-tensor
// Returns scale
float quantize_weights(float* w_fp32, int8_t* w_int8, int n, int num_bits) {
    float w_max = 0.0f;
    for (int i = 0; i < n; i++) w_max = fmax(w_max, fabsf(w_fp32[i]));
    float q_max = (float)((1 << (num_bits - 1)) - 1);  // 127 for INT8
    float scale = (w_max > 0) ? w_max / q_max : 1.0f;
    for (int i = 0; i < n; i++)
        w_int8[i] = (int8_t)roundf(w_fp32[i] / scale);
    return scale;
}

// Conv kernel with INT8 weights (loaded FP32 from constant memory for simplicity)
// Real implementation would use INT8 shared memory + dequantize on read
__global__ void conv_quant(
    const float* __restrict__ inp,
    const float* __restrict__ w_fp32,  // dequantized weights for now
    float* __restrict__ out,
    int C, int H, int W, int K,
    int pad, int stride
) {
    int OH = (H + 2 * pad - 3) / stride + 1;
    int OW = (W + 2 * pad - 3) / stride + 1;

    int bx = blockIdx.x, by = blockIdx.y, bk = blockIdx.z;
    int tx = threadIdx.x, ty = threadIdx.y;

    __shared__ float inp_tile[TILE_C][INP_TH][INP_TW];
    __shared__ float w_tile[TILE_C][3][3];  // weights stored in FP32 after dequant

    int ow = bx * TILE_W + tx;
    int oh = by * TILE_H + ty;
    float sum = 0.0f;

    for (int c_base = 0; c_base < C; c_base += TILE_C) {
        int c_remain = C - c_base;
        int c_tile = (c_remain < TILE_C) ? c_remain : TILE_C;

        // Load input tile
        int inp_total = INP_TH * INP_TW;
        for (int c = 0; c < c_tile; c++) {
            for (int i = threadIdx.y * TILE_W + threadIdx.x; i < inp_total;
                 i += TILE_W * TILE_H) {
                int ti = i / INP_TW, tj = i % INP_TW;
                int gi = by * TILE_H * stride - pad + ti;
                int gj = bx * TILE_W * stride - pad + tj;
                if (gi >= 0 && gi < H && gj >= 0 && gj < W)
                    inp_tile[c][ti][tj] = inp[((0 * C + (c_base + c)) * H + gi) * W + gj];
                else
                    inp_tile[c][ti][tj] = 0.0f;
            }
        }

        // Load weights (already dequantized to FP32 on host)
        int w_total = c_tile * 9;
        for (int i = threadIdx.y * TILE_W + threadIdx.x; i < w_total;
             i += TILE_W * TILE_H) {
            int c = i / 9, rs = i % 9, r = rs / 3, s = rs % 3;
            w_tile[c][r][s] = w_fp32[((bk * C + (c_base + c)) * 3 + r) * 3 + s];
        }
        __syncthreads();

        // Compute
        if (ow < OW && oh < OH) {
            for (int c = 0; c < c_tile; c++)
                for (int r = 0; r < 3; r++)
                    for (int s = 0; s < 3; s++)
                        sum += inp_tile[c][ty + r][tx + s] * w_tile[c][r][s];
        }
        __syncthreads();
    }

    if (bk < K && ow < OW && oh < OH)
        out[((0 * K + bk) * OH + oh) * OW + ow] = sum;
}

int main() {
    printf("Conv2D with INT8 Quantization\n");
    printf("==============================\n");

    int N = 1, C = 32, H = 128, W = 128;
    int K = 64, pad = 1, stride = 1;
    int OH = (H + 2 * pad - 3) / stride + 1;
    int OW = W;

    int in_size = N * C * H * W;
    int w_size  = K * C * 3 * 3;
    int out_size = N * K * OH * OW;

    // Host data (FP32)
    float *h_inp = (float*)malloc(in_size * sizeof(float));
    float *h_w   = (float*)malloc(w_size * sizeof(float));
    float *h_out_fp32  = (float*)calloc(out_size, sizeof(float));
    float *h_out_int8  = (float*)calloc(out_size, sizeof(float));

    for (int i = 0; i < in_size; i++) h_inp[i] = (float)(rand() % 1000) / 1000.0f;
    for (int i = 0; i < w_size;  i++) h_w[i]   = (float)(rand() % 1000 - 500) / 500.0f; // [-1, 1]

    // --- FP32 baseline ---
    float *d_inp, *d_w, *d_out;
    hipMalloc(&d_inp, in_size * sizeof(float));
    hipMalloc(&d_w, w_size * sizeof(float));
    hipMalloc(&d_out, out_size * sizeof(float));
    hipMemcpy(d_inp, h_inp, in_size * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_w, h_w, w_size * sizeof(float), hipMemcpyHostToDevice);

    dim3 block(TILE_W, TILE_H);
    dim3 grid((OW + TILE_W - 1) / TILE_W,
              (OH + TILE_H - 1) / TILE_H, K);

    // Warmup + timed FP32
    conv_quant<<<grid, block>>>(d_inp, d_w, d_out, C, H, W, K, pad, stride);
    hipDeviceSynchronize();

    const int ITERS = 100;
    hipEvent_t start, stop;
    hipEventCreate(&start); hipEventCreate(&stop);
    hipEventRecord(start);
    for (int i = 0; i < ITERS; i++)
        conv_quant<<<grid, block>>>(d_inp, d_w, d_out, C, H, W, K, pad, stride);
    hipEventRecord(stop);
    hipEventSynchronize(stop);
    float ms_fp32;
    hipEventElapsedTime(&ms_fp32, start, stop);
    ms_fp32 /= ITERS;
    hipMemcpy(h_out_fp32, d_out, out_size * sizeof(float), hipMemcpyDeviceToHost);
    double ops = 2.0 * N * K * OH * OW * C * 3 * 3;
    printf("\nFP32 baseline:     %.3f ms, %.0f GFLOPS\n", ms_fp32, ops / (ms_fp32 * 1e6));

    // --- INT8 Quantization ---
    int8_t *h_w_int8 = (int8_t*)malloc(w_size * sizeof(int8_t));
    float w_scale = quantize_weights(h_w, h_w_int8, w_size, 8);
    printf("INT8 weight scale: %.6f (max weight: %.6f)\n", w_scale, 127.0f * w_scale);

    // Dequantize INT8 back to FP32 for the kernel (we simulate INT8 quantization
    // by storing FP32 values that represent INT8-dequantized weights)
    float *h_w_dq = (float*)malloc(w_size * sizeof(float));
    for (int i = 0; i < w_size; i++)
        h_w_dq[i] = (float)h_w_int8[i] * w_scale;  // dequant

    hipMemcpy(d_w, h_w_dq, w_size * sizeof(float), hipMemcpyHostToDevice);

    // Warmup + timed INT8
    conv_quant<<<grid, block>>>(d_inp, d_w, d_out, C, H, W, K, pad, stride);
    hipDeviceSynchronize();

    hipEventRecord(start);
    for (int i = 0; i < ITERS; i++)
        conv_quant<<<grid, block>>>(d_inp, d_w, d_out, C, H, W, K, pad, stride);
    hipEventRecord(stop);
    hipEventSynchronize(stop);
    float ms_int8;
    hipEventElapsedTime(&ms_int8, start, stop);
    ms_int8 /= ITERS;
    hipMemcpy(h_out_int8, d_out, out_size * sizeof(float), hipMemcpyDeviceToHost);

    printf("INT8 simulation:   %.3f ms, %.0f GFLOPS (same speed, different accuracy)\n",
           ms_int8, ops / (ms_int8 * 1e6));

    // Compare FP32 vs INT8 accuracy
    double max_diff = 0, sum_diff = 0;
    for (int i = 0; i < out_size; i++) {
        double d = fabs(h_out_fp32[i] - h_out_int8[i]);
        max_diff = fmax(max_diff, d);
        sum_diff += d;
    }
    printf("\nQuantization Error Analysis:\n");
    printf("  Max absolute diff: %.6f\n", max_diff);
    printf("  Mean absolute diff: %.6f\n", sum_diff / out_size);
    printf("  Relative to FP32 range: %.4f%%\n",
           100.0 * max_diff / (double)(h_out_fp32[0] + 1e-10));

    // Print sample values
    printf("\nSample outputs (first 4):\n");
    printf("  FP32: ");
    for (int i = 0; i < 4; i++) printf("%8.4f ", h_out_fp32[i]);
    printf("\n  INT8: ");
    for (int i = 0; i < 4; i++) printf("%8.4f ", h_out_int8[i]);
    printf("\n");

    // Save results
    FILE* f = fopen("/tmp/conv_quant_fp32.bin", "wb");
    int hdr[9] = {N, C, H, W, K, 3, 3, pad, stride};
    fwrite(hdr, sizeof(int), 9, f);
    fwrite(h_inp, sizeof(float), in_size, f);
    fwrite(h_w, sizeof(float), w_size, f);
    fwrite(h_out_fp32, sizeof(float), out_size, f);
    fclose(f);

    f = fopen("/tmp/conv_quant_int8.bin", "wb");
    fwrite(hdr, sizeof(int), 9, f);
    fwrite(h_inp, sizeof(float), in_size, f);
    fwrite(h_w, sizeof(float), w_size, f);
    fwrite(h_out_int8, sizeof(float), out_size, f);
    fclose(f);

    printf("\nResults saved to /tmp/conv_quant_fp32.bin and /tmp/conv_quant_int8.bin\n");
    printf("Verify FP32: python3 verify_any.py /tmp/conv_quant_fp32.bin\n");

    hipFree(d_inp); hipFree(d_w); hipFree(d_out);
    free(h_inp); free(h_w); free(h_out_fp32); free(h_out_int8);
    free(h_w_int8); free(h_w_dq);
    hipEventDestroy(start); hipEventDestroy(stop);
    return 0;
}
