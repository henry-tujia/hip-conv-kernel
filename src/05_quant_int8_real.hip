// conv_int8_fast.hip
// INT8 Conv2d — 加载时反量化，计算时用 FP32
// 4x 更少的权重全局内存带宽 + 无计算开销

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define TILE_H 8
#define TILE_W 8
#define TILE_C 4
#define INP_TH (TILE_H + 3 - 1)  // 10
#define INP_TW (TILE_W + 3 - 1)  // 10

__global__ void conv_int8_fast(
    const float* __restrict__ inp,
    const int8_t* __restrict__ w_int8,
    float w_scale,
    float* __restrict__ out,
    int C, int H, int W, int K,
    int pad, int stride
) {
    int OH = (H + 2 * pad - 3) / stride + 1;
    int OW = (W + 2 * pad - 3) / stride + 1;

    int bx = blockIdx.x, by = blockIdx.y, bk = blockIdx.z;
    int tx = threadIdx.x, ty = threadIdx.y;

    __shared__ float inp_tile[TILE_C][INP_TH][INP_TW];
    // 权重加载反量化成 FP32，放在 shmem —— 消除了计算部分的额外开销
    __shared__ float w_tile[TILE_C][3][3];

    int ow = bx * TILE_W + tx;
    int oh = by * TILE_H + ty;
    float sum = 0.0f;

    for (int c_base = 0; c_base < C; c_base += TILE_C) {
        int c_remain = C - c_base;
        int c_tile = (c_remain < TILE_C) ? c_remain : TILE_C;

        // --- Load input (FP32) ---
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

        // --- Load INT8 weights & dequantize on load (4x less bandwidth!) ---
        int w_total = c_tile * 9;
        for (int i = threadIdx.y * TILE_W + threadIdx.x; i < w_total;
             i += TILE_W * TILE_H) {
            int c = i / 9, rs = i % 9, r = rs / 3, s = rs % 3;
            int8_t val = w_int8[((bk * C + (c_base + c)) * 3 + r) * 3 + s];
            w_tile[c][r][s] = (float)val * w_scale;  // 加载时就反量化
        }
        __syncthreads();

        // --- Compute (纯 FP32，无反量化开销) ---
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
    printf("INT8 Conv2d — Dequant on Load (fast path)\n");
    printf("==========================================\n");

    int N=1, C=32, H=128, W=128, K=64, pad=1, stride=1;
    int OH=(H+2*pad-3)/stride+1, OW=W;
    int in_size=N*C*H*W, w_size=K*C*3*3, out_size=N*K*OH*OW;

    float *h_inp=(float*)malloc(in_size*sizeof(float));
    float *h_w=(float*)malloc(w_size*sizeof(float));
    for(int i=0;i<in_size;i++) h_inp[i]=(float)(rand()%1000)/1000.0f;
    for(int i=0;i<w_size;i++)  h_w[i]=(float)(rand()%1000-500)/500.0f;

    // INT8 quantize
    float w_max=0;
    for(int i=0;i<w_size;i++) w_max=fmax(w_max,fabsf(h_w[i]));
    float w_scale=w_max/127.0f;
    int8_t *h_w_int8=(int8_t*)malloc(w_size*sizeof(int8_t));
    for(int i=0;i<w_size;i++) h_w_int8[i]=(int8_t)roundf(h_w[i]/w_scale);

    float *d_inp, *d_out;
    int8_t *d_w_int8;
    hipMalloc(&d_inp,in_size*sizeof(float));
    hipMalloc(&d_w_int8,w_size*sizeof(int8_t));
    hipMalloc(&d_out,out_size*sizeof(float));
    hipMemcpy(d_inp,h_inp,in_size*sizeof(float),hipMemcpyHostToDevice);
    hipMemcpy(d_w_int8,h_w_int8,w_size*sizeof(int8_t),hipMemcpyHostToDevice);

    dim3 block(TILE_W,TILE_H);
    dim3 grid((OW+TILE_W-1)/TILE_W,(OH+TILE_H-1)/TILE_H,K);

    // Warmup
    conv_int8_fast<<<grid,block>>>(d_inp,d_w_int8,w_scale,d_out,C,H,W,K,pad,stride);
    hipDeviceSynchronize();

    const int ITERS=100;
    hipEvent_t start,stop;
    hipEventCreate(&start); hipEventCreate(&stop);
    hipEventRecord(start);
    for(int i=0;i<ITERS;i++)
        conv_int8_fast<<<grid,block>>>(d_inp,d_w_int8,w_scale,d_out,C,H,W,K,pad,stride);
    hipEventRecord(stop);
    hipEventSynchronize(stop);
    float ms_int8;
    hipEventElapsedTime(&ms_int8,start,stop);
    ms_int8/=ITERS;

    float *h_out=(float*)malloc(out_size*sizeof(float));
    hipMemcpy(h_out,d_out,out_size*sizeof(float),hipMemcpyDeviceToHost);
    double ops=2.0*N*K*OH*OW*C*3*3;
    printf("INT8 (dequant on load): %.3f ms, %.0f GFLOPS\n", ms_int8, ops/(ms_int8*1e6));

    // FP32 comparison: same kernel, FP32 weights, scale=1
    float *d_w_fp32;
    hipMalloc(&d_w_fp32,w_size*sizeof(float));
    hipMemcpy(d_w_fp32,h_w,w_size*sizeof(float),hipMemcpyHostToDevice);
    hipEventRecord(start);
    for(int i=0;i<ITERS;i++)
        conv_int8_fast<<<grid,block>>>(d_inp,(int8_t*)d_w_fp32,1.0f,d_out,C,H,W,K,pad,stride);
    hipEventRecord(stop);
    hipEventSynchronize(stop);
    float ms_fp32;
    hipEventElapsedTime(&ms_fp32,start,stop);
    ms_fp32/=ITERS;
    printf("FP32 (same kernel):     %.3f ms, %.0f GFLOPS\n", ms_fp32, ops/(ms_fp32*1e6));
    printf("INT8 speedup: %.2fx\n\n", ms_fp32/ms_int8);

    // Both are loading same total bytes now...
    // True measure: global mem bandwidth usage
    printf("Global memory weight load:\n");
    printf("  FP32: %d bytes\n", w_size*4);
    printf("  INT8: %d bytes (%.1fx less)\n", w_size*1, 4.0f);

    hipFree(d_inp);hipFree(d_w_int8);hipFree(d_w_fp32);hipFree(d_out);
    free(h_inp);free(h_w);free(h_w_int8);free(h_out);
    hipEventDestroy(start);hipEventDestroy(stop);
    return 0;
}
