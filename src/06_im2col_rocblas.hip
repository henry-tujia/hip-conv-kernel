// conv_im2col_fixed.hip
// im2col + rocBLAS — 正确版本
// 流程: im2col(列主序) → hipblasSgemm(列主序) → 转行主序保存

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void im2col_k(const float* inp, float* col,
    int C, int H, int W, int R, int S, int pad, int stride) {
    int OH=(H+2*pad-R)/stride+1, OW=(W+2*pad-S)/stride+1;
    int CRS=C*R*S;
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid>=OH*OW)return;
    int ow=tid%OW, oh=tid/OW;
    for(int c=0;c<C;c++) for(int r=0;r<R;r++) for(int s=0;s<S;s++) {
        int crs = ((c*R+r)*S+s);
        int hi=oh*stride-pad+r, wi=ow*stride-pad+s;
        // 列主序: col[crs][tid] at offset = crs + tid*CRS
        col[crs + tid*CRS] = (hi>=0&&hi<H&&wi>=0&&wi<W)
            ? inp[(c*H+hi)*W+wi] : 0.0f;
    }
}

int main() {
    int N=1,C=32,H=128,W=128,K=64,R=3,S=3,pad=1,stride=1;
    int OH=(H+2*pad-R)/stride+1, OW=(W+2*pad-S)/stride+1;
    int CRS=C*R*S, SPATIAL=OH*OW;
    
    printf("im2col + rocBLAS — 正确列主序版本\n");
    printf("====================================\n");
    printf("C=%d H=%d W=%d K=%d CRS=%d SPATIAL=%d\n\n", C, H, W, K, CRS, SPATIAL);
    
    float *h_inp=(float*)calloc(C*H*W,sizeof(float));
    float *h_w=(float*)calloc(K*CRS,sizeof(float));
    for(int i=0;i<C*H*W;i++) h_inp[i]=(float)(rand()%1000)/1000.0f;
    for(int i=0;i<K*CRS;i++) h_w[i]=(float)(rand()%1000-500)/500.0f;
    
    // --- im2col (col: CRS×SPATIAL 列主序) ---
    float *d_inp, *d_col, *d_w, *d_out;
    hipMalloc(&d_inp, C*H*W*sizeof(float));
    hipMalloc(&d_col, CRS*SPATIAL*sizeof(float));
    hipMalloc(&d_w, K*CRS*sizeof(float));
    hipMalloc(&d_out, K*SPATIAL*sizeof(float));
    hipMemcpy(d_inp, h_inp, C*H*W*sizeof(float), hipMemcpyHostToDevice);
    
    im2col_k<<<(SPATIAL+255)/256,256>>>(d_inp, d_col, C, H, W, R, S, pad, stride);
    
    // --- 权重转列主序 ---
    // BLAS A = (K×CRS) 列主序, lda=K
    // 行主序 h_w[k][crs] at k*CRS + crs
    // 列主序 A[k][crs] at k + crs*K
    float *h_w_cm = (float*)malloc(K*CRS*sizeof(float));
    for(int k=0;k<K;k++) for(int crs=0;crs<CRS;crs++)
        h_w_cm[k + crs*K] = h_w[k*CRS + crs];
    hipMemcpy(d_w, h_w_cm, K*CRS*sizeof(float), hipMemcpyHostToDevice);
    free(h_w_cm);
    
    // --- hipblasSgemm ---
    // out(K×SPATIAL) = w(K×CRS) × col(CRS×SPATIAL), 列主序
    hipblasHandle_t handle;
    hipblasCreate(&handle);
    float alpha=1.0f, beta=0.0f;
    
    hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
        K, SPATIAL, CRS, &alpha, d_w, K, d_col, CRS, &beta, d_out, K);
    
    // --- 读回结果（列主序） ---
    float *h_out_cm = (float*)malloc(K*SPATIAL*sizeof(float));
    hipMemcpy(h_out_cm, d_out, K*SPATIAL*sizeof(float), hipMemcpyDeviceToHost);
    
    // 转行主序保存: h_out_rm[k][sp] = h_out_cm[k + sp*K]
    float *h_out_rm = (float*)malloc(K*SPATIAL*sizeof(float));
    for(int k=0;k<K;k++) for(int sp=0;sp<SPATIAL;sp++)
        h_out_rm[k*SPATIAL + sp] = h_out_cm[k + sp*K];
    
    // 保存用于验证
    FILE* f = fopen("/tmp/conv_im2col_fixed.bin", "wb");
    int hdr[9] = {N,C,H,W,K,R,S,pad,stride};
    fwrite(hdr, sizeof(int), 9, f);
    fwrite(h_inp, sizeof(float), C*H*W, f);
    fwrite(h_w, sizeof(float), K*CRS, f);
    fwrite(h_out_rm, sizeof(float), K*SPATIAL, f);
    fclose(f);
    
    // Benchmark
    const int ITERS=100;
    hipEvent_t start,stop;
    hipEventCreate(&start); hipEventCreate(&stop);
    hipEventRecord(start);
    for(int i=0;i<ITERS;i++) {
        im2col_k<<<(SPATIAL+255)/256,256>>>(d_inp, d_col, C, H, W, R, S, pad, stride);
        hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
            K, SPATIAL, CRS, &alpha, d_w, K, d_col, CRS, &beta, d_out, K);
    }
    hipEventRecord(stop);
    hipEventSynchronize(stop);
    float ms;
    hipEventElapsedTime(&ms, start, stop);
    ms/=ITERS;
    
    double ops=2.0*K*SPATIAL*CRS;
    printf("Performance: %.3f ms, %.0f GFLOPS\n", ms, ops/(ms*1e6));
    printf("Verify: python3 verify_any.py /tmp/conv_im2col_fixed.bin\n");
    
    hipblasDestroy(handle);
    hipFree(d_inp);hipFree(d_w);hipFree(d_col);hipFree(d_out);
    free(h_inp);free(h_w);free(h_out_cm);free(h_out_rm);
    hipEventDestroy(start);hipEventDestroy(stop);
    return 0;
}
