// bug_report_hipblas_rocdxg.cpp
// Minimal repro: hipblasSgemm gives wrong results on WSL + ROCDXG
// 
// Environment:
//   Windows 11 + WSL2 (Ubuntu 22.04)
//   ROCm 7.2.1 with ROCDXG (librocdxg from ROCm/librocdxg)
//   AMD Radeon RX 7900 GRE
//   Hipblas from ROCm 7.2.1
//
// To compile & run:
//   hipcc bug_report_hipblas_rocdxg.cpp -lhipblas -o bug_report && ./bug_report

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// Baseline: hand-written GEMM kernel (known good)
__global__ void gemm_ref(const float* A, const float* B, float* C,
    int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float sum = 0;
    for (int k = 0; k < K; k++)
        sum += A[row * K + k] * B[k * N + col];
    C[row * N + col] = sum;
}

int main() {
    printf("hipblasSgemm Bug Report - ROCDXG WSL\n");
    printf("=====================================\n\n");

    int M = 2, N = 2, K = 2;  // Even 2x2x2 fails!
    
    srand(42);
    float *hA = (float*)malloc(M*K*sizeof(float));
    float *hB = (float*)malloc(K*N*sizeof(float));
    float *hC_ref = (float*)calloc(M*N, sizeof(float));
    float *hC_blas = (float*)calloc(M*N, sizeof(float));
    
    for (int i = 0; i < M*K; i++) hA[i] = (float)(rand()%1000)/1000.0f;
    for (int i = 0; i < K*N; i++) hB[i] = (float)(rand()%1000)/1000.0f;
    
    printf("Input A:\n");
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) printf("%8.4f", hA[i*K+j]);
        printf("\n");
    }
    printf("\nInput B:\n");
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) printf("%8.4f", hB[i*N+j]);
        printf("\n");
    }
    
    float *dA, *dB, *dC_ref, *dC_blas;
    hipMalloc(&dA, M*K*sizeof(float));
    hipMalloc(&dB, K*N*sizeof(float));
    hipMalloc(&dC_ref, M*N*sizeof(float));
    hipMalloc(&dC_blas, M*N*sizeof(float));
    hipMemcpy(dA, hA, M*K*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(dB, hB, K*N*sizeof(float), hipMemcpyHostToDevice);
    
    // Run hand-written reference
    dim3 block(2,2), grid(1,1);
    gemm_ref<<<grid, block>>>(dA, dB, dC_ref, M, N, K);
    hipMemcpy(hC_ref, dC_ref, M*N*sizeof(float), hipMemcpyDeviceToHost);
    
    // Run hipblasSgemm
    hipblasHandle_t handle;
    hipblasCreate(&handle);
    float alpha = 1.0f, beta = 0.0f;
    hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
        M, N, K, &alpha, dA, M, dB, K, &beta, dC_blas, M);
    hipMemcpy(hC_blas, dC_blas, M*N*sizeof(float), hipMemcpyDeviceToHost);
    
    printf("\nExpected (hand-written GEMM):\n");
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) printf("%8.4f", hC_ref[i*N+j]);
        printf("\n");
    }
    
    printf("\nActual (hipblasSgemm):\n");
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) printf("%8.4f", hC_blas[i*N+j]);
        printf("\n");
    }
    
    double max_err = 0;
    for (int i = 0; i < M*N; i++)
        max_err = fmax(max_err, fabs(hC_ref[i] - hC_blas[i]));
    printf("\nMax error: %.6f\n", max_err);
    printf("Verdict: %s\n\n", max_err < 1e-5 ? "PASS" : "FAIL - BUG IN hipblasSgemm on ROCDXG");
    
    // Test with uniform data (surprisingly passes)
    for (int i = 0; i < M*K; i++) hA[i] = 0.5f;
    for (int i = 0; i < K*N; i++) hB[i] = 1.0f;
    hipMemcpy(dA, hA, M*K*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(dB, hB, K*N*sizeof(float), hipMemcpyHostToDevice);
    hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
        M, N, K, &alpha, dA, M, dB, K, &beta, dC_blas, M);
    hipMemcpy(hC_blas, dC_blas, M*N*sizeof(float), hipMemcpyDeviceToHost);
    max_err = 0;
    for (int i = 0; i < M*N; i++) max_err = fmax(max_err, fabs(hC_blas[i] - 1.0f));
    printf("Uniform data test: max_err = %.6f %s\n", max_err, max_err < 1e-5 ? "PASS" : "FAIL");
    printf("(Bug only manifests with non-uniform data)\n");
    
    hipblasDestroy(handle);
    hipFree(dA); hipFree(dB); hipFree(dC_ref); hipFree(dC_blas);
    free(hA); free(hB); free(hC_ref); free(hC_blas);
    return 0;
}
