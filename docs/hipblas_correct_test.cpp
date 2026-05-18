// hipblas_correct_test.cpp
// 真正正确的 hipblasSgemm 测试（列主序数据）

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <stdio.h>
#include <math.h>

int main() {
    printf("hipblasSgemm Correct Test\n");
    printf("=========================\n\n");
    
    // 用非方阵来检测布局问题
    int M=2, K=3, N=2;
    // A: 2×3 行主序 (row-major): [1,2,3; 4,5,6]
    float hA_rm[] = {1,2,3, 4,5,6};
    // B: 3×2 行主序: [7,8; 9,10; 11,12]
    float hB_rm[] = {7,8, 9,10, 11,12};
    // 期望 C = A×B (2×2), 行主序: [58,64; 139,154]
    
    // --- 转换为 BLAS 列主序 ---
    // BLAS C = A × B, A是M×K, B是K×N
    // 列主序下: A[i][j] at i + j*lda (lda=M)
    // 行主序:     A[i][j] at i*K + j
    float hA_cm[M*K], hB_cm[K*N];
    for(int i=0; i<M; i++)
        for(int j=0; j<K; j++)
            hA_cm[i + j*M] = hA_rm[i*K + j];
    for(int i=0; i<K; i++)
        for(int j=0; j<N; j++)
            hB_cm[i + j*K] = hB_rm[i*N + j];
    
    printf("A (2×3, 列主序): ");
    for(int i=0;i<M*K;i++) printf("%.0f ", hA_cm[i]);
    printf("\nB (3×2, 列主序): ");
    for(int i=0;i<K*N;i++) printf("%.0f ", hB_cm[i]);
    printf("\n\n");
    
    float *dA, *dB, *dC;
    hipMalloc(&dA, M*K*sizeof(float));
    hipMalloc(&dB, K*N*sizeof(float));
    hipMalloc(&dC, M*N*sizeof(float));
    
    hipMemcpy(dA, hA_cm, M*K*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(dB, hB_cm, K*N*sizeof(float), hipMemcpyHostToDevice);
    
    // --- hipblasSgemm (列主序) ---
    // C(M×N, ldc=M) = A(M×K, lda=M) × B(K×N, ldb=K)
    hipblasHandle_t handle;
    hipblasCreate(&handle);
    float alpha=1.0f, beta=0.0f;
    float hC[M*N];
    
    hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
        M, N, K, &alpha, dA, M, dB, K, &beta, dC, M);
    hipMemcpy(hC, dC, M*N*sizeof(float), hipMemcpyDeviceToHost);
    
    // BLAS输出是列主序: C[i][j] at i + j*M
    // 转回行主序: C_rm[i][j] = C_cm[i + j*M]
    printf("hipblasSgemm 结果 (行主序):\n");
    for(int i=0;i<M;i++) {
        for(int j=0;j<N;j++)
            printf("%8.1f", hC[i + j*M]);  // 列主序 → 行主序
        printf("\n");
    }
    printf("期望: [58 64; 139 154]\n\n");
    
    // 计算误差
    float expected[] = {58, 139, 64, 154};  // 列主序
    double max_err = 0;
    for(int i=0;i<M*N;i++)
        max_err = fmax(max_err, fabs(hC[i] - expected[i]));
    printf("最大误差: %.10f %s\n\n", max_err, max_err<1e-5 ? "PASS" : "FAIL");
    
    // ========== 再测大矩阵 ==========
    printf("=== 大矩阵测试 ===\n");
    M=64, K=288, N=16384;  // 和 conv 类似的尺寸
    
    float *bigA = (float*)malloc(M*K*sizeof(float));
    float *bigB = (float*)malloc(K*N*sizeof(float));
    float *bigC = (float*)calloc(M*N, sizeof(float));
    
    // 列主序初始化
    for(int i=0;i<M*K;i++) bigA[i] = (float)(rand()%1000)/1000.0f;
    for(int i=0;i<K*N;i++) bigB[i] = (float)(rand()%1000)/1000.0f;
    
    float *d_bigA, *d_bigB, *d_bigC;
    hipMalloc(&d_bigA, M*K*sizeof(float));
    hipMalloc(&d_bigB, K*N*sizeof(float));
    hipMalloc(&d_bigC, M*N*sizeof(float));
    hipMemcpy(d_bigA, bigA, M*K*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_bigB, bigB, K*N*sizeof(float), hipMemcpyHostToDevice);
    
    hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
        M, N, K, &alpha, d_bigA, M, d_bigB, K, &beta, d_bigC, M);
    hipMemcpy(bigC, d_bigC, M*N*sizeof(float), hipMemcpyDeviceToHost);
    
    // 验证: 抽检几个位置
    double big_err = 0;
    for(int s=0;s<100;s++) {
        int i = rand() % M;
        int j = rand() % N;
        double ref = 0;
        for(int k=0;k<K;k++)
            ref += bigA[i + k*M] * bigB[k + j*K];  // 列主序访问
        big_err = fmax(big_err, fabs(bigC[i + j*M] - ref));
    }
    printf("大矩阵 (64×288 × 288×16384): 最大抽检误差 = %.6f %s\n",
           big_err, big_err<1e-3 ? "PASS" : "FAIL");
    
    hipblasDestroy(handle);
    hipFree(dA); hipFree(dB); hipFree(dC);
    hipFree(d_bigA); hipFree(d_bigB); hipFree(d_bigC);
    free(bigA); free(bigB); free(bigC);
    return 0;
}
