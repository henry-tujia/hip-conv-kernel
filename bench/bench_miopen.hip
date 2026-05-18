// bench_miopen.hip
// Direct MIOpen convolution benchmark

#include <hip/hip_runtime.h>
#include <miopen/miopen.h>
#include <stdio.h>
#include <stdlib.h>

void check(miopenStatus_t s, const char* msg) {
    if(s != miopenStatusSuccess) {
        printf("MIOpen error %d: %s\n", s, msg);
        exit(1);
    }
}

int main() {
    printf("MIOpen Convolution Benchmark\n");
    printf("============================\n\n");
    
    int N=1, C=32, H=128, W=128, K=64;
    int OH=(H+2*1-3)/1+1, OW=(W+2*1-3)/1+1;
    
    printf("Input:  %dx%dx%dx%d\n", N, C, H, W);
    printf("Weight: %dx%dx%dx%d\n", K, C, 3, 3);
    printf("Output: %dx%dx%dx%d (pad=1)\n\n", N, K, OH, OW);
    
    float *d_inp, *d_w, *d_out;
    hipMalloc(&d_inp, N*C*H*W*sizeof(float));
    hipMalloc(&d_w, K*C*3*3*sizeof(float));
    hipMalloc(&d_out, N*K*OH*OW*sizeof(float));
    
    // Init MIOpen
    miopenHandle_t handle;
    check(miopenCreate(&handle), "miopenCreate");
    
    // Tensor descriptors
    miopenTensorDescriptor_t input_desc, output_desc, weight_desc;
    check(miopenCreateTensorDescriptor(&input_desc), "create input");
    check(miopenCreateTensorDescriptor(&output_desc), "create output");
    check(miopenCreateTensorDescriptor(&weight_desc), "create weight");
    
    check(miopenSetTensorDescriptor(input_desc, miopenFloat, 4, 
         (int[]){N, C, H, W}, (int[]){C*H*W, H*W, W, 1}), "set input");
    check(miopenSetTensorDescriptor(output_desc, miopenFloat, 4,
         (int[]){N, K, OH, OW}, (int[]){K*OH*OW, OH*OW, OW, 1}), "set output");
    check(miopenSetTensorDescriptor(weight_desc, miopenFloat, 4,
         (int[]){K, C, 3, 3}, (int[]){C*3*3, 3*3, 3, 1}), "set weight");
    
    // Conv descriptor
    miopenConvolutionDescriptor_t conv_desc;
    check(miopenCreateConvolutionDescriptor(&conv_desc), "create conv");
    check(miopenInitConvolutionDescriptor(conv_desc, miopenConvolution, 
                                          1, 1, 1, 1, 1, 1), "init conv");
    
    // Find best algorithm
    int n_algo;
    miopenConvAlgoPerf_t perf;
    check(miopenFindConvolutionForwardAlgorithm(handle, input_desc, d_inp, 
          weight_desc, d_w, conv_desc, output_desc, d_out, 1, &n_algo, &perf, 
          nullptr, 0, false), "find algo");
    
    printf("Best algo: %d (%s)\n", perf.fwd_algo, 
           perf.fwd_algo == miopenConvolutionFwdAlgoGEMM ? "GEMM" :
           perf.fwd_algo == miopenConvolutionFwdAlgoDirect ? "Direct" :
           perf.fwd_algo == miopenConvolutionFwdAlgoWinograd ? "Winograd" :
           perf.fwd_algo == miopenConvolutionFwdAlgoImplicitGEMM ? "ImplicitGEMM" : "other");
    
    size_t ws_size = perf.memory;
    printf("Workspace: %zu bytes\n\n", ws_size);
    
    void *d_ws = nullptr;
    if(ws_size > 0) hipMalloc(&d_ws, ws_size);
    
    miopenConvFwdAlgorithm_t algo = perf.fwd_algo;
    float alpha = 1.0f, beta = 0.0f;
    
    // Warmup
    check(miopenConvolutionForward(handle, &alpha, input_desc, d_inp,
          weight_desc, d_w, conv_desc, algo, &beta, output_desc, d_out,
          d_ws, ws_size), "conv warmup");
    hipDeviceSynchronize();
    
    // Timed run
    const int ITERS = 100;
    hipEvent_t start, stop;
    hipEventCreate(&start); hipEventCreate(&stop);
    
    hipEventRecord(start);
    for(int i=0; i<ITERS; i++) {
        check(miopenConvolutionForward(handle, &alpha, input_desc, d_inp,
              weight_desc, d_w, conv_desc, algo, &beta, output_desc, d_out,
              d_ws, ws_size), "conv timed");
    }
    hipEventRecord(stop);
    hipEventSynchronize(stop);
    
    float ms_total;
    hipEventElapsedTime(&ms_total, start, stop);
    float avg_ms = ms_total / ITERS;
    
    double ops = 2.0 * N * K * OH * OW * C * 3 * 3;
    printf("MIOpen conv: %.3f ms, %.0f GFLOPS\n", avg_ms, ops/(avg_ms*1e6));
    
    // Also test with INT8
    // (MIOpen supports INT8 but requires specific tensor types)
    
    // Cleanup
    miopenDestroyConvolutionDescriptor(conv_desc);
    miopenDestroyTensorDescriptor(input_desc);
    miopenDestroyTensorDescriptor(output_desc);
    miopenDestroyTensorDescriptor(weight_desc);
    miopenDestroy(handle);
    hipFree(d_inp); hipFree(d_w); hipFree(d_out);
    if(d_ws) hipFree(d_ws);
    hipEventDestroy(start); hipEventDestroy(stop);
    return 0;
}
