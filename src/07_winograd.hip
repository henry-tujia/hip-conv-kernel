// conv_winograd_v3.hip
// Winograd F(2,3) with 64 threads/block
// Each thread: one 2×2 output tile, handles all C channels

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// 16 operations: transform 4×4 input tile → 4×4 (B^T × d × B)
// Each thread does this independently in registers
inline __device__ void transform_inp(const float* d, float* V) {
    float t[4];
    for(int i=0;i<4;i++) t[i]=d[i*4+0]-d[i*4+2];
    for(int i=0;i<4;i++) V[i*4+0]=t[i];
    for(int i=0;i<4;i++) t[i]=d[i*4+1]+d[i*4+2];
    for(int i=0;i<4;i++) V[i*4+1]=t[i];
    for(int i=0;i<4;i++) t[i]=d[i*4+2]-d[i*4+1];
    for(int i=0;i<4;i++) V[i*4+2]=t[i];
    for(int i=0;i<4;i++) t[i]=d[i*4+1]-d[i*4+3];
    for(int i=0;i<4;i++) V[i*4+3]=t[i];
    
    // Now V has B^T × d, need × B
    // Apply B on the right: result[i][j] = sum_k V[i][k] * B[k][j]
    // B = [1 0 -1 0; 0 1 1 0; 0 -1 1 0; 0 1 0 -1]^T? 
    // Actually no, B^T × d is (4×4) × (4×4). Need (B^T × d) × B
    // B = [1 0 0 0; 0 1 -1 0; -1 1 1 0; 0 0 0 -1] ... let me just use the working formula
}

// Simplified: use the proven CPU functions inline
__device__ void winograd_f23(
    const float* tile,       // 4×4 input tile
    const float* U_chan,     // 4×4 transformed weights for this (k,c)
    float* out_2x2           // 2×2 output
) {
    // Step 1: B^T × d × B (simplified)
    float a[4][4];
    for(int i=0;i<4;i++) {
        a[i][0] = tile[i*4+0] - tile[i*4+2];
        a[i][1] = tile[i*4+1] + tile[i*4+2];
        a[i][2] = tile[i*4+2] - tile[i*4+1];
        a[i][3] = tile[i*4+1] - tile[i*4+3];
    }
    float V[4][4];
    for(int j=0;j<4;j++) {
        V[0][j] = a[0][j] - a[2][j];
        V[1][j] = a[1][j] + a[2][j];
        V[2][j] = a[2][j] - a[1][j];
        V[3][j] = a[1][j] - a[3][j];
    }
    
    // Step 2: Element-wise multiply M = U ⊙ V
    float M[4][4];
    for(int i=0;i<4;i++) for(int j=0;j<4;j++)
        M[i][j] = U_chan[i*4+j] * V[i][j];
    
    // Step 3: A^T × M × A (2×4) × (4×4) × (4×2)
    float b[2][4];
    for(int j=0;j<4;j++) {
        b[0][j] = M[0][j] + M[1][j] + M[2][j];
        b[1][j] = M[1][j] - M[2][j] - M[3][j];
    }
    out_2x2[0] = b[0][0] + b[0][1] + b[0][2];
    out_2x2[1] = b[0][1] - b[0][2] - b[0][3];
    out_2x2[2] = b[1][0] + b[1][1] + b[1][2];
    out_2x2[3] = b[1][1] - b[1][2] - b[1][3];
}

// Winograd kernel: 64 threads/block, each thread = one 2×2 tile
__global__ void conv_wino_v3(
    const float* __restrict__ inp,
    const float* __restrict__ U,   // (K, C, 4, 4)
    float* __restrict__ out,
    int C, int H, int W, int K
) {
    int tx = threadIdx.x, ty = threadIdx.y;  // 0..7 each → 64 threads
    int tile_oh = blockIdx.y * 8 + ty;
    int tile_ow = blockIdx.x * 8 + tx;
    
    int OH = H - 2, OW = W - 2;  // pad=0
    
    float result[4] = {0,0,0,0};
    float tile[16];
    
    if(tile_oh < OH && tile_ow < OW) {
        // Load 4×4 input tile (registers)
        for(int ri=0;ri<4;ri++)
            for(int rj=0;rj<4;rj++) {
                int gi = tile_oh + ri;
                int gj = tile_ow + rj;
                tile[ri*4+rj] = (gi < H && gj < W) ? inp[(0*C+0)*H*W + gi*W + gj] : 0.0f;
                // ^^ This only loads channel 0! Need to accumulate across channels!
            }
        
        // Actually need to loop over channels...
        // Each iteration: load one channel's input tile, transform, elem-mul, accumulate
        float acc[4] = {0,0,0,0};
        
        for(int c=0; c<C; c++) {
            // Load input for this channel
            for(int ri=0;ri<4;ri++)
                for(int rj=0;rj<4;rj++) {
                    int gi = tile_oh + ri;
                    int gj = tile_ow + rj;
                    tile[ri*4+rj] = (gi < H && gj < W)
                        ? inp[((0*C+c)*H + gi)*W + gj] : 0.0f;
                }
            
            // For each filter (need to loop over K too... but each block handles K via blockIdx.z)
            // Actually the block handles one K. So thread processes all C for its filter.
            const float* U_kc = U + ((blockIdx.z * C + c) * 16);
            float out_2x2[4];
            winograd_f23(tile, U_kc, out_2x2);
            for(int i=0;i<4;i++) acc[i] += out_2x2[i];
        }
        
        // Write output
        if(blockIdx.z < K) {
            out[((0*K+blockIdx.z)*OH + (tile_oh+0))*OW + (tile_ow+0)] = acc[0];
            out[((0*K+blockIdx.z)*OH + (tile_oh+0))*OW + (tile_ow+1)] = acc[1];
            out[((0*K+blockIdx.z)*OH + (tile_oh+1))*OW + (tile_ow+0)] = acc[2];
            out[((0*K+blockIdx.z)*OH + (tile_oh+1))*OW + (tile_ow+1)] = acc[3];
        }
    }
}

int main() {
    printf("Winograd F(2,3) v3 — 64 threads/block\n");
    printf("======================================\n");
    
    int N=1, C=32, H=128, W=128, K=64;
    int OH=H-2, OW=W-2;  // pad=0
    
    int in_size=N*C*H*W, w_size=K*C*9, out_size=N*K*OH*OW;
    
    float *h_inp=(float*)malloc(in_size*sizeof(float));
    float *h_w=(float*)malloc(w_size*sizeof(float));
    for(int i=0;i<in_size;i++) h_inp[i]=(float)(rand()%1000)/1000.0f;
    for(int i=0;i<w_size;i++) h_w[i]=(float)(rand()%1000-500)/500.0f;
    
    // Pre-transform weights
    float *h_U=(float*)calloc(K*C*16, sizeof(float));
    float G[4][3]={{1,0,0},{0.5,0.5,0.5},{0.5,-0.5,0.5},{0,0,1}};
    float GT[3][4]; for(int i=0;i<3;i++) for(int j=0;j<4;j++) GT[i][j]=G[j][i];
    for(int k=0;k<K;k++) for(int c=0;c<C;c++) {
        float tmp[4][3]={0}, Uc[4][4]={0};
        for(int i=0;i<4;i++) for(int j=0;j<3;j++) for(int t=0;t<3;t++)
            tmp[i][j] += G[i][t] * h_w[((k*C+c)*3+t)*3+j];
        for(int i=0;i<4;i++) for(int j=0;j<4;j++) for(int t=0;t<3;t++)
            Uc[i][j] += tmp[i][t] * GT[t][j];
        for(int i=0;i<4;i++) for(int j=0;j<4;j++)
            h_U[((k*C+c)*4+i)*4+j] = Uc[i][j];
    }
    
    float *d_inp, *d_U, *d_out;
    hipMalloc(&d_inp, in_size*sizeof(float));
    hipMalloc(&d_U, K*C*16*sizeof(float));
    hipMalloc(&d_out, out_size*sizeof(float));
    hipMemcpy(d_inp, h_inp, in_size*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_U, h_U, K*C*16*sizeof(float), hipMemcpyHostToDevice);
    
    dim3 block(8, 8);  // 64 threads
    dim3 grid((OW+7)/8, (OH+7)/8, K);
    printf("Grid: %dx%dx%d, Block: %dx%d\n", grid.x, grid.y, grid.z, block.x, block.y);
    
    conv_wino_v3<<<grid,block>>>(d_inp, d_U, d_out, C, H, W, K);
    hipDeviceSynchronize();
    
    const int ITERS=100;
    hipEvent_t start,stop;
    hipEventCreate(&start); hipEventCreate(&stop);
    hipEventRecord(start);
    for(int i=0;i<ITERS;i++)
        conv_wino_v3<<<grid,block>>>(d_inp, d_U, d_out, C, H, W, K);
    hipEventRecord(stop);
    hipEventSynchronize(stop);
    float ms;
    hipEventElapsedTime(&ms, start, stop);
    ms/=ITERS;
    
    float *h_out=(float*)malloc(out_size*sizeof(float));
    hipMemcpy(h_out, d_out, out_size*sizeof(float), hipMemcpyDeviceToHost);
    
    double ops = 2.0 * K * OH * OW * C * 9;
    printf("Time: %.3f ms, GFLOPS: %.0f\n", ms, ops/(ms*1e6));
    
    // Compare with first few direct values
    printf("First 4 output: %.4f %.4f %.4f %.4f (should != 0)\n",
           h_out[0], h_out[1], h_out[2], h_out[3]);
    
    // Save
    FILE* f = fopen("/tmp/conv_wino_v3.bin", "wb");
    int hdr[9]={N,C,H,W,K,3,3,0,1};
    fwrite(hdr,sizeof(int),9,f);
    fwrite(h_inp,sizeof(float),in_size,f);
    fwrite(h_w,sizeof(float),w_size,f);
    fwrite(h_out,sizeof(float),out_size,f);
    fclose(f);
    printf("Saved. Verify: python3 verify_any.py /tmp/conv_wino_v3.bin\n");
    
    hipFree(d_inp);hipFree(d_U);hipFree(d_out);
    free(h_inp);free(h_w);free(h_U);free(h_out);
    hipEventDestroy(start);hipEventDestroy(stop);
    return 0;
}
