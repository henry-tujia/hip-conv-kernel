# HIP Conv2d Kernel Optimization — From Zero to INT8

A step-by-step journey writing a Conv2d kernel on AMD GPU (RX 7900 GRE + ROCm 7.2 + WSL2).

Start with a naive kernel at 135 GFLOPS, end with an INT8 quantized kernel at 1685 GFLOPS.

## Hardware

| Component | Spec |
|-----------|------|
| GPU | AMD Radeon RX 7900 GRE (16GB VRAM, RDNA3) |
| CPU | AMD Ryzen 9 9950X (16C/32T) |
| OS | Windows 11 + WSL2 (Ubuntu 22.04) |
| ROCm | 7.2.1 with ROCDXG (librocdxg) |
| PyTorch | 2.9.1+rocm7.2 (from repo.radeon.com) |

## Quick Start

```bash
export HSA_ENABLE_DXG_DETECTION=1

# Build and run a kernel
cd src
hipcc 02_block8_8x8.hip -o conv && ./conv

# Verify against PyTorch reference
python3 ../tools/verify.py /tmp/conv_*_data.bin

# Benchmark PyTorch reference
python3 ../bench/bench_torch.py
```

## Optimization Journey

Each step is a separate file with a clear motivation:

| # | File | Method | GFLOPS | Principle |
|---|------|--------|--------|-----------|
| 00 | `00_naive.hip` | Direct loop, no tiling | 135 | Baseline |
| 01 | `01_tiled_4x4.hip` | Shared memory tiling (4×4) | 719 | Cache data on-chip |
| 02 | `02_block8_8x8.hip` | 8×8 block (64 threads) | **1709** 🏆 | Fill one wavefront |
| 03 | `03_bigblock_16x8.hip` | 16×8 block (128 threads) | 1724 | Diminishing returns |
| 04 | `04_quant_int8_sim.hip` | INT8 simulation (FP32 compute) | 1687 | Quantization concept |
| 05 | `05_quant_int8_real.hip` | True INT8 weights in memory | 1685 | 4× less bandwidth |
| 06 | `06_im2col_rocblas.hip` | im2col + rocBLAS GEMM | 2027 | Use optimized library |
| 07 | `07_winograd.hip` | Winograd F(2,3) | 1003 | Algorithm optimization |

Reference: PyTorch (MIOpen backend) reaches **13,406 GFLOPS** on the same input.

## Key Learnings

### 1. Occupancy is King

Going from 16 threads (4×4 tile) to 64 threads (8×8 tile) gave the biggest single gain (5.3× → 12.6×). Filling one full wavefront (64 threads) lets the GPU hide memory latency.

### 2. Data Layout Matters

We spent hours debugging a "hipblas bug" that turned out to be row-major vs column-major confusion. BLAS uses column-major; PyTorch/C uses row-major. Always verify with uniform data first.

### 3. Quantization Needs Scale

INT8 weight quantization on a 72KB weight tensor doesn't help because the kernel is compute-bound. For real gains, you need larger models where memory bandwidth dominates.

### 4. Algorithm ≠ Performance

Winograd reduces FLOPs by 2.25× but our implementation was slower than direct convolution (1003 vs 1709 GFLOPS). The transform overhead negated the benefit. MIOpen's Winograd reaches 17,327 GFLOPS — the difference is years of tuning, not algorithm choice.

## Files

```
src/                    — Kernel source files (numbered by step)
├── 00_naive.hip
├── 01_tiled_4x4.hip
├── 02_block8_8x8.hip   ← Best FP32 (1709 GFLOPS)
├── 03_bigblock_16x8.hip
├── 04_quant_int8_sim.hip
├── 05_quant_int8_real.hip ← Best INT8 (1685 GFLOPS)
├── 06_im2col_rocblas.hip  ← im2col + rocBLAS (2027 GFLOPS)
└── 07_winograd.hip

bench/                  — Benchmark scripts
├── bench_torch.py          — PyTorch F.conv2d benchmark
└── bench_miopen.hip        — Direct MIOpen benchmark

tools/                  — Verification scripts
└── verify.py               — Compare kernel output vs PyTorch

docs/                   — Reference material
├── hipblas_correct_test.cpp  — BLAS column-major demo
└── bug_report_hipblas_rocdxg.cpp  — hipblas test suite
```

## Environment Setup

The full setup guide is in the [wiki](https://github.com/ROCm/librocdxg) (or see the AMD ROCDXG docs).

Key steps:
1. Install AMD Adrenalin 26.2.2+ on Windows
2. Compile librocdxg from source in WSL
3. Install PyTorch from `repo.radeon.com` (not pytorch.org)
4. Delete `libhsa-runtime64.so` from the torch/lib/ directory
5. Set `HSA_ENABLE_DXG_DETECTION=1`

## License

MIT
