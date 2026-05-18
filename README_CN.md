# HIP Conv2d Kernel 优化 —— 从零到 INT8 量化

一步一步在 AMD GPU 上手写 Conv2d kernel 的完整经历。

从 naive 实现 (135 GFLOPS) 到 INT8 量化 kernel (1685 GFLOPS)。

## 硬件

| 组件 | 型号 |
|------|------|
| GPU | AMD Radeon RX 7900 GRE (16GB, RDNA3) |
| CPU | AMD Ryzen 9 9950X (16C/32T) |
| 系统 | Windows 11 + WSL2 (Ubuntu 22.04) |
| ROCm | 7.2.1 + ROCDXG (librocdxg) |
| PyTorch | 2.9.1+rocm7.2 (从 repo.radeon.com 安装) |

## 快速开始

```bash
export HSA_ENABLE_DXG_DETECTION=1

cd src
hipcc 02_block8_8x8.hip -o conv && ./conv

# 验证精度
python3 ../tools/verify.py /tmp/conv_*_data.bin
```

## 优化历程

| # | 文件 | 方法 | GFLOPS | 原理 |
|---|------|------|--------|------|
| 00 | `00_naive.hip` | 直接循环，无 tiling | 135 | 基线 |
| 01 | `01_tiled_4x4.hip` | shared memory tiling | 719 | 把数据缓存到片上 |
| 02 | `02_block8_8x8.hip` | 8×8 block (64线程) | **1709 🏆** | 填满 wavefront |
| 03 | `03_bigblock_16x8.hip` | 16×8 block (128线程) | 1724 | 边际递减 |
| 04 | `04_quant_int8_sim.hip` | INT8 量化模拟 | 1687 | 量化概念 |
| 05 | `05_quant_int8_real.hip` | 真正 INT8 权重存储 | 1685 | 省 4× 带宽 |
| 06 | `06_im2col_rocblas.hip` | im2col + rocBLAS | 2027 | 调用优化库 |
| 07 | `07_winograd.hip` | Winograd F(2,3) | 1003 | 算法优化 |

参考：PyTorch (MIOpen) 在同样输入上达到 **13,406 GFLOPS**。

## 关键发现

### 1. Occupancy 最重要
16线程 → 64线程带来了最大的单次提升 (5.3× → 12.6×)。填满一个 wavefront 让 GPU 能隐藏访存延迟。

### 2. 数据布局踩坑
花了一晚上 debug "hipblas bug"，最后发现是行主序/列主序的问题。BLAS 用列主序，PyTorch/C 用行主序。

### 3. 量化需要规模
在这个小 kernel 上（权重仅 72KB），INT8 的带宽优势体现不出来。权重几百 MB 时才有明显加速。

### 4. 算法 ≠ 性能
Winograd 理论减少 2.25× 乘法，但我们实现的版本比 direct conv 慢 (1003 vs 1709 GFLOPS)。MIOpen Winograd 能到 17327 GFLOPS——差距在于多年的调优。

## 目录结构

```
src/                    — 核心 kernel 源码
bench/                  — 基准测试
tools/                  — 验证工具
docs/                   — 参考文档
```

## License

MIT
