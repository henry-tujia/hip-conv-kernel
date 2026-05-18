# 从零写一个 AMD GPU Conv2d Kernel：优化历程与踩坑记录

## 为什么做这个

我是做 LLM 量化和 ONNX 导出的，一直在 PyTorch 层面工作，对 GPU 上"计算到底怎么发生的"是黑盒。想通过手写一个 Conv kernel 来理解从数学到硬件的映射。

机器是 AMD Radeon RX 7900 GRE，核心挑战是 WSL2 + ROCDXG（AMD 的新 WSL GPU 透传方案）这个较新的环境有不少坑。

## 优化路线

从最朴素的想法出发，一步步加速：

### Step 0: Naive 实现 (135 GFLOPS)

每个线程算一个输出点。最直接的想法，但完全不利用 GPU 的缓存结构。

### Step 1: Shared Memory Tiling (719 GFLOPS, +5.3×)

把输入数据分块加载到 shared memory（片上 SRAM），多个输出点共享同一块数据。这是 GPU 优化的第一课。

### Step 2: 填满 Wavefront (1709 GFLOPS, +12.6×)

Block 从 4×4 (16线程) 增大到 8×8 (64线程)，刚好填满一个 AMD wavefront。GPU 调度器能通过切换 wavefront 来隐藏访存延迟。**这是最大的单次提升。**

### Step 3: INT8 量化 (1685 GFLOPS)

把权重以 int8_t 类型存储，加载时反量化回 FP32 计算。概念正确，但在这个小规模下 4× 带宽节省没体现出来——因为 kernel 是计算瓶颈，不是显存瓶颈。

### Step 4: im2col + rocBLAS (2027 GFLOPS)

把卷积展开成矩阵乘，调 AMD 官方优化的 rocBLAS 库。在正确处理好行/列主序转换后，比手写 tiling 版本快 18%。

## 踩坑记录

### 坑 1: "hipblas 有 bug"

花了几个小时 debug hipblasSgemm，发现结果不对，怀疑是新 ROCDXG 驱动的问题。最后发现是**数据布局问题**——BLAS 用列主序（column-major），PyTorch/C 用行主序（row-major）。用全 1 数据测试时不会暴露这个 bug（因为所有值一样），用随机数据就暴露了。

教训：**在用库之前，先用最小测试验证数据布局。**

### 坑 2: Winograd 不如 Direct Conv

Winograd F(2,3) 理论上减少 2.25× 乘法次数，但我们的实现反而更慢。原因是输入变换和逆变换的加法开销抵消了乘法的减少。MIOpen 的 Winograd 能到 17327 GFLOPS——差距在数年的手写汇编调优，不是算法本身。

## 最终对比

| 方法 | GFLOPS | 备注 |
|------|--------|------|
| PyTorch (MIOpen) | **13,406** | 官方库，含自动调参 |
| im2col + rocBLAS | 2,027 | 正确处理好列主序后 |
| Direct Conv 8×8 | 1,709 | **最佳手写版本** 🏆 |
| INT8 量化 | 1,685 | 权重 4× 省带宽 |
| Winograd | 1,003 | 数学正确但实现未调优 |
| Naive | 135 | 基线 |

## 学到的东西

1. **Occupancy > 算法**：填满 wavefront 比切换算法收益大得多
2. **数据布局是万恶之源**：行主序/列主序的坑藏得很深
3. **量化需要规模**：小 kernel 上 INT8 没优势，大模型才有
4. **官方库是天花板**：不要试图超越 MIOpen，那是 AMD 团队几年的工作

## 代码

所有代码开源在 GitHub：https://github.com/.../hip-conv-kernel

每个优化步骤是一个独立文件，从 00_naive.hip 到 07_winograd.hip，clone 下来就能跑。
