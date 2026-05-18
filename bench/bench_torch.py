"""Benchmark PyTorch native Conv2d vs HIP kernels"""
import torch
import torch.nn.functional as F
import time

N, C, H, W = 1, 32, 128, 128
K, R, S = 64, 3, 3
pad, stride = 1, 1
OH = (H + 2 * pad - R) // stride + 1
OW = (W + 2 * pad - S) // stride + 1

# Random data
torch.manual_seed(42)
inp = torch.randn(N, C, H, W, device='cuda')
w = torch.randn(K, C, R, S, device='cuda')

# Warmup
for _ in range(20):
    out = F.conv2d(inp, w, padding=pad, stride=stride)
torch.cuda.synchronize()

# Timed
ITERS = 500
start = time.time()
for _ in range(ITERS):
    out = F.conv2d(inp, w, padding=pad, stride=stride)
torch.cuda.synchronize()
end = time.time()

avg_ms = (end - start) / ITERS * 1000
ops = 2.0 * N * K * OH * OW * C * R * S  # FLOPs
gflops = ops / (avg_ms * 1e6)

print(f"PyTorch F.conv2d")
print(f"  Input: {N}x{C}x{H}x{W}, Weight: {K}x{C}x{R}x{S}")
print(f"  Output: {N}x{K}x{OH}x{OW}")
print(f"  Avg time: {avg_ms:.3f} ms")
print(f"  GFLOPS:   {gflops:.2f}")
print()

# Also try with different input sizes
for scale, tag in [(64, "small"), (128, "medium"), (256, "large")]:
    H2, W2 = scale, scale
    OH2 = (H2 + 2 * pad - R) // stride + 1
    OW2 = (W2 + 2 * pad - S) // stride + 1
    inp2 = torch.randn(N, C, H2, W2, device='cuda')
    
    for _ in range(10):
        out2 = F.conv2d(inp2, w, padding=pad, stride=stride)
    torch.cuda.synchronize()
    
    start2 = time.time()
    for _ in range(ITERS):
        out2 = F.conv2d(inp2, w, padding=pad, stride=stride)
    torch.cuda.synchronize()
    end2 = time.time()
    
    avg2 = (end2 - start2) / ITERS * 1000
    ops2 = 2.0 * N * K * OH2 * OW2 * C * R * S
    gflops2 = ops2 / (avg2 * 1e6)
    print(f"  {tag:6s} ({H2}x{W2}): {avg2:.3f} ms, {gflops2:.2f} GFLOPS")
