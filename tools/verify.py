"""Verify any HIP Conv kernel output against PyTorch"""
import torch
import torch.nn.functional as F
import numpy as np
import sys

path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/conv_tiled_data.bin'

with open(path, 'rb') as f:
    header = np.frombuffer(f.read(9 * 4), dtype=np.int32)
    N, C, H, W, K, R, S, pad, stride = header

    total_in = N * C * H * W
    total_w = K * C * R * S
    OH = (H + 2 * pad - R) // stride + 1
    OW = (W + 2 * pad - S) // stride + 1
    total_out = N * K * OH * OW

    inp_data = np.frombuffer(f.read(total_in * 4), dtype=np.float32)
    w_data = np.frombuffer(f.read(total_w * 4), dtype=np.float32)
    out_data = np.frombuffer(f.read(total_out * 4), dtype=np.float32)

inp = torch.tensor(inp_data).reshape(N, C, H, W)
w = torch.tensor(w_data).reshape(K, C, R, S)
hip_out = torch.tensor(out_data).reshape(N, K, OH, OW)

with torch.no_grad():
    ref = F.conv2d(inp, w, padding=pad, stride=stride)

diff = (hip_out - ref).abs()
max_diff = diff.max().item()
mean_diff = diff.mean().item()
print(f"Shape: {N}x{K}x{OH}x{OW}")
print(f"Max abs diff: {max_diff:.8f}")
print(f"Mean abs diff: {mean_diff:.8f}")
print(f"Ref values: min={ref.min().item():.4f}, max={ref.max().item():.4f}")
print(f"HIP values: min={hip_out.min().item():.4f}, max={hip_out.max().item():.4f}")

# Find worst mismatch
worst_idx = diff.argmax().item()
worst_pos = np.unravel_index(worst_idx, diff.shape)
print(f"\nWorst mismatch at {worst_pos}:")
print(f"  Ref: {ref.flatten()[worst_idx]:.4f}")
print(f"  HIP: {hip_out.flatten()[worst_idx]:.4f}")

if max_diff < 1e-4:
    print("\n>>> PASS")
elif max_diff < 1.0:
    print(f"\n>>> WARNING: Small errors detected (max={max_diff:.6f})")
else:
    print(f"\n>>> FAIL: Large errors detected")
