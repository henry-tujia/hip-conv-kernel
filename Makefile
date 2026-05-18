# Makefile for HIP Conv2d Kernel Tutorial
# Usage: make 00  — build and run naive kernel
#        make all — build and run all kernels

HSA_ENABLE_DXG_DETECTION=1
FLAGS = -O2

%:
	@echo "Building and running step $@..."
	cd src && hipcc $(FLAGS) $@_*.hip -o conv_$@ && cd .. && \
	HSA_ENABLE_DXG_DETECTION=1 src/conv_$@
	@echo "Verify: python3 tools/verify.py /tmp/conv_*_data.bin"

all:
	@for f in src/0*.hip; do \
		name=$$(basename $$f .hip); \
		echo "=== $$name ==="; \
		hipcc src/$$name.hip -o src/conv_$$name -O2 && \
		HSA_ENABLE_DXG_DETECTION=1 src/conv_$$name 2>&1 | grep -E "GFLOPS|Time"; \
	done
	@echo ""
	@echo "=== PyTorch Reference ==="
	@python3 bench/bench_torch.py 2>&1 | grep -E "GFLOPS"
	@echo ""
	@echo "All done. See src/ for per-file results."

verify:
	@python3 tools/verify.py /tmp/conv_*_data.bin

torch:
	@python3 bench/bench_torch.py

miopen:
	@hipcc bench/bench_miopen.hip -lMIOpen -o bench/bench_miopen && \
	 HSA_ENABLE_DXG_DETECTION=1 bench/bench_miopen

clean:
	rm -f src/conv_* bench/bench_miopen /tmp/conv_*_data.bin /tmp/conv_*_verify.bin

.PHONY: all verify torch miopen clean
