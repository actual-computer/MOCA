MODELS ?= $(HOME)/Library/Application Support/actual/models
REFERENCE ?= $(HOME)/Repos/actual-cpp-bench
QUANT ?= Q4_K_M
CFLAGS = -O3 -Wall -Wextra -fobjc-arc
LDLIBS = -framework Foundation -framework Metal
LOCK = bash ../../bench/gpulock.sh
.PHONY: gate bench
qrun: run.m prof.inc checks.inc gguf.c gguf.h prompt.inc mtp.inc chat.inc vision.inc vision.metal mpp.metal quant.metal decode.metal prefill.metal
	clang $(CFLAGS) run.m gguf.c -I../../third_party/toks/include ../../third_party/toks/build/macos-arm64/libtoks_img.a ../../third_party/toks/build/macos-arm64/libtoks.a $(LDLIBS) -o $@
qref: reference.cpp
	clang++ -std=c++17 -I$(REFERENCE)/include -I$(REFERENCE)/ggml/include $< -L$(REFERENCE)/build/bin -Wl,-rpath,$(REFERENCE)/build/bin -lllama -lggml -o $@
qbench: bench.m gguf.c gguf.h quant.metal
	clang $(CFLAGS) bench.m gguf.c $(LDLIBS) -o $@
gate: qrun qref
	$(LOCK) uv run --no-project --with numpy python gate.py "$(MODELS)" $(QUANT) ./qrun ./qref
bench: qbench
	$(LOCK) ./qbench "$(MODELS)"/qwen3.8*00001*.gguf
