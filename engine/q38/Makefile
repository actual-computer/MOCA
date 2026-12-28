MODELS ?= $(HOME)/Library/Application Support/actual/models
REFERENCE ?= $(HOME)/Repos/actual-cpp-bench
QUANT ?= Q4_K_M
CFLAGS = -O3 -Wall -Wextra -fobjc-arc
LDLIBS = -framework Foundation -framework Metal
LOCK = bash ../../bench/gpulock.sh
.PHONY: gate bench test-image
.DEFAULT_GOAL := qrun
test-image:
	@set -e; bin=$$(mktemp ./image-test.XXXXXX); trap 'trash "$$bin"' EXIT; \
	clang -Wall -Wextra image-test.c -I../../third_party/toks/include ../../third_party/toks/build/macos-arm64/libtoks_img.a -o "$$bin"; \
	"$$bin"; \
	if MOCA_QWEN_IMAGE_TOKENS=8193 "$$bin" 4096; then exit 1; else test $$? = 2; fi; \
	if "$$bin" 3; then exit 1; else test $$? = 2; fi
qrun: run.m prof.inc checks.inc gguf.c gguf.h prompt.inc mtp.inc chat.inc image.h vision.inc vision.metal mpp.metal quant.metal decode.metal prefill.metal
	clang $(CFLAGS) run.m gguf.c -I../../third_party/toks/include ../../third_party/toks/build/macos-arm64/libtoks_img.a ../../third_party/toks/build/macos-arm64/libtoks.a $(LDLIBS) -o $@
tri: tri.m tri.inc tri.metal qrun
	clang $(CFLAGS) tri.m gguf.c -I../../third_party/toks/include ../../third_party/toks/build/macos-arm64/libtoks_img.a ../../third_party/toks/build/macos-arm64/libtoks.a $(LDLIBS) -o $@
qref: reference.cpp
	clang++ -std=c++17 -I$(REFERENCE)/include -I$(REFERENCE)/ggml/include $< -L$(REFERENCE)/build/bin -Wl,-rpath,$(REFERENCE)/build/bin -lllama -lggml -o $@
qbench: bench.m gguf.c gguf.h quant.metal
	clang $(CFLAGS) bench.m gguf.c $(LDLIBS) -o $@
gate: qrun qref
	$(LOCK) uv run --no-project --with numpy python gate.py "$(MODELS)" $(QUANT) ./qrun ./qref
bench: qbench
	$(LOCK) ./qbench "$(MODELS)"/qwen3.8*00001*.gguf
