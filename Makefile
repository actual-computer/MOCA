# nemotron-metal: one `make` builds everything (toks submodule, Metal library, engine); `make test` runs the
# no-GPU-weights checks. Engine-only targets: make -C engine [METAL=0], make -C metal.
.PHONY: all engine metal toks cpu test test-tiny test-toks test-cli test-serve test-rollback check-verbatim clean submodules

all: engine qwen

.PHONY: qwen test-qwen
QWEN_IMAGE ?= $(CURDIR)/cua-eval/traces/live_ref/task03_step0.png
qwen: toks
	$(MAKE) -C engine/q38 qrun

test-qwen: qwen
	bash bench/gpulock.sh ./engine/q38/qrun "$(HOME)/Library/Application Support/actual/models" Q4_K_M rollback
	$(MAKE) -C engine/q38 gate QUANT=Q4_K_M
	$(MAKE) -C engine/q38 gate QUANT=Q8_0
	cd engine/q38 && bash ../../bench/gpulock.sh bash vision-gold.sh "$(QWEN_IMAGE)"

submodules:
	@test -f third_party/toks/Makefile || git submodule update --init --recursive

toks: submodules
	$(MAKE) -C third_party/toks build/macos-arm64/libtoks.a build/macos-arm64/libtoks_img.a

metal:
	$(MAKE) -C metal

engine: toks metal
	$(MAKE) -C engine METAL=1

cpu: toks   # CPU-only engine (engine/m5-cpu), no Metal
	$(MAKE) -C engine METAL=0

# test: tiny golden model (CPU kernels; generated once with uv+torch+transformers into engine/test/tiny, or point
# TINY at an existing copy), toks parity on the 8 gate prompts (skipped without the checkpoint tokenizer), CLI
# argument/hardware checks, license verbatim check, and the spec-rollback test once it lands (tests/rollback.sh).
TINY ?= engine/test/tiny
test: all test-tiny test-toks test-cli check-verbatim test-rollback
	./engine/q38/qrun tiny
	@echo "make test: all passed"

test-tiny: engine
	@if [ ! -f $(TINY)/model.bin ]; then $(MAKE) -C engine test/tiny/model.bin; fi
	./engine/build/test_tiny $(TINY)

test-toks: engine
	@python3 tests/toks_smoke.py; rc=$$?; [ $$rc = 0 ] || [ $$rc = 77 ]

# Public macOS CI runs test-cli; keep the Python checks standalone elsewhere.
ifeq ($(shell uname -s),Darwin)
.PHONY: test-qwen-image
test-qwen-image: toks
	$(MAKE) -C engine/q38 test-image

test-cli: test-qwen-image
endif
test-cli:
	python3 tests/cli_smoke.py

check-verbatim:
	python3 scripts/check-verbatim.py

test-rollback:
	@if [ -x tests/rollback.sh ]; then tests/rollback.sh; else echo "rollback test: not landed yet (tests/rollback.sh)"; fi

# needs real weights + an idle GPU (takes the shared GPU lock)
test-serve: engine
	bench/gpulock.sh python3 tests/serve_smoke.py --image cua-eval/traces/live_engine/task01_step0.png

clean:
	$(MAKE) -C engine clean
	$(RM) engine/q38/qrun engine/q38/qref engine/q38/qbench engine/q38/tri
	trash metal/build 2>/dev/null || true
