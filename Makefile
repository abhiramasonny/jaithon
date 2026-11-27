# Jaithon build. `make help` lists the targets; the rules live in mk/.

TARGET      := jaithon
# Concurrent builds must not share a tree: give each its own BUILD_ROOT and
# TARGET, e.g. `make debug BUILD_ROOT=build-x TARGET=jaithon-x`.
BUILD_ROOT  ?= build
BUILD       := $(BUILD_ROOT)
PREFIX      ?= /usr/local

# Explicit, because the first rule in the file would otherwise become the
# default and a bare `make` could silently build nothing.
.DEFAULT_GOAL := all

# Order matters: each file uses variables the ones before it define.
include mk/config.mk
include mk/sources.mk
include mk/build.mk
include mk/native.mk
include mk/gates.mk
include mk/unit.mk
include mk/seed.mk
include mk/test.mk
include mk/bench.mk
include mk/jitdev.mk
include mk/install.mk

.PHONY: help
help:
	@echo "build    all (default), debug, release, install, uninstall, clean, distclean"
	@echo "test     test, check, fmt, fmt-check, fmt-roundtrip, gc-stress-test, bench-smoke"
	@echo "gates    $(GATES)"
	@echo "bench    bench [jaitensor|jaicv|jainum|jaiframe] (LEVEL=easy|medium|hard), startup-cost"
	@echo "seed     reseed, seed-check, fixpoint-check, pgo-train, workspace-sync"
	@echo "jit      jit-test, jit-coverage, jit-compile-check, jit-split-check, kind-fuzz, jit-fuzz, match-fuzz, dictfmt-fuzz, flow-fuzz"
