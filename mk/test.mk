# `make test` and the tree-wide checks.

# Collector cadence for gc-stress-test. --gc-stress collects on every
# allocation, which is quadratic; N=5000 runs tests/lang in 9.6s against 1.09s
# plain. jaicv allocates far harder, so it runs ten times coarser.
GC_STRESS_EVERY       ?= 5000
JAICV_GC_STRESS_EVERY ?= 50000

.PHONY: test gc-stress-test check fmt fmt-check fmt-roundtrip bench-smoke

# run_tests.sh runs the bytecode verifier itself as its first layer, so the
# run ends in one summary.
test: $(GATES) check $(TARGET) $(UNIT_BINS)
	@for bin in $(UNIT_RUN); do $$bin || exit 1; done
	@./scripts/run_tests.sh
	@./scripts/bench/bench_smoke.sh
	@$(MAKE) --no-print-directory fmt-roundtrip
	@$(MAKE) --no-print-directory gc-stress-test

# One invocation per suite: running them together keeps every suite's modules
# alive, so each collection walks all of them (463s together, 144s apart).
# test_against_opencv.jai is left out; test_reachable.jai reaches every op it
# does.
gc-stress-test: $(TARGET)
	@for suite in tests/lang tests/stdlib tests/checker \
	              packages/jaiplot/tests packages/jaitensor/tests \
	              packages/jailearn/tests; do \
	    out=$$(JAITHON_PATH=$(CURDIR)/lib ./$(TARGET) test \
	             --gc-stress=$(GC_STRESS_EVERY) "$$suite" 2>&1); \
	    status=$$?; \
	    if [ $$status -ne 0 ]; then printf '%s\n' "$$out"; exit $$status; fi; \
	    printf '%s  %s\n' "$$(printf '%s\n' "$$out" | tail -1)" "$$suite"; \
	  done
	@out=$$(JAITHON_PATH=$(CURDIR)/lib ./$(TARGET) test \
	          --gc-stress=$(JAICV_GC_STRESS_EVERY) \
	          packages/jaicv/tests/test_reachable.jai \
	          packages/jaicv/tests/test_jaicv.jai 2>&1); \
	  status=$$?; \
	  if [ $$status -ne 0 ]; then printf '%s\n' "$$out"; exit $$status; fi; \
	  printf '%s\n' "$$out" | tail -1

# Type-checks every file, including code no test reaches.
check: package-check $(TARGET)
	@./$(TARGET) check lib tests/lang tests/stdlib tests/checker tests/bench examples packages

fmt: $(TARGET)
	@./$(TARGET) fmt lib tests examples packages

# Writes nothing; fails on the first non-canonical line of each file.
fmt-check: $(TARGET)
	@./$(TARGET) fmt --check lib tests examples packages

# Parses, formats and re-parses every source, and fails if the tree changed:
# catches a printer that drops something (it once deleted every decorator).
fmt-roundtrip: $(TARGET)
	@JAITHON_PATH=$(CURDIR)/lib ./$(TARGET) run scripts/gate/fmt_roundtrip.jai

# Every benchmark, once, at the smallest level.
bench-smoke: $(TARGET)
	@./scripts/bench/bench_smoke.sh
