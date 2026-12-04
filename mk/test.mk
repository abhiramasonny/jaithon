# `make test` and the tree-wide checks.

GC_STRESS_EVERY       ?= 5000
JAICV_GC_STRESS_EVERY ?= 50000

.PHONY: test gc-stress-test gc-incremental-test check fmt fmt-check fmt-roundtrip bench-smoke

test: $(GATES) check $(TARGET) $(UNIT_BINS)
	@for bin in $(UNIT_RUN); do $$bin || exit 1; done
	@./scripts/run_tests.sh
	@./scripts/bench/bench_smoke.sh
	@$(MAKE) --no-print-directory fmt-check
	@$(MAKE) --no-print-directory fmt-roundtrip
	@$(MAKE) --no-print-directory gc-stress-test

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

GC_INC_BIN ?= $(CURDIR)/$(TARGET)

gc-incremental-test: $(TARGET)
	@JAITHON_GC_INCREMENTAL_STRESS=1 JAITHON=$(GC_INC_BIN) ./scripts/run_tests.sh

check: package-check $(TARGET)
	@./$(TARGET) check lib tests/lang tests/stdlib tests/checker tests/bench tests/baremetal examples tools packages

fmt: $(TARGET)
	@./$(TARGET) fmt lib tests examples tools packages

fmt-check: $(TARGET)
	@./$(TARGET) fmt --check lib tests examples tools packages

fmt-roundtrip: $(TARGET)
	@JAITHON_PATH=$(CURDIR)/lib ./$(TARGET) run scripts/gate/fmt_roundtrip.jai

bench-smoke: $(TARGET)
	@./scripts/bench/bench_smoke.sh
