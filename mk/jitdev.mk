# Working ON the JIT: coverage, decline censuses, fuzzers, split checks.

KIND_FUZZ_WARM ?= 3000
FUZZ_COUNT ?= 400
FUZZ_WARM  ?= 1500
MATCH_FUZZ_COUNT   ?= 200
DICTFMT_FUZZ_COUNT ?= 400
FLOW_FUZZ_COUNT    ?= 200


.PHONY: jit-coverage
jit-coverage: $(TARGET)
	@./scripts/dev/jit_coverage.sh

.PHONY: jit-declines-check
jit-declines-check:
	@./scripts/dev/jit_declines.sh check

.PHONY: jit-compile-check
jit-compile-check: $(TARGET)
	@python3 scripts/gate/jit_compile_check.py

.PHONY: jit-split-check
jit-split-check:
	@./scripts/gate/jit_split_check.sh

.PHONY: kind-fuzz
kind-fuzz: $(TARGET)
	@python3 tests/fuzz/kind_mutation.py --warm $(KIND_FUZZ_WARM)
	@python3 tests/fuzz/iter_mutation.py --warm $(KIND_FUZZ_WARM)

.PHONY: jit-fuzz
jit-fuzz: $(TARGET)
	@python3 tests/fuzz/differential.py --count $(FUZZ_COUNT) \
	    --warm $(FUZZ_WARM)

TIER_FUZZ_COUNT ?= 150

.PHONY: tier-fuzz
tier-fuzz: $(TARGET)
	@python3 tests/fuzz/tier_differential.py --count $(TIER_FUZZ_COUNT)

.PHONY: match-fuzz
match-fuzz: $(TARGET)
	@python3 tests/fuzz/match_differential.py --count $(MATCH_FUZZ_COUNT)

.PHONY: dictfmt-fuzz
dictfmt-fuzz: $(TARGET)
	@python3 tests/fuzz/dictfmt_differential.py --count $(DICTFMT_FUZZ_COUNT)

.PHONY: flow-fuzz
flow-fuzz: $(TARGET)
	@python3 tests/fuzz/control_flow.py --count $(FLOW_FUZZ_COUNT)

.PHONY: jit-census
jit-census: $(TARGET)
	@./scripts/dev/jit_census.sh
