# The static gates: pure text, no compiler, cheap enough to be unconditional.

.PHONY: opcode-check
opcode-check:
	@python3 scripts/gate/opcode_table_check.py

.PHONY: layer-check
layer-check:
	@python3 scripts/gate/layer_check.py

.PHONY: exports-check
exports-check:
	@python3 scripts/gate/exports_reachable_check.py

.PHONY: import-check
import-check:
	@python3 scripts/import_names_check.py

.PHONY: linkage-check
linkage-check: $(OBJS)
	@python3 scripts/gate/dead_code_check.py --build $(BUILD)

.PHONY: opstats-check
opstats-check:
	@./scripts/gate/opstats_check.sh

.PHONY: linetable-check
linetable-check:
	@./scripts/gate/linetable_golden.sh check

.PHONY: jit-fusion-check
jit-fusion-check:
	@python3 scripts/gate/jit_fusion_check.py

.PHONY: kind-tag-check
kind-tag-check:
	@python3 scripts/gate/kind_tag_check.py

.PHONY: switch-doc-check
switch-doc-check:
	@python3 scripts/gate/switch_doc_check.py

.PHONY: seed-closure-check
seed-closure-check:
	@python3 scripts/gate/seed_closure_check.py

.PHONY: branch-table-check
branch-table-check:
	@python3 scripts/gate/branch_table_check.py

.PHONY: method-surface-check
method-surface-check: $(TARGET)
	@JAITHON=$(CURDIR)/$(TARGET) python3 scripts/gate/method_surface_check.py

.PHONY: jaic-wire-check
jaic-wire-check:
	@python3 scripts/gate/jaic_wire_check.py

.PHONY: field-kind-check
field-kind-check:
	@python3 scripts/gate/field_kind_check.py

.PHONY: chunk-cfg-test
chunk-cfg-test: $(BUILD)/chunk_cfg
	@$(BUILD)/chunk_cfg

GATES := package-check opcode-check exports-check layer-check kind-tag-check \
         switch-doc-check seed-closure-check jaic-wire-check field-kind-check \
         linkage-check import-check jit-fusion-check branch-table-check \
         method-surface-check
