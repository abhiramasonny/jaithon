# The bootstrap seed, and the workspace and package wiring around it.

.PHONY: reseed
reseed: $(TARGET)
	@echo "  SEED    populating __jaicache__"
	@find lib -name '__jaicache__' -type d -exec rm -rf {} + 2>/dev/null || true
	@JAITHON_PATH=$(CURDIR)/lib ./$(TARGET) run scripts/gate/seed_touch.jai >/dev/null 2>&1 || true
	@python3 scripts/dev/gen_seed.py lib boot/seed.c --manifest boot/seed.manifest lib
	@$(MAKE) --no-print-directory
	@echo "  SEED    warming __jaicache__"
	@JAITHON_PATH=$(CURDIR)/lib ./$(TARGET) --front=jai run scripts/gate/seed_touch.jai >/dev/null 2>&1 || true
	@$(MAKE) --no-print-directory fixpoint-check
	@$(MAKE) --no-print-directory seed-check

.PHONY: seed-check
seed-check: $(TARGET)
	@scripts/gate/seed_check.sh

.PHONY: fixpoint-check
fixpoint-check: $(TARGET)
	@scripts/gate/fixpoint_check.sh $(if $(PATHS),$(PATHS),lib/std)

.PHONY: package-check workspace-sync
workspace-sync:
	@python3 scripts/dev/sync_workspace.py

package-check: workspace-sync
	@python3 scripts/gate/check_packages.py

.PHONY: pgo-train
pgo-train:
	@scripts/dev/pgo_train.sh
