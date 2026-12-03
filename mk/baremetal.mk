# Cortex-M7 bring-up: `make baremetal-test` builds the firmware demos and runs them in QEMU.

.PHONY: baremetal-test
baremetal-test: $(TARGET)
	@./scripts/baremetal/test.sh
