# Benchmarks, and the bare package names that select which suite runs.

.PHONY: bench jaitensor jaicv jainum jaiframe
bench: $(TARGET)
	@LEVEL="$(LEVEL)" ./scripts/bench/gpu_lock.sh ./scripts/bench/run_bench.sh $(filter jaitensor jaicv jainum jaiframe,$(MAKECMDGOALS))

jaitensor:
	@:

jaicv:
	@:

jainum:
	@:

jaiframe:
	@:

.PHONY: startup-cost
startup-cost: $(TARGET)
	@./scripts/dev/startup_cost.sh
