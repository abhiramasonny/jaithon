# The C unit tests: one binary each, linking the VM's own objects against a
# single tests/vm/*.c.

VERIFY_OBJS := $(filter-out $(BUILD)/src/cli/main.o,$(OBJS))

$(BUILD)/verify_chunk: $(VERIFY_OBJS) tests/vm/verify_chunk.c | $(CC_STAMP)
	@echo "  CC      tests/vm/verify_chunk.c"
	@$(CC) $(CFLAGS) $(LDFLAGS) -o $@ tests/vm/verify_chunk.c \
	    $(VERIFY_OBJS) $(LIBS)

.PHONY: verify-test
verify-test: $(BUILD)/verify_chunk
	@$(BUILD)/verify_chunk

$(BUILD)/chunk_cfg: $(VERIFY_OBJS) tests/vm/chunk_cfg.c | $(CC_STAMP)
	@echo "  CC      tests/vm/chunk_cfg.c"
	@$(CC) $(CFLAGS) $(LDFLAGS) -o $@ tests/vm/chunk_cfg.c \
	    $(VERIFY_OBJS) $(LIBS)

$(BUILD)/crc32_equiv: $(VERIFY_OBJS) tests/vm/crc32_equiv.c | $(CC_STAMP)
	@echo "  CC      tests/vm/crc32_equiv.c"
	@$(CC) $(CFLAGS) $(LDFLAGS) -o $@ tests/vm/crc32_equiv.c \
	    $(VERIFY_OBJS) $(LIBS)

crc-test: $(BUILD)/crc32_equiv
	@$(BUILD)/crc32_equiv

$(BUILD)/chunk_caches: $(VERIFY_OBJS) tests/vm/chunk_caches.c | $(CC_STAMP)
	@echo "  CC      tests/vm/chunk_caches.c"
	@$(CC) $(CFLAGS) $(LDFLAGS) -o $@ tests/vm/chunk_caches.c \
	    $(VERIFY_OBJS) $(LIBS)

chunk-caches-test: $(BUILD)/chunk_caches
	@$(BUILD)/chunk_caches

$(BUILD)/fmt_memo: $(VERIFY_OBJS) tests/vm/fmt_memo.c | $(CC_STAMP)
	@echo "  CC      tests/vm/fmt_memo.c"
	@$(CC) $(CFLAGS) $(LDFLAGS) -o $@ tests/vm/fmt_memo.c \
	    $(VERIFY_OBJS) $(LIBS)

fmt-memo-test: $(BUILD)/fmt_memo
	@$(BUILD)/fmt_memo

$(BUILD)/linetable_ltv1: $(VERIFY_OBJS) tests/vm/linetable_ltv1.c | $(CC_STAMP)
	@echo "  CC      tests/vm/linetable_ltv1.c"
	@$(CC) $(CFLAGS) $(LDFLAGS) -o $@ tests/vm/linetable_ltv1.c \
	    $(VERIFY_OBJS) $(LIBS)

linetable-test: $(BUILD)/linetable_ltv1
	@$(BUILD)/linetable_ltv1

$(BUILD)/jit_arena: tests/vm/jit_arena.c src/vm/jit/jit_arena.c | $(CC_STAMP)
	@echo "  CC      $<"
	@$(CC) $(CFLAGS) -o $@ tests/vm/jit_arena.c src/vm/jit/jit_arena.c

$(BUILD)/jit_arm64: tests/vm/jit_arm64.c src/vm/jit/jit_arm64.c src/vm/jit/jit_arena.c | $(CC_STAMP)
	@echo "  CC      $<"
	@$(CC) $(CFLAGS) -o $@ tests/vm/jit_arm64.c src/vm/jit/jit_arm64.c src/vm/jit/jit_arena.c

$(BUILD)/field_natives: $(VERIFY_OBJS) tests/vm/field_natives.c | $(CC_STAMP)
	@echo "  CC      tests/vm/field_natives.c"
	@$(CC) $(CFLAGS) $(LDFLAGS) -o $@ tests/vm/field_natives.c \
	    $(VERIFY_OBJS) $(LIBS)

.PHONY: field-natives-test
field-natives-test: $(BUILD)/field_natives
	@$(BUILD)/field_natives

$(BUILD)/invoke_result_kind: $(VERIFY_OBJS) tests/vm/invoke_result_kind.c | $(CC_STAMP)
	@echo "  CC      tests/vm/invoke_result_kind.c"
	@$(CC) $(CFLAGS) $(LDFLAGS) -o $@ tests/vm/invoke_result_kind.c \
	    $(VERIFY_OBJS) $(LIBS)

.PHONY: invoke-result-test
invoke-result-test: $(BUILD)/invoke_result_kind
	@$(BUILD)/invoke_result_kind

$(BUILD)/shape_cache_gc: $(VERIFY_OBJS) tests/vm/shape_cache_gc.c | $(CC_STAMP)
	@echo "  CC      tests/vm/shape_cache_gc.c"
	@$(CC) $(CFLAGS) $(LDFLAGS) -o $@ tests/vm/shape_cache_gc.c \
	    $(VERIFY_OBJS) $(LIBS)

.PHONY: jit-test
jit-test: $(BUILD)/jit_arena $(BUILD)/jit_arm64
	@$(BUILD)/jit_arena
	@$(BUILD)/jit_arm64

UNIT_RUN  := $(addprefix $(BUILD)/,chunk_cfg crc32_equiv chunk_caches fmt_memo \
             linetable_ltv1 jit_arena jit_arm64 field_natives invoke_result_kind \
             shape_cache_gc)
UNIT_BINS := $(BUILD)/verify_chunk $(UNIT_RUN)
