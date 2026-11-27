# The split Apple images (NATIVE_SPLIT=1): the three dylibs, the generated
# trampolines the core calls them through, and placing them beside ./jaithon.

ifeq ($(NATIVE_SPLIT),1)

# Beside the binary under their UUID names, where the loader looks, so a copy
# like ./jaithon-base keeps finding the images it was built with. Renamed into
# place because a running process may have the old file mapped.
define PLACE_NATIVE_IMAGES
	@while read -r dylib file; do \
	    dest="$(dir $(TARGET))$$file"; \
	    cmp -s "$$dylib" "$$dest" || \
	      { cp "$$dylib" "$$dest.tmp" && mv -f "$$dest.tmp" "$$dest"; } || exit 1; \
	  done <$(NATIVE_LIST)
endef

# Also on every `make`, so an image deleted by hand comes back.
.PHONY: native-images
all: native-images
native-images: $(TARGET)
	$(PLACE_NATIVE_IMAGES)

# stubs.c compiled alone, with its non-Apple half switched on and nothing
# renamed, so its symbol table is the list of names. -flto would make the
# object bitcode, which the system nm cannot be relied on to read.
NATIVE_PROBE_CFLAGS := $(filter-out -MMD -MP -flto,$(CFLAGS))

$(NATIVE_GEN)/native.names: src/native/stubs.c src/native/native.h \
                            src/common/common.h scripts/dev/gen_native_bridge.sh
	@mkdir -p $(NATIVE_GEN)
	@echo "  GEN     $@"
	@$(CC) $(NATIVE_PROBE_CFLAGS) -DJAI_NATIVE_STUB_PROBE -c src/native/stubs.c -o $@.o
	@nm -gUj $@.o | sed -n 's/^_\(jai[A-Za-z0-9_]*\)$$/\1/p' >$@.tmp
	@rm -f $@.o
	@test -s $@.tmp || { echo "no native names in stubs.c" >&2; rm -f $@.tmp; exit 1; }
	@mv $@.tmp $@
	@sh scripts/dev/gen_native_bridge.sh $@ $(NATIVE_GEN)

# Rewritten by the rule above only when their text changes, so a stubs.c edit
# that adds no name recompiles nothing.
$(NATIVE_GEN)/native_list.h $(NATIVE_GEN)/native_rename.h $(NATIVE_GEN)/native_bridge.S: \
        $(NATIVE_GEN)/native.names
	@:

$(BUILD)/src/native/stubs.o: $(NATIVE_GEN)/native_rename.h
$(BUILD)/src/native/native_loader.o: $(NATIVE_GEN)/native_rename.h \
        $(NATIVE_GEN)/native_list.h $(NATIVE_TABLE)

$(NATIVE_DIR)/native_bridge.o: $(NATIVE_GEN)/native_bridge.S | $(CC_STAMP)
	@mkdir -p $(dir $@)
	@echo "  AS      $<"
	@$(CC) -c $< -o $@

# One rule per image. Every jai* name is exported, which is what the loader
# looks up; the rest of an image stays internal, so LTO may inline across its
# .m files freely. image.m -- the forwarders back into the core -- goes into
# each one.
define NATIVE_IMAGE_RULE
$$(NATIVE_DIR)/$(1).dylib: $$(patsubst %.m,$$(BUILD)/%.o,$$(NATIVE_SRCS_$(1)) src/native/apple/image.m)
	@mkdir -p $$(dir $$@)
	@echo "  LINK    $$@ ($$(BUILD_NAME))"
	@$$(CC) $$(LDFLAGS) $$(EXTRA_LDFLAGS) -dynamiclib \
	    -install_name @rpath/jaithon-native-$(1).dylib '-Wl,-exported_symbol,_jai*' \
	    -o $$@ $$^ $$(NATIVE_FW_$(1)) -lm -lpthread
endef
$(foreach i,$(NATIVE_IMAGES),$(eval $(call NATIVE_IMAGE_RULE,$(i))))

$(NATIVE_TABLE): $(NATIVE_DYLIBS) $(NATIVE_GEN)/native.names \
                 scripts/dev/gen_native_images.sh
	@sh scripts/dev/gen_native_images.sh $(NATIVE_GEN)/native.names $@ $(NATIVE_LIST) \
	    $(foreach i,$(NATIVE_IMAGES),$(i)=$(NATIVE_DIR)/$(i).dylib)
endif
