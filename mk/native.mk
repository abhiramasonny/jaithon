# The split Apple images (NATIVE_SPLIT=1): the three dylibs, the generated
# trampolines the core calls them through, and placing them beside ./jaithon.

ifeq ($(NATIVE_SPLIT),1)

define PLACE_NATIVE_IMAGES
	@while read -r dylib file; do \
	    dest="$(dir $(TARGET))$$file"; \
	    cmp -s "$$dylib" "$$dest" || \
	      { cp "$$dylib" "$$dest.tmp" && mv -f "$$dest.tmp" "$$dest"; } || exit 1; \
	  done <$(NATIVE_LIST)
endef

.PHONY: native-images
all: native-images
native-images: $(TARGET)
	$(PLACE_NATIVE_IMAGES)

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
