# install, uninstall, clean.

.PHONY: install uninstall clean distclean

install: package-check $(TARGET)
	@install -d $(DESTDIR)$(PREFIX)/bin
	@install -m 755 $(TARGET) $(DESTDIR)$(PREFIX)/bin/$(TARGET)
ifeq ($(NATIVE_SPLIT),1)
	@install -d $(DESTDIR)$(PREFIX)/lib/jaithon
	@while read -r dylib file; do \
	    install -m 755 "$$dylib" "$(DESTDIR)$(PREFIX)/lib/jaithon/$$file" || exit 1; \
	  done <$(NATIVE_LIST)
endif
	@install -d $(DESTDIR)$(PREFIX)/share/jaithon
	@cp -R lib $(DESTDIR)$(PREFIX)/share/jaithon/
	@cp -R packages $(DESTDIR)$(PREFIX)/share/jaithon/
	@echo "installed to $(DESTDIR)$(PREFIX)"

uninstall:
	@rm -f $(DESTDIR)$(PREFIX)/bin/$(TARGET)
	@rm -rf $(DESTDIR)$(PREFIX)/lib/jaithon
	@rm -rf $(DESTDIR)$(PREFIX)/share/jaithon

clean:
ifeq ($(NATIVE_SPLIT),1)
	@if [ -s $(NATIVE_LIST) ]; then \
	    while read -r dylib file; do rm -f "$(dir $(TARGET))$$file"; done <$(NATIVE_LIST); fi
endif
	@rm -rf $(BUILD_ROOT) $(TARGET) $(TARGET).dSYM
	@find . -name '__jaicache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

distclean: clean
	@rm -rf build build-* jaithon jaithon-* *.dSYM
	@rm -rf docs/api
	@rm -f *.ppm .DS_Store
	@echo "  CLEAN   removed every build tree, binary and generated artefact"
