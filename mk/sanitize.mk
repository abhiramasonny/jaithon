# Sanitizer builds: `make asan` and `make ubsan` build their own tree and run the suite on it.

SAN_FLAGS_asan  := -DJAI_GC_VERIFY -fsanitize=address -fno-omit-frame-pointer
SAN_FLAGS_ubsan := -fsanitize=undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer

.PHONY: asan ubsan
asan ubsan:
	@$(MAKE) --no-print-directory debug BUILD_ROOT=build-$@ TARGET=jaithon-$@ NATIVE_SPLIT=0 \
	    EXTRA_CFLAGS="-O1 $(SAN_FLAGS_$@)" EXTRA_LDFLAGS="$(SAN_FLAGS_$@)"
	@ASAN_OPTIONS=detect_leaks=0:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1 \
	    JAITHON=$(CURDIR)/jaithon-$@ ./scripts/run_tests.sh
