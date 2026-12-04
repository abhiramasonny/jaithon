# Sanitizer builds: `make asan` and `make ubsan` build their own tree and run the suite on it; `make tsan` runs the isolate tests and benches.

SAN_FLAGS_asan  := -DJAI_GC_VERIFY -fsanitize=address -fno-omit-frame-pointer
SAN_FLAGS_ubsan := -fsanitize=undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
SAN_FLAGS_tsan  := -fsanitize=thread -fno-omit-frame-pointer
TSAN_TESTS      := tests/stdlib/test_isolate.jai tests/stdlib/test_isolate_shared.jai tests/stdlib/test_thread.jai
TSAN_ENV        := TSAN_OPTIONS="suppressions=$(CURDIR)/tests/tsan.supp halt_on_error=1 second_deadlock_stack=1" \
                   JAITHON_PATH=$(CURDIR)/lib BENCH_LEVEL=easy

.PHONY: asan ubsan tsan
asan ubsan:
	@$(MAKE) --no-print-directory debug BUILD_ROOT=build-$@ TARGET=jaithon-$@ NATIVE_SPLIT=0 \
	    EXTRA_CFLAGS="-O1 $(SAN_FLAGS_$@)" EXTRA_LDFLAGS="$(SAN_FLAGS_$@)"
	@ASAN_OPTIONS=detect_leaks=0:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1 \
	    JAITHON=$(CURDIR)/jaithon-$@ ./scripts/run_tests.sh

tsan:
	@$(MAKE) --no-print-directory debug BUILD_ROOT=build-tsan TARGET=jaithon-tsan NATIVE_SPLIT=0 \
	    EXTRA_CFLAGS="-O1 $(SAN_FLAGS_tsan)" EXTRA_LDFLAGS="$(SAN_FLAGS_tsan)"
	@$(TSAN_ENV) ./jaithon-tsan test $(TSAN_TESTS)
	@for bench in tests/bench/isolate/*.jai; do \
	    $(TSAN_ENV) ./jaithon-tsan run "$$bench" || exit 1; \
	done

# The posix PNG and JPEG decoders under ASan and UBSan on mutated files (libjpeg needed for the JPEG half).
IMAGE_FUZZ_ROUNDS ?= 100000
.PHONY: image-fuzz
image-fuzz:
	@mkdir -p build-image-fuzz
	@$(CC) -O1 -g -DJAI_POSIX_CODECS -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	    -fno-omit-frame-pointer -Isrc tests/fuzz/image_codecs.c src/native/posix/png.c src/native/posix/jpeg.c \
	    -o build-image-fuzz/image_codecs -lz -lpthread -ldl
	@ASAN_OPTIONS=abort_on_error=1 build-image-fuzz/image_codecs $(IMAGE_FUZZ_ROUNDS)
