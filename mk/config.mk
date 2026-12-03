# Compiler, flags, platform probes and build type.

CC          ?= cc
UNAME_S     := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
  ifeq ($(origin CC),default)
    CC := $(if $(shell command -v clang),clang,cc)
  endif
endif

WARNINGS    := -Wall -Wextra -Wshadow -Wstrict-prototypes -Wmissing-prototypes \
               -Wpointer-arith -Wcast-align -Wwrite-strings -Wno-unused-parameter
STD         := -std=c11
BASE_CFLAGS := $(STD) $(WARNINGS) -I. -Isrc -I$(BUILD_ROOT) -MMD -MP -fno-common

RELEASE_CFLAGS := -O2 -DNDEBUG -fno-strict-aliasing -flto
DEBUG_CFLAGS   := -O0 -g3 -DJAI_DEBUG -fno-omit-frame-pointer

LDFLAGS  :=
LIBS     := -lm -lpthread -lz

EXTRA_CFLAGS  ?=
EXTRA_LDFLAGS ?=

ifeq ($(UNAME_S),Linux)
  LINUX_ARM_ARCH ?= -march=armv8.2-a+crc+crypto+fp16+dotprod+rcpc -mtune=cortex-a78
  BASE_CFLAGS += -D_GNU_SOURCE $(if $(filter aarch64,$(shell uname -m)),$(LINUX_ARM_ARCH))
  ifeq ($(CC),clang)
    LDFLAGS += -fuse-ld=lld
  endif
  LIBS += -ldl
endif

ifeq ($(UNAME_S),Darwin)
  ifeq ($(strip $(SDKROOT)),)
    export SDKROOT := $(shell xcrun --sdk macosx --show-sdk-path 2>/dev/null)
  endif
  APPLE_FRAMEWORKS := -framework Cocoa -framework Metal -framework QuartzCore \
            -framework MetalKit -framework Foundation \
            -framework MetalPerformanceShaders \
            -framework MetalPerformanceShadersGraph \
            -framework AVFoundation -framework CoreMedia -framework CoreVideo \
            -framework CoreML -framework Accelerate -framework ImageIO \
            -framework CoreGraphics -framework VideoToolbox
  NATIVE_SPLIT ?= $(if $(filter arm64,$(shell uname -m)),1,0)
  ifeq ($(NATIVE_SPLIT),1)
    ifneq ($(shell uname -m),arm64)
      $(error NATIVE_SPLIT=1 needs arm64: the generated trampolines are arm64 assembly)
    endif
    BASE_CFLAGS += -DJAI_NATIVE_SPLIT
  else
    LIBS += $(APPLE_FRAMEWORKS)
  endif
  FLAT_NAMESPACE ?= 1
  ifeq ($(FLAT_NAMESPACE),1)
    CORE_LDFLAGS := -Wl,-flat_namespace
    ifneq ($(wildcard $(SDKROOT)/usr/lib/system/libsystem_c.tbd),)
      CORE_LDFLAGS += -L$(SDKROOT)/usr/lib/system -lsystem_c
    endif
  endif
endif

HASH := \#
READLINE_PROBE := $(HASH)include <stdio.h>\n$(HASH)include <stdlib.h>\n \
  $(HASH)include <readline/readline.h>\n$(HASH)include <readline/history.h>\n \
  static char **complete(const char *text, int start, int end) {\n \
  (void)start; (void)end;\n rl_attempted_completion_over = 1;\n \
  return rl_completion_matches(text, 0);\n}\n \
  int main(void) {\n rl_readline_name = "jaithon";\n \
  rl_attempted_completion_function = complete;\n \
  using_history();\n stifle_history(1);\n \
  (void)read_history("");\n (void)write_history("");\n \
  (void)history_truncate_file("", 1);\n \
  rl_free_line_state();\n (void)rl_replace_line("", 0);\n rl_done = 1;\n \
  (void)rl_line_buffer;\n \
  char *line = readline("");\n add_history(line);\n free(line);\n \
  return 0;\n}\n

READLINE_PREFIXES := $(wildcard /opt/homebrew/opt/readline /usr/local/opt/readline)
READLINE_TRY := $(foreach p,$(READLINE_PREFIXES),'-I$(p)/include -L$(p)/lib -lreadline') \
                '-lreadline' '-lreadline -lncurses' '-lreadline -ltinfo' '-ledit'

READLINE_FLAGS := $(shell \
  dir=`mktemp -d 2>/dev/null` || exit 0; \
  printf '%b' '$(READLINE_PROBE)' >$$dir/probe.c; \
  for flags in $(READLINE_TRY); do \
    if $(CC) -o $$dir/probe $$dir/probe.c $$flags >/dev/null 2>&1; then \
      printf '%s' "$$flags"; break; \
    fi; \
  done; \
  rm -rf $$dir)

ifneq ($(READLINE_FLAGS),)
  BASE_CFLAGS += -DJAI_HAVE_READLINE $(filter -I%,$(READLINE_FLAGS))
  LDFLAGS     += $(filter -L%,$(READLINE_FLAGS))
  LIBS        += $(filter-out -I% -L%,$(READLINE_FLAGS))
endif

CODEC_PROBE_zstd := $(HASH)include <zstd.h>\nint main(void) { return (int)ZSTD_versionNumber(); }\n
CODEC_PROBE_lz4  := $(HASH)include <lz4frame.h>\nint main(void) { return (int)LZ4F_getVersion(); }\n

define codec_probe
$(shell \
  dir=`mktemp -d 2>/dev/null` || exit 0; \
  printf '%b' '$(CODEC_PROBE_$(1))' >$$dir/probe.c; \
  for flags in $(foreach p,$(wildcard /opt/homebrew/opt/$(1) /usr/local/opt/$(1)),'-I$(p)/include -L$(p)/lib -l$(2)') '-l$(2)'; do \
    if $(CC) -o $$dir/probe $$dir/probe.c $$flags >/dev/null 2>&1; then \
      printf '%s' "$$flags"; break; \
    fi; \
  done; \
  rm -rf $$dir)
endef

ZSTD_FLAGS := $(call codec_probe,zstd,zstd)
LZ4_FLAGS  := $(call codec_probe,lz4,lz4)

ifneq ($(ZSTD_FLAGS),)
  BASE_CFLAGS += -DJAI_HAVE_ZSTD $(filter -I%,$(ZSTD_FLAGS))
  LDFLAGS     += $(filter -L%,$(ZSTD_FLAGS))
  LIBS        += $(filter-out -I% -L%,$(ZSTD_FLAGS))
endif

ifneq ($(LZ4_FLAGS),)
  BASE_CFLAGS += -DJAI_HAVE_LZ4 $(filter -I%,$(LZ4_FLAGS))
  LDFLAGS     += $(filter -L%,$(LZ4_FLAGS))
  LIBS        += $(filter-out -I% -L%,$(LZ4_FLAGS))
endif

PGO_PROFILE ?= boot/jaithon.profdata
PGO_CFLAGS  :=
ifneq ($(PGO),0)
  ifneq ($(wildcard $(PGO_PROFILE)),)
    PGO_USABLE := $(shell $(CC) -fprofile-instr-use=$(PGO_PROFILE) -x c -c \
                    -o /dev/null /dev/null 2>/dev/null && echo yes)
    ifeq ($(PGO_USABLE),yes)
      PGO_CFLAGS := -fprofile-instr-use=$(PGO_PROFILE) \
                    -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date \
                    -Wno-profile-instr-missing -Wno-backend-plugin
      PGO_CFLAGS += -DJAI_PGO_ID=$(firstword $(shell shasum $(PGO_PROFILE)))
    endif
  endif
endif

ifeq ($(BUILD_TYPE),debug)
  CFLAGS     := $(BASE_CFLAGS) $(DEBUG_CFLAGS)
  BUILD      := $(BUILD_ROOT)/debug
  BUILD_NAME := debug
else
  CFLAGS     := $(BASE_CFLAGS) $(RELEASE_CFLAGS) $(PGO_CFLAGS)
  BUILD      := $(BUILD_ROOT)/release
  BUILD_NAME := release
  LDFLAGS    += -flto
endif
