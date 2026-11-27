# Compiler, flags, platform probes and build type.

CC          ?= cc
UNAME_S     := $(shell uname -s)

WARNINGS    := -Wall -Wextra -Wshadow -Wstrict-prototypes -Wmissing-prototypes \
               -Wpointer-arith -Wcast-align -Wwrite-strings -Wno-unused-parameter
STD         := -std=c11
BASE_CFLAGS := $(STD) $(WARNINGS) -I. -Isrc -I$(BUILD_ROOT) -MMD -MP -fno-common

# -flto: runLoop's hot helpers (getPropertyInto, bindCallArgs, jaiStringEquals)
# live in other translation units. Worth 4.0% on `check lib/std`.
RELEASE_CFLAGS := -O2 -DNDEBUG -fno-strict-aliasing -flto
DEBUG_CFLAGS   := -O0 -g3 -DJAI_DEBUG -fno-omit-frame-pointer

LDFLAGS  :=
# zlib backs the compression builtins; it ships with macOS and every Linux.
LIBS     := -lm -lpthread -lz

# Append-only hooks. Setting CFLAGS or LDFLAGS on the command line replaces
# them and drops the readline probe's -L path. Part of CC_ID and LINK_ID.
EXTRA_CFLAGS  ?=
EXTRA_LDFLAGS ?=

ifeq ($(UNAME_S),Darwin)
  # The Command Line Tools SDK can be newer than the selected Xcode's linker
  # understands, so ask the selected toolchain for its own SDK. Exported so the
  # C++ and Objective-C bench peers agree.
  ifeq ($(strip $(SDKROOT)),)
    export SDKROOT := $(shell xcrun --sdk macosx --show-sdk-path 2>/dev/null)
  endif
  APPLE_FRAMEWORKS := -framework Cocoa -framework Metal -framework QuartzCore \
            -framework MetalKit -framework Foundation \
            -framework MetalPerformanceShaders \
            -framework MetalPerformanceShadersGraph \
            -framework AVFoundation -framework CoreMedia -framework CoreVideo \
            -framework CoreML
  # NATIVE_SPLIT=1 (default on arm64) links src/native/apple into dylibs the
  # core opens on first use, so a program that never touches the GPU, a window
  # or a camera never loads those frameworks. See src/native/native_image.h.
  NATIVE_SPLIT ?= $(if $(filter arm64,$(shell uname -m)),1,0)
  ifeq ($(NATIVE_SPLIT),1)
    ifneq ($(shell uname -m),arm64)
      $(error NATIVE_SPLIT=1 needs arm64: the generated trampolines are arm64 assembly)
    endif
    BASE_CFLAGS += -DJAI_NATIVE_SPLIT
  else
    LIBS += $(APPLE_FRAMEWORKS)
  endif
  # The executable binds its libSystem imports in a flat namespace, with
  # libsystem_c first in the search order: -10.7% cycles on a cached hello
  # world. Only the executable is flat. FLAT_NAMESPACE=0 turns it off.
  FLAT_NAMESPACE ?= 1
  ifeq ($(FLAT_NAMESPACE),1)
    CORE_LDFLAGS := -Wl,-flat_namespace
    ifneq ($(wildcard $(SDKROOT)/usr/lib/system/libsystem_c.tbd),)
      CORE_LDFLAGS += -L$(SDKROOT)/usr/lib/system -lsystem_c
    endif
  endif
endif

# --- readline ----------------------------------------------------------------
#
# JAI_HAVE_READLINE also guards the REPL's Ctrl-C handling, so a wrong answer
# here costs an interruptible REPL. The probe compiles and links the entry
# points repl.c calls, with the flags the real link uses, trying each candidate
# in turn; libedit masquerading as readline fails it. READLINE_FLAGS on the
# command line skips the probe (READLINE_FLAGS= builds without readline).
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

# Homebrew's readline first (macOS ships editline under the same name), then
# the compiler's own search path, the curses splits, and editline for the BSDs.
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

# --- profile-guided optimisation ---------------------------------------------
#
# Release builds read boot/jaithon.profdata (`make pgo-train` regenerates it,
# about half a minute): 1.12-1.135x on the interpreter-heavy benches. A stale
# profile is safe but decays; any change to runLoop's control flow wants a
# retrain before it is measured. An unreadable profile is skipped. PGO=0 builds
# without it.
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
      # Names the profile's contents, so a retrained profile rebuilds everything.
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
