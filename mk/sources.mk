# What gets compiled. Sources are found by directory glob, so a new file in an
# existing directory needs no edit here; a directory nested deeper than these
# globs is silently not built.

# boot/seed.c is generated (`make reseed`); a wildcard so a tree without a seed
# still builds.
SRCS_S  := $(wildcard boot/*.S)
SRCS_C  := $(wildcard boot/*.c) \
           $(wildcard src/common/*.c) \
           $(wildcard src/vm/*.c src/vm/*/*.c) \
           $(wildcard src/runtime/*.c src/runtime/*/*.c src/runtime/*/*/*.c) \
           $(wildcard src/native/*.c src/native/*/*.c) \
           $(wildcard src/cli/*.c src/cli/*/*.c)

ifeq ($(UNAME_S),Darwin)
  SRCS_M := $(wildcard src/native/apple/*.m)
else
  SRCS_M :=
endif

OBJS := $(patsubst %.c,$(BUILD)/%.o,$(SRCS_C)) \
        $(patsubst %.S,$(BUILD)/%.o,$(SRCS_S)) \
        $(patsubst %.m,$(BUILD)/%.o,$(SRCS_M))
DEPS := $(OBJS:.o=.d) $(BUILD)/verify_chunk.d

# --- the split Apple images ---------------------------------------------------
#
# With NATIVE_SPLIT=1 the Objective-C objects leave OBJS and become three
# dylibs, each linked against only its own frameworks:
#
#   gpu      every .m not named below, coreml.m included
#   gui      gui.m: AppKit, MetalKit and QuartzCore
#   camera   camera.m: AVFoundation, CoreMedia and CoreVideo
#
# The core gets a generated trampoline per native function in their place
# (mk/native.mk). A new .m lands in gpu unless it is named here.
ifeq ($(NATIVE_SPLIT),1)
  NATIVE_GEN        := $(BUILD_ROOT)/gen
  NATIVE_DIR        := $(BUILD)/native
  NATIVE_IMAGES     := gpu gui camera
  NATIVE_SRCS_gui    := src/native/apple/gui.m
  NATIVE_SRCS_camera := src/native/apple/camera.m
  NATIVE_SRCS_gpu    := $(filter-out $(NATIVE_SRCS_gui) $(NATIVE_SRCS_camera) \
                          src/native/apple/image.m,$(SRCS_M))
  NATIVE_FW_gpu     := -framework Foundation -framework Metal \
                       -framework MetalPerformanceShaders \
                       -framework MetalPerformanceShadersGraph -framework CoreML
  NATIVE_FW_gui     := -framework AppKit -framework Foundation -framework Metal \
                       -framework MetalKit -framework QuartzCore
  NATIVE_FW_camera  := -framework AVFoundation -framework CoreMedia \
                       -framework CoreVideo -framework Foundation
  NATIVE_DYLIBS     := $(foreach i,$(NATIVE_IMAGES),$(NATIVE_DIR)/$(i).dylib)
  NATIVE_TABLE      := $(NATIVE_DIR)/jai_native_images.h
  NATIVE_LIST       := $(NATIVE_DIR)/images.list
  OBJS              := $(filter-out $(patsubst %.m,$(BUILD)/%.o,$(SRCS_M)),$(OBJS)) \
                       $(NATIVE_DIR)/native_bridge.o
  CFLAGS            += -I$(NATIVE_DIR)
endif
