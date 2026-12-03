// One AppKit window with a CPU-side ARGB back buffer, presented through Metal on every present.
// Also routes keyboard, mouse and window events into a per-window queue.

#ifdef __APPLE__

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/QuartzCore.h>

#include <time.h>

#include "native/native.h"

#define JAI_KEY_COUNT 256

#define JAI_PLATFORM_KEY_COUNT 128

#define JAI_MOUSE_BUTTONS 3

#define JAI_MAX_WINDOWS 16

#define JAI_MAX_DIMENSION 16384

#define JAI_FPS_SMOOTHING 0.1

#define JAI_EVENT_CAPACITY 256

static const char kBlitShaderSource[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct JaiBlitIO {\n"
    "    float4 position [[position]];\n"
    "    float2 uv;\n"
    "};\n"
    "\n"
    "vertex JaiBlitIO jaiBlitVertex(uint id [[vertex_id]]) {\n"
    "    float2 corners[6] = { float2(-1, -1), float2(1, -1), float2(-1, 1),\n"
    "                          float2(-1, 1), float2(1, -1), float2(1, 1) };\n"
    "    float2 uvs[6] = { float2(0, 1), float2(1, 1), float2(0, 0),\n"
    "                      float2(0, 0), float2(1, 1), float2(1, 0) };\n"
    "    JaiBlitIO out;\n"
    "    out.position = float4(corners[id], 0, 1);\n"
    "    out.uv = uvs[id];\n"
    "    return out;\n"
    "}\n"
    "\n"
    "fragment float4 jaiBlitFragment(JaiBlitIO in [[stage_in]],\n"
    "                                texture2d<float> src [[texture(0)]]) {\n"
    "    constexpr sampler nearest(mag_filter::nearest, min_filter::nearest);\n"
    "    return src.sample(nearest, in.uv);\n"
    "}\n";

@class JaiWindowState;

struct JaiWindow {
    // Retained JaiWindowState; ARC cannot manage an Objective-C object held in a C struct.
    void     *state;
    uint32_t *pixels;
    int       width;
    int       height;
    double    targetFrame;
    double    nextFrame;
    double    lastPresent;
    double    delta;
    double    fps;
    double    mouseX;
    double    mouseY;
    bool      mouse[JAI_MOUSE_BUTTONS];
    bool      keys[JAI_KEY_COUNT];
    bool      hits[JAI_KEY_COUNT];
    bool      open;
    bool      external;
    JaiWindowEvent events[JAI_EVENT_CAPACITY];
    int            eventHead;
    int            eventCount;
};

static JaiWindowEvent *pushEvent(JaiWindow *w, int tag) {
    if (w == NULL) return NULL;
    int slot;
    if (w->eventCount == JAI_EVENT_CAPACITY) {
        slot = w->eventHead;
        w->eventHead = (w->eventHead + 1) % JAI_EVENT_CAPACITY;
    } else {
        slot = (w->eventHead + w->eventCount) % JAI_EVENT_CAPACITY;
        w->eventCount++;
    }
    JaiWindowEvent *e = &w->events[slot];
    memset(e, 0, sizeof *e);
    e->tag = tag;
    return e;
}

@interface JaiBlitView : MTKView
@property (nonatomic, assign) JaiWindow *owner;
@end

@interface JaiWindowState : NSObject <NSWindowDelegate>
@property (nonatomic, strong) NSWindow                   *window;
@property (nonatomic, strong) JaiBlitView                *view;
@property (nonatomic, strong) id<MTLDevice>               device;
@property (nonatomic, strong) id<MTLCommandQueue>         queue;
@property (nonatomic, strong) id<MTLRenderPipelineState>  pipeline;
@property (nonatomic, strong) id<MTLTexture>              texture;
@property (nonatomic, assign) JaiWindow                  *owner;
@end

@implementation JaiBlitView

- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)canBecomeKeyView { return YES; }
- (BOOL)isOpaque { return YES; }

- (void)keyDown:(NSEvent *)event { (void)event; }
- (void)keyUp:(NSEvent *)event { (void)event; }

- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    JaiWindow *w = self.owner;
    if (w == NULL || w->state == NULL || w->external) return;
    JaiWindowState *s = (__bridge JaiWindowState *)w->state;

    id<CAMetalDrawable> drawable = self.currentDrawable;
    MTLRenderPassDescriptor *pass = self.currentRenderPassDescriptor;
    if (drawable == nil || pass == nil) return;

    id<MTLCommandBuffer> commands = [s.queue commandBuffer];
    id<MTLRenderCommandEncoder> encoder =
        [commands renderCommandEncoderWithDescriptor:pass];
    if (encoder == nil) return;

    [encoder setRenderPipelineState:s.pipeline];
    [encoder setFragmentTexture:s.texture atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [encoder endEncoding];
    [commands presentDrawable:drawable];
    [commands commit];
}

@end

@implementation JaiWindowState

- (void)windowWillClose:(NSNotification *)note {
    (void)note;
    if (self.owner == NULL) return;
    (void)pushEvent(self.owner, JAI_EVENT_CLOSE);
    self.owner->open = false;
}

- (void)windowDidResize:(NSNotification *)note {
    (void)note;
    if (self.owner == NULL || self.view == nil) return;
    NSRect backing = [self.view convertRectToBacking:[self.view bounds]];
    JaiWindowEvent *e = pushEvent(self.owner, JAI_EVENT_RESIZE);
    if (e == NULL) return;
    e->i0 = (int)backing.size.width;
    e->i1 = (int)backing.size.height;
}

- (void)windowDidBecomeKey:(NSNotification *)note {
    (void)note;
    JaiWindowEvent *e = pushEvent(self.owner, JAI_EVENT_FOCUS);
    if (e != NULL) e->i0 = 1;
}

- (void)windowDidResignKey:(NSNotification *)note {
    (void)note;
    JaiWindow *w = self.owner;
    if (w == NULL) return;
    for (int hid = 0; hid < JAI_KEY_COUNT; hid++) {
        if (!w->keys[hid]) continue;
        w->keys[hid] = false;
        JaiWindowEvent *up = pushEvent(w, JAI_EVENT_KEY_UP);
        if (up != NULL) up->i0 = hid;
    }
    JaiWindowEvent *e = pushEvent(w, JAI_EVENT_FOCUS);
    if (e != NULL) e->i0 = 0;
}

@end

static JaiWindow *gWindows[JAI_MAX_WINDOWS];
static int        gWindowCount;

static void registerWindow(JaiWindow *w) {
    if (gWindowCount < JAI_MAX_WINDOWS) gWindows[gWindowCount++] = w;
}

static void unregisterWindow(JaiWindow *w) {
    for (int i = 0; i < gWindowCount; i++) {
        if (gWindows[i] != w) continue;
        gWindows[i] = gWindows[gWindowCount - 1];
        gWindows[--gWindowCount] = NULL;
        return;
    }
}

static JaiWindow *windowForNSWindow(NSWindow *native) {
    if (native == nil) return NULL;
    for (int i = 0; i < gWindowCount; i++) {
        JaiWindow *w = gWindows[i];
        if (w->state == NULL) continue;
        JaiWindowState *s = (__bridge JaiWindowState *)w->state;
        if (s.window == native) return w;
    }
    return NULL;
}

bool jaiGuiAvailable(void) {
    static bool checked = false;
    static bool available = false;
    if (checked) return available;
    checked = true;

    @autoreleasepool {
        if (MTLCreateSystemDefaultDevice() == nil) return false;
        available = [[NSScreen screens] count] > 0;
    }
    return available;
}

static void ensureApplication(void) {
    static bool done = false;
    if (done) return;
    done = true;

    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    [NSApp finishLaunching];
}

enum {
    JAI_VK_RIGHT_COMMAND = 54,
    JAI_VK_COMMAND       = 55,
    JAI_VK_SHIFT         = 56,
    JAI_VK_CAPS_LOCK     = 57,
    JAI_VK_OPTION        = 58,
    JAI_VK_CONTROL       = 59,
    JAI_VK_RIGHT_SHIFT   = 60,
    JAI_VK_RIGHT_OPTION  = 61,
    JAI_VK_RIGHT_CONTROL = 62,
};

static const unsigned char kPlatformToHid[JAI_PLATFORM_KEY_COUNT] = {
    [0] = 4,
    [11] = 5,
    [8] = 6,
    [2] = 7,
    [14] = 8,
    [3] = 9,
    [5] = 10,
    [4] = 11,
    [34] = 12,
    [38] = 13,
    [40] = 14,
    [37] = 15,
    [46] = 16,
    [45] = 17,
    [31] = 18,
    [35] = 19,
    [12] = 20,
    [15] = 21,
    [1] = 22,
    [17] = 23,
    [32] = 24,
    [9] = 25,
    [13] = 26,
    [7] = 27,
    [16] = 28,
    [6] = 29,

    [18] = 30,
    [19] = 31,
    [20] = 32,
    [21] = 33,
    [23] = 34,
    [22] = 35,
    [26] = 36,
    [28] = 37,
    [25] = 38,
    [29] = 39,

    [36] = 40,
    [53] = 41,
    [51] = 42,
    [48] = 43,
    [49] = 44,
    [27] = 45,
    [24] = 46,
    [33] = 47,
    [30] = 48,
    [42] = 49,
    [41] = 51,
    [39] = 52,
    [50] = 53,
    [43] = 54,
    [47] = 55,
    [44] = 56,
    [JAI_VK_CAPS_LOCK] = 57,

    [122] = 58,
    [120] = 59,
    [99] = 60,
    [118] = 61,
    [96] = 62,
    [97] = 63,
    [98] = 64,
    [100] = 65,
    [101] = 66,
    [109] = 67,
    [103] = 68,
    [111] = 69,

    [105] = 70,
    [107] = 71,
    [113] = 72,

    [114] = 73,
    [115] = 74,
    [116] = 75,
    [117] = 76,
    [119] = 77,
    [121] = 78,
    [124] = 79,
    [123] = 80,
    [125] = 81,
    [126] = 82,

    [71] = 83,
    [75] = 84,
    [67] = 85,
    [78] = 86,
    [69] = 87,
    [76] = 88,
    [83] = 89,
    [84] = 90,
    [85] = 91,
    [86] = 92,
    [87] = 93,
    [88] = 94,
    [89] = 95,
    [91] = 96,
    [92] = 97,
    [82] = 98,
    [65] = 99,

    [110] = 101,

    [JAI_VK_CONTROL] = 224,
    [JAI_VK_SHIFT] = 225,
    [JAI_VK_OPTION] = 226,
    [JAI_VK_COMMAND] = 227,
    [JAI_VK_RIGHT_CONTROL] = 228,
    [JAI_VK_RIGHT_SHIFT] = 229,
    [JAI_VK_RIGHT_OPTION] = 230,
    [JAI_VK_RIGHT_COMMAND] = 231,
};

int jaiWindowKeyFromPlatform(int platformCode) {
    if (platformCode < 0 || platformCode >= JAI_PLATFORM_KEY_COUNT) return 0;
    return kPlatformToHid[platformCode];
}

static void recordMouseMove(JaiWindow *w, JaiWindowState *s, NSEvent *event) {
    NSPoint inWindow = [event locationInWindow];
    NSPoint local = [s.view convertPoint:inWindow fromView:nil];
    NSRect bounds = [s.view bounds];

    double scaleX = bounds.size.width > 0.0 ? w->width / bounds.size.width : 1.0;
    double scaleY = bounds.size.height > 0.0 ? w->height / bounds.size.height : 1.0;
    double x = local.x * scaleX;
    double y = (bounds.size.height - local.y) * scaleY;   // AppKit's y axis grows upward.

    if (x < 0.0) x = 0.0;
    if (y < 0.0) y = 0.0;
    if (x > w->width - 1) x = w->width - 1;
    if (y > w->height - 1) y = w->height - 1;
    w->mouseX = x;
    w->mouseY = y;
}

static void recordText(JaiWindow *w, NSEvent *event) {
    NSString *characters = [event characters];
    if (characters == nil || [characters length] == 0) return;

    NSMutableString *kept = [NSMutableString stringWithCapacity:[characters length]];
    for (NSUInteger i = 0; i < [characters length]; i++) {
        unichar c = [characters characterAtIndex:i];
        if (c < 0x20 || c == 0x7F) continue;
        if (c >= 0xF700 && c <= 0xF8FF) continue;
        [kept appendFormat:@"%C", c];
    }
    if ([kept length] == 0) return;

    const char *utf8 = [kept UTF8String];
    if (utf8 == NULL) return;
    JaiWindowEvent *e = pushEvent(w, JAI_EVENT_TEXT);
    if (e == NULL) return;
    size_t length = strlen(utf8);
    if (length >= sizeof e->text) {
        length = sizeof e->text - 1;
        while (length > 0 && ((unsigned char)utf8[length] & 0xC0) == 0x80) length--;
    }
    memcpy(e->text, utf8, length);
    e->text[length] = '\0';
}

static void recordKey(JaiWindow *w, int platformCode, bool down, bool repeat) {
    int hid = jaiWindowKeyFromPlatform(platformCode);
    if (hid <= 0 || hid >= JAI_KEY_COUNT) return;

    w->keys[hid] = down;
    if (down) w->hits[hid] = true;

    JaiWindowEvent *e = pushEvent(w, down ? JAI_EVENT_KEY_DOWN : JAI_EVENT_KEY_UP);
    if (e == NULL) return;
    e->i0 = hid;
    e->i1 = repeat ? 1 : 0;
}

static void recordModifier(JaiWindow *w, int platformCode, bool down) {
    int hid = jaiWindowKeyFromPlatform(platformCode);
    if (hid <= 0 || hid >= JAI_KEY_COUNT) return;
    if (w->keys[hid] == down) return;
    recordKey(w, platformCode, down, false);
}

static void recordButton(JaiWindow *w, JaiWindowState *s, NSEvent *event,
                         int button, bool down) {
    recordMouseMove(w, s, event);
    if (button >= 0 && button < JAI_MOUSE_BUTTONS) w->mouse[button] = down;
    JaiWindowEvent *e = pushEvent(w, down ? JAI_EVENT_MOUSE_DOWN : JAI_EVENT_MOUSE_UP);
    if (e == NULL) return;
    e->i0 = button;
    e->i1 = (int)w->mouseX;
    e->i2 = (int)w->mouseY;
}

static void recordEvent(JaiWindow *w, JaiWindowState *s, NSEvent *event) {
    switch ([event type]) {
    case NSEventTypeKeyDown:
        recordKey(w, [event keyCode], true, [event isARepeat]);
        recordText(w, event);
        break;
    case NSEventTypeKeyUp:
        recordKey(w, [event keyCode], false, false);
        break;
    case NSEventTypeFlagsChanged: {
        NSEventModifierFlags flags = [event modifierFlags];
        bool shift = (flags & NSEventModifierFlagShift) != 0;
        bool control = (flags & NSEventModifierFlagControl) != 0;
        bool option = (flags & NSEventModifierFlagOption) != 0;
        bool command = (flags & NSEventModifierFlagCommand) != 0;
        bool capsLock = (flags & NSEventModifierFlagCapsLock) != 0;
        recordModifier(w, JAI_VK_SHIFT, shift);
        recordModifier(w, JAI_VK_RIGHT_SHIFT, shift);
        recordModifier(w, JAI_VK_CONTROL, control);
        recordModifier(w, JAI_VK_RIGHT_CONTROL, control);
        recordModifier(w, JAI_VK_OPTION, option);
        recordModifier(w, JAI_VK_RIGHT_OPTION, option);
        recordModifier(w, JAI_VK_COMMAND, command);
        recordModifier(w, JAI_VK_RIGHT_COMMAND, command);
        recordModifier(w, JAI_VK_CAPS_LOCK, capsLock);
        break;
    }
    case NSEventTypeLeftMouseDown:   recordButton(w, s, event, 0, true);  break;
    case NSEventTypeLeftMouseUp:     recordButton(w, s, event, 0, false); break;
    case NSEventTypeOtherMouseDown:  recordButton(w, s, event, 1, true);  break;
    case NSEventTypeOtherMouseUp:    recordButton(w, s, event, 1, false); break;
    case NSEventTypeRightMouseDown:  recordButton(w, s, event, 2, true);  break;
    case NSEventTypeRightMouseUp:    recordButton(w, s, event, 2, false); break;
    case NSEventTypeMouseMoved:
    case NSEventTypeLeftMouseDragged:
    case NSEventTypeRightMouseDragged:
    case NSEventTypeOtherMouseDragged: {
        recordMouseMove(w, s, event);
        JaiWindowEvent *e = pushEvent(w, JAI_EVENT_MOUSE_MOVE);
        if (e != NULL) {
            e->i0 = (int)w->mouseX;
            e->i1 = (int)w->mouseY;
        }
        break;
    }
    case NSEventTypeScrollWheel: {
        JaiWindowEvent *e = pushEvent(w, JAI_EVENT_WHEEL);
        if (e == NULL) break;
        e->d0 = [event deltaX];
        e->d1 = [event deltaY];
        break;
    }
    default:
        break;
    }
}

static void pumpEvents(void) {
    if (gWindowCount == 0) return;
    if (![NSThread isMainThread]) return;

    @autoreleasepool {
        NSEvent *event = nil;
        while ((event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                           untilDate:[NSDate distantPast]
                                              inMode:NSDefaultRunLoopMode
                                             dequeue:YES]) != nil) {
            JaiWindow *target = windowForNSWindow([event window]);
            if (target != NULL && target->state != NULL) {
                recordEvent(target, (__bridge JaiWindowState *)target->state, event);
            }
            [NSApp sendEvent:event];
        }
        [NSApp updateWindows];

        for (int i = 0; i < gWindowCount; i++) {
            JaiWindow *w = gWindows[i];
            if (w->state == NULL) continue;
            JaiWindowState *s = (__bridge JaiWindowState *)w->state;
            if (![s.window isVisible]) w->open = false;
        }
    }
}

static void destroyWindow(JaiWindow *w) {
    unregisterWindow(w);

    @autoreleasepool {
        JaiWindowState *s = (__bridge_transfer JaiWindowState *)w->state;
        w->state = NULL;
        if (s != nil) {
            s.owner = NULL;
            s.view.owner = NULL;
            [s.window setDelegate:nil];
            [s.window orderOut:nil];
            [s.window close];
            s.window = nil;
            s.view = nil;
            s.texture = nil;
            s.pipeline = nil;
            s.queue = nil;
            s.device = nil;
        }
    }

    if (w->pixels != NULL) {
        JAI_FREE_ARRAY(uint32_t, w->pixels, (size_t)w->width * (size_t)w->height);
        w->pixels = NULL;
    }
    JAI_FREE(JaiWindow, w);
}

JaiWindow *jaiWindowOpen(int width, int height, const char *title, int targetFPS) {
    if (width <= 0 || height <= 0) return NULL;
    if (width > JAI_MAX_DIMENSION || height > JAI_MAX_DIMENSION) return NULL;
    if (!jaiGuiAvailable()) return NULL;
    if (![NSThread isMainThread]) return NULL;
    if (gWindowCount >= JAI_MAX_WINDOWS) return NULL;

    JaiWindow *w = JAI_ALLOC_ZEROED(JaiWindow, 1);
    w->width = width;
    w->height = height;
    w->targetFrame = targetFPS > 0 ? 1.0 / (double)targetFPS : 0.0;

    size_t count = (size_t)width * (size_t)height;
    w->pixels = JAI_ALLOC(uint32_t, count);
    for (size_t i = 0; i < count; i++) w->pixels[i] = 0xFF000000u;

    @autoreleasepool {
        JaiWindowState *s = [[JaiWindowState alloc] init];
        s.owner = w;
        w->state = (__bridge_retained void *)s;

        s.device = MTLCreateSystemDefaultDevice();
        if (s.device == nil) { destroyWindow(w); return NULL; }

        s.queue = [s.device newCommandQueue];
        if (s.queue == nil) { destroyWindow(w); return NULL; }

        NSError *error = nil;
        id<MTLLibrary> library =
            [s.device newLibraryWithSource:@(kBlitShaderSource) options:nil error:&error];
        if (library == nil) { destroyWindow(w); return NULL; }

        id<MTLFunction> vertexFn = [library newFunctionWithName:@"jaiBlitVertex"];
        id<MTLFunction> fragmentFn = [library newFunctionWithName:@"jaiBlitFragment"];
        if (vertexFn == nil || fragmentFn == nil) { destroyWindow(w); return NULL; }

        MTLRenderPipelineDescriptor *pipeDesc = [[MTLRenderPipelineDescriptor alloc] init];
        pipeDesc.vertexFunction = vertexFn;
        pipeDesc.fragmentFunction = fragmentFn;
        pipeDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        s.pipeline = [s.device newRenderPipelineStateWithDescriptor:pipeDesc error:&error];
        if (s.pipeline == nil) { destroyWindow(w); return NULL; }

        MTLTextureDescriptor *texDesc = [[MTLTextureDescriptor alloc] init];
        texDesc.pixelFormat = MTLPixelFormatBGRA8Unorm;
        texDesc.width = (NSUInteger)width;
        texDesc.height = (NSUInteger)height;
        texDesc.usage = MTLTextureUsageShaderRead;
        s.texture = [s.device newTextureWithDescriptor:texDesc];
        if (s.texture == nil) { destroyWindow(w); return NULL; }

        ensureApplication();

        NSRect frame = NSMakeRect(0, 0, width, height);
        NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                           NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
        s.window = [[NSWindow alloc] initWithContentRect:frame
                                               styleMask:style
                                                 backing:NSBackingStoreBuffered
                                                   defer:NO];
        if (s.window == nil) { destroyWindow(w); return NULL; }

        // ARC owns the window through `s`, so Cocoa must not release it on close.
        [s.window setReleasedWhenClosed:NO];
        [s.window setAcceptsMouseMovedEvents:YES];
        [s.window setDelegate:s];
        [s.window center];

        NSString *name = title != NULL ? [NSString stringWithUTF8String:title] : nil;
        [s.window setTitle:name != nil ? name : @"jaithon"];

        s.view = [[JaiBlitView alloc] initWithFrame:frame device:s.device];
        s.view.owner = w;
        s.view.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
        s.view.framebufferOnly = YES;
        s.view.paused = YES;
        s.view.enableSetNeedsDisplay = NO;
        s.view.autoResizeDrawable = NO;
        s.view.drawableSize = CGSizeMake(width, height);
        s.view.layer.magnificationFilter = kCAFilterNearest;
        s.view.layer.minificationFilter = kCAFilterNearest;

        [s.window setContentView:s.view];
        [s.window makeKeyAndOrderFront:nil];
        [s.window makeFirstResponder:s.view];
        [NSApp activateIgnoringOtherApps:YES];
    }

    w->open = true;
    w->lastPresent = jaiClockMonotonic();
    registerWindow(w);
    return w;
}

void jaiWindowClose(JaiWindow *w) {
    if (w == NULL) return;
    w->open = false;
    destroyWindow(w);
}

uint32_t *jaiWindowPixels(JaiWindow *w, int *outWidth, int *outHeight) {
    if (w == NULL) {
        if (outWidth != NULL) *outWidth = 0;
        if (outHeight != NULL) *outHeight = 0;
        return NULL;
    }
    if (outWidth != NULL) *outWidth = w->width;
    if (outHeight != NULL) *outHeight = w->height;
    return w->pixels;
}

static void sleepSeconds(double seconds) {
    if (seconds <= 0.0) return;
    struct timespec ts;
    ts.tv_sec = (time_t)seconds;
    ts.tv_nsec = (long)((seconds - (double)ts.tv_sec) * 1e9);
    if (ts.tv_nsec < 0) ts.tv_nsec = 0;
    if (ts.tv_nsec > 999999999L) ts.tv_nsec = 999999999L;
    (void)nanosleep(&ts, NULL);
}

void jaiWindowPresent(JaiWindow *w) {
    if (w == NULL || !w->open || w->state == NULL) return;

    @autoreleasepool {
        JaiWindowState *s = (__bridge JaiWindowState *)w->state;
        if (!w->external) {
            MTLRegion region = MTLRegionMake2D(0, 0, (NSUInteger)w->width, (NSUInteger)w->height);
            [s.texture replaceRegion:region
                         mipmapLevel:0
                           withBytes:w->pixels
                         bytesPerRow:(NSUInteger)w->width * 4];
            if ([NSThread isMainThread]) [s.view draw];
        }
        if ([NSThread isMainThread]) pumpEvents();
    }

    double now = jaiClockMonotonic();
    if (w->targetFrame > 0.0) {
        if (w->nextFrame == 0.0) w->nextFrame = w->lastPresent + w->targetFrame;
        if (now < w->nextFrame) {
            sleepSeconds(w->nextFrame - now);
            now = jaiClockMonotonic();
        }
        w->nextFrame += w->targetFrame;
        if (w->nextFrame < now) w->nextFrame = now + w->targetFrame;
    }

    double elapsed = now - w->lastPresent;
    if (elapsed < 0.0) elapsed = 0.0;

    w->delta = elapsed;
    w->lastPresent = now;

    double instant = elapsed > 0.0 ? 1.0 / elapsed : 0.0;
    w->fps = w->fps > 0.0 ? w->fps + JAI_FPS_SMOOTHING * (instant - w->fps) : instant;
}

bool jaiWindowPoll(JaiWindow *w) {
    if (w == NULL) return false;
    memset(w->hits, 0, sizeof(w->hits));
    pumpEvents();
    return w->open;
}

double jaiWindowDeltaTime(JaiWindow *w) {
    return w != NULL ? w->delta : 0.0;
}

double jaiWindowFPS(JaiWindow *w) {
    return w != NULL ? w->fps : 0.0;
}

void jaiWindowMousePos(JaiWindow *w, double *x, double *y) {
    if (x != NULL) *x = w != NULL ? w->mouseX : 0.0;
    if (y != NULL) *y = w != NULL ? w->mouseY : 0.0;
}

bool jaiWindowMouseDown(JaiWindow *w, int button) {
    if (w == NULL || button < 0 || button >= JAI_MOUSE_BUTTONS) return false;
    return w->mouse[button];
}

bool jaiWindowKeyDown(JaiWindow *w, int hidCode) {
    if (w == NULL || hidCode < 0 || hidCode >= JAI_KEY_COUNT) return false;
    return w->keys[hidCode] || w->hits[hidCode];
}

static JaiWindow *gTestWindow;

JaiWindow *jaiWindowTestWindow(void) {
    if (gTestWindow == NULL) {
        gTestWindow = JAI_ALLOC_ZEROED(JaiWindow, 1);
        gTestWindow->width = 1;
        gTestWindow->height = 1;
        gTestWindow->open = true;
    }
    return gTestWindow;
}

void jaiWindowTestInjectKey(int platformCode, bool down, bool repeat) {
    JaiWindow *w = jaiWindowTestWindow();
    memset(w->hits, 0, sizeof w->hits);
    recordKey(w, platformCode, down, repeat);
}

void jaiWindowSetTitle(JaiWindow *w, const char *title) {
    if (w == NULL || w->state == NULL || title == NULL) return;
    if (![NSThread isMainThread]) return;

    @autoreleasepool {
        JaiWindowState *s = (__bridge JaiWindowState *)w->state;
        NSString *name = [NSString stringWithUTF8String:title];
        if (name != nil) [s.window setTitle:name];
    }
}

void *jaiWindowMetalLayer(JaiWindow *w) {
    if (w == NULL || w->state == NULL || ![NSThread isMainThread]) return NULL;
    JaiWindowState *s = (__bridge JaiWindowState *)w->state;
    w->external = true;
    s.view.layer.magnificationFilter = kCAFilterLinear;
    s.view.layer.minificationFilter = kCAFilterLinear;
    return (__bridge void *)s.view.layer;
}

int jaiWindowDrainEvents(JaiWindow *w, JaiWindowEvent *out, int max) {
    if (w == NULL || out == NULL || max <= 0) return 0;

    int taken = w->eventCount < max ? w->eventCount : max;
    for (int i = 0; i < taken; i++) {
        out[i] = w->events[(w->eventHead + i) % JAI_EVENT_CAPACITY];
    }
    w->eventHead = (w->eventHead + taken) % JAI_EVENT_CAPACITY;
    w->eventCount -= taken;
    return taken;
}

#endif
