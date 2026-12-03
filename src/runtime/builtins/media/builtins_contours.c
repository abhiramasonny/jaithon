// builtins_contours.c: the raster scan and Suzuki-Abe border following behind jaicv's find_contours.
// It works over a byte grid, and the Jaithon side builds the retrieval modes, hierarchy and points.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "runtime/builtins/text/builtins_str.h"
#include "runtime/parallel.h"
#include "runtime/runtime.h"

#include "native/native.h"
#include "vm/gc.h"

enum {
    CELL_CLEAR = 0,
    CELL_SET = 1,
    CELL_MARKED = 2,
    CELL_CLOSED = 3,
};

#define JAI_BORDER_FILL_CHUNK (4u << 20)

typedef struct {
    int64_t *items;
    size_t   count;
    size_t   capacity;
} I64Buf;

typedef struct {
    uint8_t *cells;
    int32_t *numbers;
    size_t   capacity;
    I64Buf   kinds;
    I64Buf   meta;
    I64Buf   points;
    I64Buf   walk;
} BorderWork;

static _Thread_local BorderWork tWork;

static bool borderGridReserve(BorderWork *work, size_t cells) {
    if (work->capacity >= cells) return true;
    uint8_t *bytes = (uint8_t *)malloc(cells);
    int32_t *numbers = (int32_t *)malloc(cells * sizeof(int32_t));
    if (bytes == NULL || numbers == NULL) {
        free(bytes);
        free(numbers);
        return false;
    }
    free(work->cells);
    free(work->numbers);
    work->cells = bytes;
    work->numbers = numbers;
    work->capacity = cells;
    return true;
}

static bool i64Grow(I64Buf *buf, size_t more) {
    if (JAI_LIKELY(buf->count + more <= buf->capacity)) return true;
    size_t cap = buf->capacity < 256 ? 256 : buf->capacity;
    while (cap < buf->count + more) cap *= 2;
    int64_t *items = (int64_t *)realloc(buf->items, cap * sizeof(int64_t));
    if (items == NULL) return false;
    buf->items = items;
    buf->capacity = cap;
    return true;
}

JAI_INLINE void i64PushUnchecked(I64Buf *buf, int64_t v) { buf->items[buf->count++] = v; }

JAI_INLINE bool i64Push(I64Buf *buf, int64_t v) {
    if (!i64Grow(buf, 1)) return false;
    buf->items[buf->count++] = v;
    return true;
}

typedef struct {
    const void    *src;
    uint8_t        srcStore;
    const uint8_t *srcBytes;
    const float   *srcFloats;
    size_t         origin;
    size_t         step;
    uint8_t       *grid;
    size_t         cols;
    size_t         stride;
    uint32_t      *bad;
} BorderFill;

static void borderFillRows(void *context, size_t start, size_t end) {
    const BorderFill *work = (const BorderFill *)context;
    const size_t cols = work->cols;
    for (size_t y = start; y < end; y++) {
        uint8_t *row = work->grid + (y + 1) * work->stride + 1;
        const size_t from = work->origin + y * work->step;
        row[-1] = CELL_CLEAR;
        row[cols] = CELL_CLEAR;
        if (work->srcFloats != NULL) {
            const float *s = work->srcFloats + from;
            for (size_t x = 0; x < cols; x++) row[x] = s[x] != 0.0f;
            continue;
        }
        if (work->srcBytes != NULL) {
            const uint8_t *s = work->srcBytes + from;
            for (size_t x = 0; x < cols; x++) row[x] = s[x] != 0;
            continue;
        }
        switch ((ListStore)work->srcStore) {
        case LIST_STORE_F64: {
            const double *s = (const double *)work->src + from;
            for (size_t x = 0; x < cols; x++) row[x] = s[x] != 0.0;
            break;
        }
        case LIST_STORE_I64: {
            const int64_t *s = (const int64_t *)work->src + from;
            for (size_t x = 0; x < cols; x++) row[x] = s[x] != 0;
            break;
        }
        case LIST_STORE_U8: {
            const uint8_t *s = (const uint8_t *)work->src + from;
            for (size_t x = 0; x < cols; x++) row[x] = s[x] != 0;
            break;
        }
        case LIST_STORE_F32: {
            const float *s = (const float *)work->src + from;
            for (size_t x = 0; x < cols; x++) row[x] = s[x] != 0.0f;
            break;
        }
        case LIST_STORE_I32: {
            const int32_t *s = (const int32_t *)work->src + from;
            for (size_t x = 0; x < cols; x++) row[x] = s[x] != 0;
            break;
        }
        case LIST_STORE_BOXED: {
            const Value *s = (const Value *)work->src + from;
            uint32_t bad = 0;
            for (size_t x = 0; x < cols; x++) {
                const Value item = s[x];
                // Shifting a float's bits left drops the sign, so +0 and -0 both read as clear.
                const uint64_t bits = (uint64_t)item.as.integer;
                const unsigned isFloat = item.type == VAL_FLOAT;
                bad |= (uint32_t)(!isFloat && item.type != VAL_INT);
                row[x] = (bits << isFloat) != 0;
            }
            if (bad != 0) __atomic_store_n(work->bad, 1u, __ATOMIC_RELAXED);
            break;
        }
        }
    }
}

JAI_INLINE int64_t borderNextStart(const uint8_t *g, int64_t c, int64_t limit, bool holes,
                                   int64_t *lastMark) {
#if defined(__aarch64__)
    const uint8x16_t one = vdupq_n_u8(CELL_SET);
    const uint8x16_t markBit = vdupq_n_u8(0xFE);
    int64_t markAt = -1;
    uint64_t markBits = 0;
    while (c + 16 <= limit) {
        while (c + 64 <= limit) {
            const uint8x16_t h0 = vld1q_u8(g + c);
            const uint8x16_t h1 = vld1q_u8(g + c + 16);
            const uint8x16_t h2 = vld1q_u8(g + c + 32);
            const uint8x16_t h3 = vld1q_u8(g + c + 48);
            uint8x16_t any = vorrq_u8(veorq_u8(h0, vld1q_u8(g + c - 1)),
                                      veorq_u8(h1, vld1q_u8(g + c + 15)));
            any = vorrq_u8(any, vorrq_u8(veorq_u8(h2, vld1q_u8(g + c + 31)),
                                         veorq_u8(h3, vld1q_u8(g + c + 47))));
            if (holes) any = vorrq_u8(any, veorq_u8(h3, vld1q_u8(g + c + 49)));
            any = vorrq_u8(any, vandq_u8(vorrq_u8(vorrq_u8(h0, h1), vorrq_u8(h2, h3)), markBit));
            if (vmaxvq_u8(any) != 0) break;
            c += 64;
        }
        if (c + 16 > limit) break;
        const uint8x16_t here = vld1q_u8(g + c);
        const uint8x16_t westClear = vceqzq_u8(vld1q_u8(g + c - 1));
        const uint8x16_t isSet = vceqq_u8(here, one);
        uint8x16_t start = vandq_u8(isSet, westClear);
        if (holes) {
            const uint8x16_t eastClear = vceqzq_u8(vld1q_u8(g + c + 1));
            const uint8x16_t open = vcleq_u8(vsubq_u8(here, one), one);
            start = vorrq_u8(start, vandq_u8(open, eastClear));
        }
        const uint64_t marked = vget_lane_u64(
            vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vcgtq_u8(here, one)), 4)), 0);
        const uint64_t starts = vget_lane_u64(
            vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(start), 4)), 0);
        if (starts != 0) {
            const uint64_t lowest = starts & (0 - starts);
            const uint64_t before = marked & ((lowest << 4) - 1);
            if (before != 0) {
                *lastMark = c + (int64_t)((63 - __builtin_clzll(before)) >> 2);
            } else if (markAt >= 0) {
                *lastMark = markAt + (int64_t)((63 - __builtin_clzll(markBits)) >> 2);
            }
            return c + (int64_t)(__builtin_ctzll(starts) >> 2);
        }
        if (marked != 0) {
            markAt = c;
            markBits = marked;
        }
        c += 16;
    }
    if (markAt >= 0) *lastMark = markAt + (int64_t)((63 - __builtin_clzll(markBits)) >> 2);
#endif
    for (; c < limit; c++) {
        const uint8_t here = g[c];
        if (here > CELL_SET) *lastMark = c;
        if (here == CELL_SET && g[c - 1] == CELL_CLEAR) return c;
        if (holes && (here == CELL_SET || here == CELL_MARKED) && g[c + 1] == CELL_CLEAR) return c;
    }
    return limit;
}

JAI_INLINE int64_t borderNextMark(const uint8_t *g, int64_t c, int64_t limit) {
#if defined(__aarch64__)
    const uint8x16_t one = vdupq_n_u8(CELL_SET);
    while (c + 64 <= limit) {
        const uint8x16_t both = vorrq_u8(vorrq_u8(vld1q_u8(g + c), vld1q_u8(g + c + 16)),
                                         vorrq_u8(vld1q_u8(g + c + 32), vld1q_u8(g + c + 48)));
        if (vmaxvq_u8(both) > CELL_SET) break;
        c += 64;
    }
    while (c + 16 <= limit) {
        const uint64_t marked = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(
            vreinterpretq_u16_u8(vcgtq_u8(vld1q_u8(g + c), one)), 4)), 0);
        if (marked != 0) return c + (int64_t)(__builtin_ctzll(marked) >> 2);
        c += 16;
    }
#endif
    for (; c < limit; c++) {
        if (g[c] > CELL_SET) return c;
    }
    return limit;
}

JAI_INLINE int64_t borderNextEdge(const uint8_t *g, int64_t c, int64_t limit) {
#if defined(__aarch64__)
    const uint8x16_t one = vdupq_n_u8(CELL_SET);
    const uint8x16_t markBit = vdupq_n_u8(0xFE);
    while (c + 16 <= limit) {
        while (c + 64 <= limit) {
            const uint8x16_t h0 = vld1q_u8(g + c);
            const uint8x16_t h1 = vld1q_u8(g + c + 16);
            const uint8x16_t h2 = vld1q_u8(g + c + 32);
            const uint8x16_t h3 = vld1q_u8(g + c + 48);
            uint8x16_t any = vorrq_u8(veorq_u8(h0, vld1q_u8(g + c - 1)),
                                      veorq_u8(h1, vld1q_u8(g + c + 15)));
            any = vorrq_u8(any, vorrq_u8(veorq_u8(h2, vld1q_u8(g + c + 31)),
                                         veorq_u8(h3, vld1q_u8(g + c + 47))));
            any = vorrq_u8(any, vandq_u8(vorrq_u8(vorrq_u8(h0, h1), vorrq_u8(h2, h3)), markBit));
            if (vmaxvq_u8(any) != 0) break;
            c += 64;
        }
        if (c + 16 > limit) break;
        const uint8x16_t here = vld1q_u8(g + c);
        const uint8x16_t edge = vorrq_u8(vandq_u8(vceqq_u8(here, one), vceqzq_u8(vld1q_u8(g + c - 1))),
                                         vcgtq_u8(here, one));
        const uint64_t bits = vget_lane_u64(
            vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(edge), 4)), 0);
        if (bits != 0) return c + (int64_t)(__builtin_ctzll(bits) >> 2);
        c += 16;
    }
#endif
    for (; c < limit; c++) {
        const uint8_t here = g[c];
        if (here > CELL_SET || (here == CELL_SET && g[c - 1] == CELL_CLEAR)) return c;
    }
    return limit;
}

JAI_INLINE int64_t borderNextTopStart(const uint8_t *g, int64_t c, int64_t limit, int64_t *lastMark) {
    for (;;) {
        if (*lastMark >= 0 && g[*lastMark] == CELL_MARKED) {
            c = borderNextMark(g, c, limit);
        } else {
            c = borderNextEdge(g, c, limit);
        }
        if (c >= limit) return limit;
        if (g[c] == CELL_SET) return c;
        *lastMark = c;
        c++;
    }
}

JAI_INLINE void borderMark(uint8_t *g, int32_t *numbers, int64_t cell, bool closes, int32_t nbd) {
    if (closes) {
        g[cell] = CELL_CLOSED;
        numbers[cell] = nbd;
    } else if (g[cell] == CELL_SET) {
        g[cell] = CELL_MARKED;
        numbers[cell] = nbd;
    }
}

static bool borderFollow(uint8_t *g, int32_t *numbers, const int64_t offsets[8],
                         int64_t start, int entry, int32_t nbd, I64Buf *walk) {
    int64_t first = 0;
    int firstStep = -1;
    for (int turn = 1; turn <= 8; turn++) {
        const int step = (entry + turn) & 7;
        const int64_t cell = start + offsets[step];
        if (g[cell] != CELL_CLEAR) {
            first = cell;
            firstStep = step;
            break;
        }
    }
    if (firstStep < 0) {
        g[start] = CELL_CLOSED;
        numbers[start] = nbd;
        return i64Push(walk, start);
    }

    int back = firstStep;
    int64_t current = start;
    for (;;) {
        int64_t next = current;
        int nextStep = back;
        int foundAt = 8;
        for (int turn = 1; turn <= 8; turn++) {
            const int index = (back - turn + 8) & 7;
            const int64_t cell = current + offsets[index];
            if (g[cell] != CELL_CLEAR) {
                next = cell;
                nextStep = index;
                foundAt = turn;
                break;
            }
        }
        const int eastAt = back == 0 ? 8 : back;
        borderMark(g, numbers, current, foundAt >= eastAt && g[current + 1] == CELL_CLEAR, nbd);
        if (!i64Push(walk, current)) return false;
        if (next == start && current == first) return true;
        back = (nextStep + 4) & 7;
        current = next;
    }
}

static bool borderWriteList(ObjList *list, const int64_t *items, size_t count) {
    if (count > (size_t)INT32_MAX) {
        return jaiThrow(vm.cRuntimeError, "grid_borders(): %zu results do not fit a list", count);
    }
    if (jaiListRefuseFixed(list)) return false;
    jaiGCBarrierObj(list);
    list->count = 0;
    if (!jaiListReserveExact(list, (int)count)) {
        return jaiThrow(vm.cRuntimeError, "grid_borders(): out of memory for %zu results", count);
    }
    if ((ListStore)list->stg == LIST_STORE_I64) {
        if (count > 0) memcpy(list->items, items, count * sizeof(int64_t));
    } else {
        Value *boxed = jaiListBox(list);
        for (size_t i = 0; i < count; i++) boxed[i] = INT_VAL(items[i]);
    }
    list->count = (int)count;
    jaiListTouch(list);
    return true;
}

JAI_INLINE void borderStep(int64_t difference, int64_t stride, int64_t *x, int64_t *y) {
    const int64_t down = difference > 1 ? 1 : (difference < -1 ? -1 : 0);
    *x += difference - down * stride;
    *y += down;
}

static bool borderEmit(BorderWork *work, int64_t stride, int64_t approx) {
    const size_t count = work->walk.count;
    const int64_t *cells = work->walk.items;
    I64Buf *points = &work->points;
    if (!i64Grow(points, count * 2)) return false;
    const int64_t first = cells[0] / stride;
    int64_t x = cells[0] - first * stride - 1;
    int64_t y = first - 1;
    if (approx == 2 && count > 2) {
        int64_t previous = cells[count - 1];
        int64_t current = cells[0];
        for (size_t index = 0; index < count; index++) {
            const int64_t following = cells[index + 1 < count ? index + 1 : 0];
            if (current - previous != following - current) {
                i64PushUnchecked(points, x);
                i64PushUnchecked(points, y);
            }
            borderStep(following - current, stride, &x, &y);
            previous = current;
            current = following;
        }
        return true;
    }
    for (size_t index = 0; index < count; index++) {
        i64PushUnchecked(points, x);
        i64PushUnchecked(points, y);
        if (index + 1 < count) borderStep(cells[index + 1] - cells[index], stride, &x, &y);
    }
    return true;
}

static bool primGridBorders(int argc, Value *args, Value *out) {
    (void)argc;
    const void *src = NULL;
    uint8_t srcStore = LIST_STORE_BOXED;
    const uint8_t *srcBytes = NULL;
    size_t srcCount = 0;
    JaiGpuBuffer *device = NULL;
    int64_t deviceBase = 0;
    if (IS_LIST(args[0])) {
        ObjList *items = AS_LIST(args[0]);
        src = items->items;
        srcStore = items->stg;
        srcCount = (size_t)items->count;
    } else if (IS_BYTES(args[0])) {
        ObjBytes *raw = AS_BYTES(args[0]);
        srcBytes = raw->data;
        srcCount = (size_t)raw->length;
    } else if (IS_INT(args[0])) {
        if (!jaiGpuBufferOf(args[0], 1, "grid_borders", &device, &deviceBase)) return false;
    } else {
        return jaiThrow(vm.cTypeError,
                        "grid_borders(): the source must be a list, bytes or a buffer, got %s",
                        jaiTypeNameStatic(args[0]));
    }

    int64_t origin, step, rows, cols, approx, outerOnly;
    if (!jaiStrWantInt(args[1], "grid_borders", "the origin", &origin)) return false;
    if (!jaiStrWantInt(args[2], "grid_borders", "the row step", &step)) return false;
    if (!jaiStrWantInt(args[3], "grid_borders", "the row count", &rows)) return false;
    if (!jaiStrWantInt(args[4], "grid_borders", "the column count", &cols)) return false;
    if (!jaiStrWantInt(args[5], "grid_borders", "the approximation", &approx)) return false;
    if (!jaiStrWantInt(args[6], "grid_borders", "the outer-only flag", &outerOnly)) return false;
    if (rows < 0 || cols < 0 || origin < 0 || step < 0) {
        return jaiThrow(vm.cValueError,
                        "grid_borders(): origin, step, rows and cols cannot be negative");
    }
    if (rows > 1 && step < cols) {
        return jaiThrow(vm.cValueError,
                        "grid_borders(): a row step of %lld is shorter than %lld columns",
                        (long long)step, (long long)cols);
    }
    if (approx != 1 && approx != 2) {
        return jaiThrow(vm.cValueError,
                        "grid_borders(): approximation %lld is neither 1 (every pixel) nor 2 (run ends)",
                        (long long)approx);
    }
    if (rows > INT32_MAX || cols > INT32_MAX || step > INT32_MAX || origin > INT32_MAX * 4LL) {
        return jaiThrow(vm.cValueError, "grid_borders(): %lldx%lld is too large",
                        (long long)rows, (long long)cols);
    }
    if (!IS_LIST(args[7]) || !IS_LIST(args[8])) {
        return jaiThrow(vm.cTypeError, "grid_borders(): meta and points must be lists");
    }
    ObjList *metaOut = AS_LIST(args[7]);
    ObjList *pointsOut = AS_LIST(args[8]);

    const int64_t reach = (rows == 0 || cols == 0) ? 0 : origin + (rows - 1) * step + cols;
    const float *srcFloats = NULL;
    if (device != NULL) {
        if (reach > 0) {
            srcFloats = jaiGpuMapRead(device, (size_t)deviceBase, (size_t)reach);
            if (srcFloats == NULL) {
                const char *why = jaiGpuTakeError();
                if (why[0] != '\0') {
                    return jaiThrow(vm.cRuntimeError,
                                    "grid_borders(): queued GPU work did not complete: %s", why);
                }
                return jaiThrow(vm.cValueError,
                                "grid_borders(): %lldx%lld at %lld with a step of %lld is outside the buffer",
                                (long long)rows, (long long)cols, (long long)origin, (long long)step);
            }
        }
    } else if ((size_t)reach > srcCount) {
        return jaiThrow(vm.cValueError,
                        "grid_borders(): %lldx%lld at %lld with a step of %lld needs %lld source values, got %zu",
                        (long long)rows, (long long)cols, (long long)origin, (long long)step,
                        (long long)reach, srcCount);
    }

    const int64_t stride = cols + 2;
    const int64_t total = stride * (rows + 2);
    if (total > (int64_t)INT32_MAX) {
        return jaiThrow(vm.cValueError, "grid_borders(): %lldx%lld is too large",
                        (long long)rows, (long long)cols);
    }
    BorderWork *work = &tWork;
    if (!borderGridReserve(work, (size_t)total)) {
        return jaiThrow(vm.cRuntimeError, "grid_borders(): out of memory for a %lldx%lld grid",
                        (long long)rows, (long long)cols);
    }
    uint8_t *g = work->cells;
    int32_t *numbers = work->numbers;

    memset(g, CELL_CLEAR, (size_t)stride);
    memset(g + (rows + 1) * stride, CELL_CLEAR, (size_t)stride);
    uint32_t bad = 0;
    BorderFill fill = {src, srcStore, srcBytes, srcFloats, (size_t)origin, (size_t)step,
                       g, (size_t)cols, (size_t)stride, &bad};
    jaiParallelChunks((size_t)rows, cols > 0 ? (JAI_BORDER_FILL_CHUNK / (size_t)cols) + 1 : 1,
                      borderFillRows, &fill);
    if (bad != 0) {
        const Value *boxed = (const Value *)src;
        for (int64_t y = 0; y < rows; y++) {
            for (int64_t x = 0; x < cols; x++) {
                const size_t i = (size_t)(origin + y * step + x);
                if (!IS_FLOAT(boxed[i]) && !IS_INT(boxed[i])) {
                    return jaiThrow(vm.cTypeError,
                                    "grid_borders(): source element %zu is %s, not a number",
                                    i, jaiTypeNameStatic(boxed[i]));
                }
            }
        }
    }

    static const int stepY[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    static const int stepX[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    int64_t offsets[8];
    for (int turn = 0; turn < 8; turn++) offsets[turn] = stepY[turn] * stride + stepX[turn];

    I64Buf *kinds = &work->kinds;
    I64Buf *meta = &work->meta;
    kinds->count = 0;
    meta->count = 0;
    work->points.count = 0;
    const bool holes = outerOnly == 0;
    bool ok = i64Push(kinds, 0) && i64Push(kinds, 0);
    int32_t nbd = 1;

    for (int64_t y = 0; ok && y < rows; y++) {
        const int64_t row = (y + 1) * stride + 1;
        const int64_t limit = row + cols;
        int64_t lastMark = -1;
        int64_t c = row;
        for (;;) {
            c = holes ? borderNextStart(g, c, limit, true, &lastMark)
                      : borderNextTopStart(g, c, limit, &lastMark);
            if (c >= limit) break;
            const uint8_t here = g[c];
            const bool outer = here == CELL_SET && g[c - 1] == CELL_CLEAR;
            int64_t parent = 1;
            if (holes) {
                const int32_t lastNbd = lastMark >= 0 ? numbers[lastMark] : 1;
                // kinds holds an (outer, parent) pair per border number, the frame first.
                const int64_t ancestor = kinds->items[(lastNbd - 1) * 2 + 1];
                if (kinds->items[(lastNbd - 1) * 2] != 0) parent = outer ? ancestor : lastNbd;
                else parent = outer ? lastNbd : ancestor;
            }

            nbd++;
            work->walk.count = 0;
            if (!borderFollow(g, numbers, offsets, c, outer ? 4 : 0, nbd, &work->walk) ||
                !borderEmit(work, stride, approx) || !i64Grow(meta, 3) || !i64Grow(kinds, 2)) {
                ok = false;
                break;
            }
            i64PushUnchecked(kinds, outer ? 1 : 0);
            i64PushUnchecked(kinds, parent);
            i64PushUnchecked(meta, outer ? 1 : 0);
            i64PushUnchecked(meta, parent);
            i64PushUnchecked(meta, (int64_t)(work->points.count / 2));

            lastMark = c;
            c++;
        }
    }

    if (!ok) return jaiThrow(vm.cRuntimeError, "grid_borders(): out of memory");
    jaiGCPushRoot(OBJ_VAL(metaOut));
    jaiGCPushRoot(OBJ_VAL(pointsOut));
    ok = borderWriteList(metaOut, meta->items, meta->count) &&
         borderWriteList(pointsOut, work->points.items, work->points.count);
    jaiGCPopRoots(2);
    if (!ok) return false;
    *out = NULL_VAL;
    return true;
}

JAI_INLINE bool borderInt(const ObjList *list, int i, int64_t *out) {
    if ((ListStore)list->stg == LIST_STORE_I64) {
        *out = ((const int64_t *)list->items)[i];
        return true;
    }
    const Value v = jaiListGet(list, i);
    if (!IS_INT(v)) return false;
    *out = AS_INT(v);
    return true;
}

static bool primGridBorderPoints(int argc, Value *args, Value *out) {
    (void)argc;
    if (!IS_CLASS(args[0])) {
        return jaiThrow(vm.cTypeError, "grid_border_points(): the first argument must be a class");
    }
    ObjClass *klass = AS_CLASS(args[0]);
    ObjList *meta, *xy, *chosen;
    int64_t dx, dy;
    if (!jaiArgList(args[1], 2, "grid_border_points", &meta)) return false;
    if (!jaiArgList(args[2], 3, "grid_border_points", &xy)) return false;
    if (!jaiArgList(args[3], 4, "grid_border_points", &chosen)) return false;
    if (!jaiStrWantInt(args[4], "grid_border_points", "the x offset", &dx)) return false;
    if (!jaiStrWantInt(args[5], "grid_border_points", "the y offset", &dy)) return false;
    *out = NULL_VAL;

    const int slotX = jaiClassFieldSlot(klass, jaiStringInternC("x"));
    const int slotY = jaiClassFieldSlot(klass, jaiStringInternC("y"));
    if (klass->fieldCount != 2 || slotX < 0 || slotY < 0) return true;

    const int borders = meta->count / 3;
    const int pairs = xy->count / 2;
    const int count = chosen->count;
    for (int c = 0; c < count; c++) {
        int64_t index, start = 0, stop;
        if (!borderInt(chosen, c, &index) || index < 0 || index >= borders) {
            return jaiThrow(vm.cValueError, "grid_border_points(): border %d is out of range", c);
        }
        if (index > 0 && !borderInt(meta, (int)index * 3 - 1, &start)) start = -1;
        if (!borderInt(meta, (int)index * 3 + 2, &stop)) stop = -1;
        if (start < 0 || stop < start || stop > pairs) {
            return jaiThrow(vm.cValueError, "grid_border_points(): border %lld's points are out of range",
                            (long long)index);
        }
    }

    ObjList *contours = jaiListNew(count);
    if (contours == NULL) return false;
    jaiGCPushRoot(OBJ_VAL(contours));
    contours->elemKind = FIELD_KIND_LIST;
    bool ok = jaiListReserveExact(contours, count);
    for (int c = 0; ok && c < count; c++) {
        int64_t index, start = 0, stop;
        borderInt(chosen, c, &index);
        if (index > 0) borderInt(meta, (int)index * 3 - 1, &start);
        borderInt(meta, (int)index * 3 + 2, &stop);
        const int length = (int)(stop - start);

        ObjList *points = jaiListNew(length);
        if (points == NULL) {
            ok = false;
            break;
        }
        jaiListBox(contours)[c] = OBJ_VAL(points);
        contours->count = c + 1;
        if (!jaiListReserveExact(points, length)) {
            ok = false;
            break;
        }
        Value *slots = length > 0 ? jaiListBox(points) : NULL;
        for (int i = 0; i < length; i++) {
            int64_t x, y;
            const int at = (int)start + i;
            if (!borderInt(xy, at * 2, &x) || !borderInt(xy, at * 2 + 1, &y)) {
                jaiGCPopRoot();
                return jaiThrow(vm.cTypeError, "grid_border_points(): a point is not a pair of ints");
            }
            if (__builtin_add_overflow(x, dx, &x) || __builtin_add_overflow(y, dy, &y)) {
                jaiGCPopRoot();
                return jaiThrow(vm.cOverflowError, "grid_border_points(): integer overflow");
            }
            ObjInstance *point = jaiInstanceNew(klass);
            if (point == NULL) {
                ok = false;
                break;
            }
            point->fields[slotX] = INT_VAL(x);
            point->fields[slotY] = INT_VAL(y);
            slots[i] = OBJ_VAL(point);
            points->count = i + 1;
        }
        jaiListTouch(points);
    }
    jaiGCPopRoot();
    if (!ok) return jaiThrow(vm.cRuntimeError, "grid_border_points(): out of memory");
    jaiListTouch(contours);
    *out = OBJ_VAL(contours);
    return true;
}

void jaiContoursRegisterPrimitives(ObjModule *ns) {
    jaiStrDefinePrim(ns, "grid_borders", primGridBorders, 9, 9);
    jaiStrDefinePrim(ns, "grid_border_points", primGridBorderPoints, 6, 6);
}
