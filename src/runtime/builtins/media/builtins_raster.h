/* builtins_raster.h — what builtins_raster*.c share: the surface a primitive
 * draws on, and the helpers more than one family of shapes calls. */
#ifndef JAI_BUILTINS_RASTER_H
#define JAI_BUILTINS_RASTER_H

#include <stdint.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "runtime/runtime.h"

#define JAI_XY_SHIFT 16
#define JAI_XY_ONE   (1 << JAI_XY_SHIFT)

/* Truncating toward zero, which is what jaicv's `trunc_div` computes with its
 * floor division plus a correction, and what C's `/` already does. */
JAI_INLINE int64_t truncDiv(int64_t a, int64_t b) { return a / b; }

/* Where a shape's pixels go: either boxed list elements or the floats a device
 * buffer holds. `origin` and `stride` place the first pixel and say how far
 * apart the rows are, so a view of a larger picture writes into the right part
 * of it. */
typedef struct {
    Value   *boxed;
    float   *raw;
    int64_t  capacity;
    int64_t  origin;
    int64_t  stride;
    int64_t  cols;
    int64_t  rows;
    int      cn;
    Value    colour[4];
    float    rawColour[4];
    bool     rawUniform;    /* every channel of rawColour holds the same bits */
} JaiSurface;

/* `run` pixels of the surface's colour, starting at (x, y). Out of range is
 * dropped rather than refused: a shape is clipped to the picture, and the
 * caller has already decided the shape is worth drawing. */
JAI_INLINE void surfaceRun(const JaiSurface *s, int64_t x, int64_t y, int64_t run) {
    if (run <= 0 || y < 0 || y >= s->rows) return;
    if (x < 0) {
        run += x;
        x = 0;
    }
    if (x + run > s->cols) run = s->cols - x;
    if (run <= 0) return;

    const int cn = s->cn;
    const int64_t base = s->origin + y * s->stride + x * (int64_t)cn;
    if (base < 0 || base + run * cn > s->capacity) return;
    /* The colour is read into locals before the first store. Read through
     * `s` inside the loop, every channel was loaded again after every store,
     * because a float store may alias the float array the colour lives in --
     * and the rows a thick stroke is made of are a few pixels each, so that
     * reload was most of the cost of drawing one. */
    if (s->raw != NULL) {
        float *write = s->raw + base;
        if (s->rawUniform) {
            /* Every channel the same, grey or white: one flat run, four
             * floats a store. Written out rather than left to the vectoriser,
             * whose checks and remainder loop cost more than the stores do on
             * the few pixels a row of a stroke is. */
            const float v = s->rawColour[0];
            int64_t n = run * cn;
#if defined(__aarch64__)
            const float32x4_t four = vdupq_n_f32(v);
            for (; n >= 4; n -= 4, write += 4) vst1q_f32(write, four);
#endif
            for (; n > 0; n--) *write++ = v;
            return;
        }
        const float c0 = s->rawColour[0], c1 = s->rawColour[1];
        const float c2 = s->rawColour[2], c3 = s->rawColour[3];
        if (cn == 3) {
            for (int64_t i = 0; i < run; i++, write += 3) {
                write[0] = c0;
                write[1] = c1;
                write[2] = c2;
            }
            return;
        }
        if (cn == 4) {
            for (int64_t i = 0; i < run; i++, write += 4) {
                write[0] = c0;
                write[1] = c1;
                write[2] = c2;
                write[3] = c3;
            }
            return;
        }
        for (int64_t i = 0; i < run; i++, write += 2) {
            write[0] = c0;
            write[1] = c1;
        }
        return;
    }
    Value colour[4];
    memcpy(colour, s->colour, sizeof colour);
    Value *write = s->boxed + base;
    for (int64_t i = 0; i < run; i++) {
        for (int c = 0; c < cn; c++) write[c] = colour[c];
        write += cn;
    }
}

/* The pixels of one clipped, normalised segment, in the order OpenCV's line
 * iterator walks them. */
typedef struct {
    int x, y;
    int dx, dy;
    int majorX, majorY;
    int minorX, minorY;
    int connectivity;
} JaiLineWalk;

bool readSurface(Value *args, int first, const char *fnName, JaiSurface *s);
void lineWalk(const JaiLineWalk *w, const JaiSurface *s);
bool clipAndOrient(int64_t cols, int64_t rows, int64_t x1, int64_t y1,
                   int64_t x2, int64_t y2, int connectivity, JaiLineWalk *w);
void convexFill(const JaiSurface *s, const int64_t *xs, const int64_t *ys,
                int count, int shift, int64_t delta1, int64_t delta2);
int64_t roundHalfEven(double value);

bool primFillStrokes(int argc, Value *args, Value *out);
bool primDrawOutlines(int argc, Value *args, Value *out);
bool primFillPolygons(int argc, Value *args, Value *out);
bool primBlendOutlines(int argc, Value *args, Value *out);
bool primBlendStrokes(int argc, Value *args, Value *out);

#endif /* JAI_BUILTINS_RASTER_H */
