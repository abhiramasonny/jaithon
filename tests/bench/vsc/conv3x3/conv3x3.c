#include <stdio.h>

#define W 1024
#define PASSES 800

static void blur(const float *src, float *dst, int w) {
    for (int y = 1; y < w - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            int i = y * w + x;
            dst[i] = (src[i - w - 1] + 2.0f * src[i - w] + src[i - w + 1]
                + 2.0f * src[i - 1] + 4.0f * src[i] + 2.0f * src[i + 1]
                + src[i + w - 1] + 2.0f * src[i + w] + src[i + w + 1]) * 0.0625f;
        }
}

int main(void) {
    static float a[W * W], b[W * W];
    for (int i = 0; i < W * W; i++) a[i] = (float)((double)((i * 37 + (i / W) * 11) % 256) / 255.0);
    for (int p = 0; p < PASSES; p++) {
        if (p % 2 == 0) blur(a, b, W); else blur(b, a, W);
    }
    double sum = 0.0;
    for (int i = 0; i < W * W; i++) sum += a[i];
    printf("%.3f\n", sum);
    return 0;
}
