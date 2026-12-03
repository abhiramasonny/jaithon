#include <stdint.h>
#include <stdio.h>

#define N 200000000L
#define P1 2654435761u
#define P2 2246822519u
#define P3 3266489917u

static uint64_t mix(long n) {
    uint32_t h = 0x1234567;
    uint32_t acc = 0;
    uint64_t ones = 0;
    for (long i = 0; i < n; i++) {
        uint32_t v = (uint32_t)i * P3;
        h = h + v * P2;
        h = (h << 13) | (h >> 19);
        h = h * P1;
        h ^= h >> 15;
        uint32_t x = h;
        x = x - ((x >> 1) & 0x55555555u);
        x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
        x = (x + (x >> 4)) & 0x0F0F0F0Fu;
        x = (x * 0x01010101u) >> 24;
        ones += x;
        acc += h;
    }
    return (ones << 32) | acc;
}

int main(void) {
    uint64_t r = mix(N);
    printf("%llu\n%llu\n", (unsigned long long)(r >> 32), (unsigned long long)(r & 0xFFFFFFFFu));
    return 0;
}
