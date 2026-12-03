#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define SIZE 1048576
#define REPS 100

static void make_table(uint32_t *table) {
    for (uint32_t n = 0; n < 256; n++) {
        uint32_t c = n;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        table[n] = c;
    }
}

static void fill(uint8_t *buf, long n) {
    uint64_t s = 42;
    for (long i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        buf[i] = (uint8_t)((s >> 40) & 255);
    }
}

static uint32_t crc(const uint32_t *table, const uint8_t *buf, long n, int reps) {
    uint32_t c = 0xFFFFFFFFu;
    for (int r = 0; r < reps; r++)
        for (long i = 0; i < n; i++) c = table[(c ^ buf[i]) & 255] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

int main(void) {
    static uint32_t table[256];
    uint8_t *buf = malloc(SIZE);
    make_table(table);
    fill(buf, SIZE);
    printf("%u\n", crc(table, buf, SIZE, REPS));
    return 0;
}
