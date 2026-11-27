// Checks that the hardware CRC32 path matches the table path for every length and alignment.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/common.h"

#define BUF_BYTES (1u << 16)

int main(void) {
    uint8_t *buf = malloc(BUF_BYTES);
    if (buf == NULL) return 2;
    for (size_t i = 0; i < BUF_BYTES; i++) buf[i] = (uint8_t)(i * 31u + (i >> 8));

    long checked = 0, bad = 0;

    for (size_t align = 0; align < 16; align++) {
        for (size_t len = 0; len <= 512; len++) {
            uint32_t a = jaiCrc32(buf + align, len);
            uint32_t b = jaiCrc32Table(buf + align, len);
            checked++;
            if (a != b) {
                if (bad < 10) {
                    printf("MISMATCH align=%zu len=%zu hw=%08x table=%08x\n",
                           align, len, a, b);
                }
                bad++;
            }
        }
    }

    for (size_t len = 1024; len <= BUF_BYTES; len *= 2) {
        uint32_t a = jaiCrc32(buf, len);
        uint32_t b = jaiCrc32Table(buf, len);
        checked++;
        if (a != b) {
            printf("MISMATCH long len=%zu hw=%08x table=%08x\n", len, a, b);
            bad++;
        }
    }

    if (jaiCrc32(NULL, 16) != 0u || jaiCrc32Table(NULL, 16) != 0u) {
        printf("MISMATCH null buffer\n");
        bad++;
    }
    checked++;

    free(buf);
    printf("crc32_equiv: %ld checked, %ld mismatched\n", checked, bad);
    return bad == 0 ? 0 : 1;
}
