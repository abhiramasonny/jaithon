// Round-trip tests for the LTV1 line table codec at edge cases a corpus misses, and a size check.
// A change that keeps the answers but grows the encoding should fail here.
#include <stdio.h>
#include <string.h>

#include "vm/bytecode/chunk.h"

static int failures = 0;

static void expect(int cond, const char *what) {
    if (!cond) { printf("FAIL: %s\n", what); failures++; }
}

static size_t encodeAll(uint8_t *buf, size_t cap, const LineEntry *es, int n) {
    size_t used = 0;
    for (int i = 0; i < n; i++) {
        used += jaiLtv1EncodeEntry(buf + used, cap - used,
                                   i > 0 ? &es[i - 1] : NULL, &es[i]);
    }
    return used;
}

static void roundTrip(const char *label, const LineEntry *es, int n) {
    uint8_t buf[4096];
    size_t used = encodeAll(buf, sizeof buf, es, n);
    expect(used <= sizeof buf, "encoded table fits the scratch buffer");

    for (int i = 0; i < n; i++) {
        uint32_t limit = (i + 1 < n) ? es[i + 1].offset : es[i].offset + 3;
        for (uint32_t off = es[i].offset; off < limit; off++) {
            uint32_t s = 0xDEADu, e = 0xBEEFu;
            bool ok = jaiLtv1Lookup(buf, used, off, &s, &e);
            if (!ok || s != es[i].span || e != es[i].spanEnd) {
                printf("FAIL: %s entry %d at offset %u: ok=%d got %u..%u "
                       "want %u..%u\n", label, i, off, (int)ok, s, e,
                       es[i].span, es[i].spanEnd);
                failures++;
                return;
            }
        }
    }
    expect(jaiLtv1Count(buf, used) == n, "entry count round-trips");
}

int main(void) {
    const LineEntry plain[] = {
        {0, 10, 20}, {4, 22, 30}, {9, 31, 44}, {17, 45, 46},
    };
    roundTrip("plain", plain, 4);

    const LineEntry backwards[] = {
        {0, 500, 520}, {3, 480, 495}, {6, 400, 460}, {12, 700, 705},
    };
    roundTrip("backwards", backwards, 4);

    const LineEntry empty[] = { {0, 7, 7}, {2, 7, 7}, {5, 9, 9} };
    roundTrip("zero-length", empty, 3);

    const LineEntry huge[] = {
        {0, 0xFFFFFFF0u, 0xFFFFFFFFu}, {8, 1, 2},
    };
    roundTrip("u32 extremes", huge, 2);

    const LineEntry single[] = { {0, 3, 9} };
    roundTrip("single entry", single, 1);

    {
        const LineEntry late[] = { {5, 100, 110} };
        uint8_t buf[64];
        size_t used = encodeAll(buf, sizeof buf, late, 1);
        uint32_t s = 0xAAAAu, e = 0xBBBBu;
        expect(!jaiLtv1Lookup(buf, used, 0, &s, &e),
               "offset before the first entry is not found");
        expect(s == 0xAAAAu && e == 0xBBBBu,
               "a miss leaves the caller's values untouched");
        expect(jaiLtv1Lookup(buf, used, 5, &s, &e), "offset at the entry hits");
        expect(s == 100 && e == 110, "and returns that entry's span");
    }

    {
        uint32_t s = 1, e = 2;
        expect(!jaiLtv1Lookup(NULL, 0, 0, &s, &e), "null stream is a miss");
        expect(jaiLtv1Count(NULL, 0) == 0, "null stream counts zero");
    }

    {
        const LineEntry es[] = { {0, 10, 20}, {4, 22, 30}, {9, 31, 44} };
        uint8_t buf[128];
        size_t used = encodeAll(buf, sizeof buf, es, 3);
        for (size_t cut = 0; cut < used; cut++) {
            uint32_t s = 0, e = 0;
            (void)jaiLtv1Lookup(buf, cut, 100, &s, &e);
            expect(jaiLtv1Count(buf, cut) <= 3, "truncated stream over-counts");
        }
    }

    {
        uint8_t buf[4096];
        size_t used = encodeAll(buf, sizeof buf, plain, 4);
        double perEntry = (double)used / 4.0;
        printf("linetable_ltv1: %.2f bytes/entry on the plain table "
               "(was 12.00)\n", perEntry);
        expect(perEntry < 6.0, "encoding is at least half the size of 12 bytes");
    }

    printf("linetable_ltv1: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
