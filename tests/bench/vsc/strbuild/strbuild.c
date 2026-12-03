#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ITEMS 5000000L
#define PIECES 3500000L

typedef struct { char *data; long len, cap; } Buf;

static void put(Buf *b, const char *s, long n) {
    if (b->len + n + 1 > b->cap) {
        b->cap = (b->cap + n + 1) * 2;
        b->data = realloc(b->data, b->cap);
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = 0;
}

int main(void) {
    Buf s = {0, 0, 0};
    char tmp[32];
    for (long i = 0; i < ITEMS; i++) {
        int n = snprintf(tmp, sizeof tmp, "%ld,", i % 1000);
        put(&s, tmp, n);
    }
    char **parts = malloc(PIECES * sizeof(char *));
    for (long i = 0; i < PIECES; i++) {
        int n = snprintf(tmp, sizeof tmp, "item-%ld", i);
        parts[i] = malloc(n + 1);
        memcpy(parts[i], tmp, n + 1);
    }
    Buf j = {0, 0, 0};
    for (long i = 0; i < PIECES; i++) {
        if (i) put(&j, ";", 1);
        put(&j, parts[i], (long)strlen(parts[i]));
    }
    long commas = 0;
    for (long i = 0; i < s.len; i++) if (s.data[i] == ',') commas++;
    commas += 1;
    long pieces = 1;
    for (long i = 0; i < j.len; i++) if (j.data[i] == ';') pieces++;
    printf("%ld\n%ld\n%ld\n%ld\n", s.len, commas, j.len, pieces);
    return 0;
}
