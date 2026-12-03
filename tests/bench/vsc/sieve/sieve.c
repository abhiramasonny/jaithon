#include <stdio.h>
#include <stdlib.h>

#define LIMIT 120000000L

int main(void) {
    unsigned char *flags = malloc(LIMIT + 1);
    for (long i = 0; i <= LIMIT; i++) flags[i] = 1;
    for (long p = 2; p * p <= LIMIT; p++) {
        if (flags[p])
            for (long q = p * p; q <= LIMIT; q += p) flags[q] = 0;
    }
    long count = 0, sum = 0;
    for (long i = 2; i <= LIMIT; i++)
        if (flags[i]) {
            count++;
            sum = (sum + i) % 1000000007L;
        }
    printf("%ld\n%ld\n", count, sum);
    return 0;
}
