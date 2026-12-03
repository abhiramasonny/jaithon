#include <stdio.h>

#define N 10

static void fannkuch(int n, long *out) {
    int perm[N], perm1[N], count[N];
    long max_flips = 0, checksum = 0, perm_count = 0;
    int r = n;
    for (int i = 0; i < n; i++) perm1[i] = i;
    int running = 1;
    while (running) {
        while (r != 1) {
            count[r - 1] = r;
            r--;
        }
        for (int i = 0; i < n; i++) perm[i] = perm1[i];
        long flips = 0;
        int k = perm[0];
        while (k != 0) {
            int lo = 0, hi = k;
            while (lo < hi) {
                int t = perm[lo];
                perm[lo] = perm[hi];
                perm[hi] = t;
                lo++;
                hi--;
            }
            flips++;
            k = perm[0];
        }
        if (flips > max_flips) max_flips = flips;
        if (perm_count % 2 == 0) checksum += flips; else checksum -= flips;
        int advancing = 1;
        while (advancing) {
            if (r == n) {
                running = 0;
                advancing = 0;
            } else {
                int p0 = perm1[0];
                for (int i = 0; i < r; i++) perm1[i] = perm1[i + 1];
                perm1[r] = p0;
                count[r]--;
                if (count[r] > 0) advancing = 0; else r++;
            }
        }
        perm_count++;
    }
    out[0] = checksum;
    out[1] = max_flips;
}

int main(void) {
    long res[2];
    fannkuch(N, res);
    printf("%ld\nPfannkuchen(%d) = %ld\n", res[0], N, res[1]);
    return 0;
}
