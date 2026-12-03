#include <stdio.h>
#include <stdlib.h>

#define N 1000000L
#define REPS 80
#define CALLS 16000000L
#define MOD 1000000007L

typedef struct Closure Closure;
struct Closure {
    long (*fn)(const Closure *, long);
    long k;
    const Closure *f, *g;
};

static long adder_fn(const Closure *c, long x) { return x + c->k; }
static long scaler_fn(const Closure *c, long x) { return (x * c->k) % MOD; }
static long compose_fn(const Closure *c, long x) { return c->g->fn(c->g, c->f->fn(c->f, x)); }

typedef struct { long bias; } Env;

static long map_bias(long x, const Env *e) { return x * 3 + e->bias; }
static long half(long x) { return x / 2; }

int main(void) {
    long *xs = malloc(N * sizeof(long));
    for (long i = 0; i < N; i++) xs[i] = i * 7 % 1000;
    long acc = 0;
    long *tmp = malloc(N * sizeof(long));
    for (long r = 0; r < REPS; r++) {
        Env env = {r};
        long n = 0;
        for (long i = 0; i < N; i++) tmp[i] = map_bias(xs[i], &env);
        for (long i = 0; i < N; i++) if (tmp[i] % 2 == 0) tmp[n++] = tmp[i];
        for (long i = 0; i < n; i++) tmp[i] = half(tmp[i]);
        long red = 0;
        for (long i = 0; i < n; i++) red = (red + tmp[i]) % MOD;
        acc = (acc + red) % MOD;
    }
    Closure a3 = {adder_fn, 3, 0, 0}, s5 = {scaler_fn, 5, 0, 0}, a11 = {adder_fn, 11, 0, 0};
    Closure inner = {compose_fn, 0, &s5, &a11};
    Closure h = {compose_fn, 0, &a3, &inner};
    long t = 0;
    for (long i = 0; i < CALLS; i++) t = (t + h.fn(&h, i)) % MOD;
    long counter = 0;
    for (long i = 0; i < 1000000; i++) counter++;
    printf("%ld\n%ld\n%ld\n", acc, t, counter);
    return 0;
}
