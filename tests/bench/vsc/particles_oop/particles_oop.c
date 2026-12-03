#include <stdio.h>

#define PARTICLES 400
#define STEPS 160000
#define DT 0.001

typedef struct { double x, y, vx, vy, ax, ay; } Particle;

typedef struct Force Force;
struct Force {
    void (*apply)(const Force *, Particle *);
    double a, b, c;
};

static void gravity(const Force *f, Particle *p) { p->ay -= f->a; }

static void drag(const Force *f, Particle *p) {
    p->ax -= f->a * p->vx;
    p->ay -= f->a * p->vy;
}

static void spring(const Force *f, Particle *p) {
    p->ax += f->c * (f->a - p->x);
    p->ay += f->c * (f->b - p->y);
}

static void wind(const Force *f, Particle *p) { p->ax += f->a * (1.0 - p->y * p->y * 0.01); }

static void integrate(Particle *p, double dt) {
    p->vx += p->ax * dt;
    p->vy += p->ay * dt;
    p->x += p->vx * dt;
    p->y += p->vy * dt;
    p->ax = 0.0;
    p->ay = 0.0;
}

int main(void) {
    static Particle ps[PARTICLES];
    for (int i = 0; i < PARTICLES; i++) {
        Particle p = {(double)(i % 20) - 10.0, (double)(i / 20) - 10.0, (double)(i % 7) * 0.1, (double)(i % 5) * -0.1, 0.0, 0.0};
        ps[i] = p;
    }
    Force forces[4] = {{gravity, 9.81, 0, 0}, {drag, 0.1, 0, 0}, {spring, 0.0, 0.0, 2.0}, {wind, 0.5, 0, 0}};
    for (int s = 0; s < STEPS; s++)
        for (int i = 0; i < PARTICLES; i++) {
            for (int k = 0; k < 4; k++) forces[k].apply(&forces[k], &ps[i]);
            integrate(&ps[i], DT);
        }
    double sx = 0.0, sy = 0.0, sv = 0.0;
    for (int i = 0; i < PARTICLES; i++) {
        sx += ps[i].x;
        sy += ps[i].y;
        sv += ps[i].vx * ps[i].vx + ps[i].vy * ps[i].vy;
    }
    printf("%.9g\n%.9g\n%.9g\n", sx, sy, sv);
    return 0;
}
