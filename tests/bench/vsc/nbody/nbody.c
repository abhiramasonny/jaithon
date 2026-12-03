#include <stdio.h>
#include <math.h>

#define STEPS 20000000
#define SOLAR_MASS 39.47841760435743
#define DAYS 365.24

static double energy(const double *p) {
    double e = 0.0;
    for (int i = 0; i < 5; i++) {
        int a = i * 7;
        e += 0.5 * p[a + 6] * (p[a + 3] * p[a + 3] + p[a + 4] * p[a + 4] + p[a + 5] * p[a + 5]);
        for (int j = i + 1; j < 5; j++) {
            int b = j * 7;
            double dx = p[a] - p[b], dy = p[a + 1] - p[b + 1], dz = p[a + 2] - p[b + 2];
            e -= p[a + 6] * p[b + 6] / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    return e;
}

static void advance(double *p, double dt) {
    for (int i = 0; i < 5; i++) {
        int a = i * 7;
        for (int j = i + 1; j < 5; j++) {
            int b = j * 7;
            double dx = p[a] - p[b], dy = p[a + 1] - p[b + 1], dz = p[a + 2] - p[b + 2];
            double d2 = dx * dx + dy * dy + dz * dz;
            double mag = dt / (d2 * sqrt(d2));
            p[a + 3] -= dx * p[b + 6] * mag;
            p[a + 4] -= dy * p[b + 6] * mag;
            p[a + 5] -= dz * p[b + 6] * mag;
            p[b + 3] += dx * p[a + 6] * mag;
            p[b + 4] += dy * p[a + 6] * mag;
            p[b + 5] += dz * p[a + 6] * mag;
        }
    }
    for (int i = 0; i < 5; i++) {
        int a = i * 7;
        p[a] += dt * p[a + 3];
        p[a + 1] += dt * p[a + 4];
        p[a + 2] += dt * p[a + 5];
    }
}

int main(void) {
    double p[35] = {
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, SOLAR_MASS,
        4.84143144246472090, -1.16032004402742839, -0.103622044471123109,
        0.00166007664274403694 * DAYS, 0.00769901118419740425 * DAYS, -0.0000690460016972063023 * DAYS,
        0.000954791938424326609 * SOLAR_MASS,
        8.34336671824457987, 4.12479856412430479, -0.403523417114321381,
        -0.00276742510726862411 * DAYS, 0.00499852801234917238 * DAYS, 0.0000230417297573763929 * DAYS,
        0.000285885980666130812 * SOLAR_MASS,
        12.8943695621391310, -15.1111514016986312, -0.223307578892655734,
        0.00296460137564761618 * DAYS, 0.00237847173959480950 * DAYS, -0.0000296589568540237556 * DAYS,
        0.0000436624404335156298 * SOLAR_MASS,
        15.3796971148509165, -25.9193146099879641, 0.179258772950371181,
        0.00268067772490389322 * DAYS, 0.00162824170038242295 * DAYS, -0.0000951592254519715870 * DAYS,
        0.0000515138902046611451 * SOLAR_MASS,
    };
    double px = 0.0, py = 0.0, pz = 0.0;
    for (int i = 0; i < 5; i++) {
        px += p[i * 7 + 3] * p[i * 7 + 6];
        py += p[i * 7 + 4] * p[i * 7 + 6];
        pz += p[i * 7 + 5] * p[i * 7 + 6];
    }
    p[3] = -px / SOLAR_MASS;
    p[4] = -py / SOLAR_MASS;
    p[5] = -pz / SOLAR_MASS;
    printf("%.9f\n", energy(p));
    for (int s = 0; s < STEPS; s++) advance(p, 0.01);
    printf("%.9f\n", energy(p));
    return 0;
}
