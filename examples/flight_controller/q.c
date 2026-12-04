#include "rt.h"
static const char *const bm_strings[] = {"t ", " ms roll ", " deg rate ", " rad/s", "state ", " ", "rates ", "motors ", "cycles per iteration ", " worst ", "ticks ", " overruns "};
#include <stdint.h>
#include <string.h>
#include <math.h>
typedef double tier_v2 __attribute__((vector_size(16)));
typedef float tier_v4 __attribute__((vector_size(16)));
static inline double tier_f(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }
static inline int64_t tier_fdiv(int64_t x, int64_t y) { int64_t q = x / y, r = x % y; if (r != 0 && ((r < 0) != (y < 0))) q -= 1; return q; }
static inline int64_t tier_fmod(int64_t x, int64_t y) { int64_t r = x % y; if (r != 0 && ((r < 0) != (y < 0))) r += y; return r; }
int64_t tier_fn_0(const int64_t *xs, const double *ds, int64_t *out);
int64_t tier_fn_1(const int64_t *xs, const double *ds, int64_t *out);
int64_t tier_fn_2(const int64_t *xs, const double *ds, int64_t *out);
int64_t tier_fn_3(const int64_t *xs, const double *ds, int64_t *out);
int64_t tier_fn_4(const int64_t *xs, const double *ds, int64_t *out);
int64_t tier_fn_5(const int64_t *xs, const double *ds, int64_t *out);
int64_t tier_fn_6(const int64_t *xs, const double *ds, int64_t *out);
int64_t tier_fn_7(const int64_t *xs, const double *ds, int64_t *out);
int64_t tier_fn_8(const int64_t *xs, const double *ds, int64_t *out);
int64_t tier_fn_0(const int64_t *xs, const double *ds, int64_t *out) {
    int64_t cx[64]; double cd[64]; int64_t cr[16]; int64_t st; (void)cx; (void)cd; (void)cr; (void)st;
    char * v0;
    int64_t v1;
    char * v2;
    int64_t v3;
    char * v4;
    int64_t v5;
    char * v6;
    int64_t v7;
    int64_t v10;
    int64_t v13;
    int64_t v17;
    double v436;
    double v441;
    double v445;
    double v449;
    double v454;
    double v458;
    double v462;
    double v468;
    double v472;
    double v476;
    double v480;
    int64_t v487;
    int64_t v493;
    int64_t v496;
    int64_t v22;
    int64_t v23;
    int64_t v24;
    double v25;
    int64_t v27;
    double v30;
    int64_t v31;
    double v32;
    int64_t v34;
    double v35;
    int64_t v37;
    double v38;
    double v40;
    double v41;
    double v43;
    double v44;
    double v45;
    int64_t v46;
    double v47;
    double v48;
    double v49;
    int64_t v50;
    double v51;
    double v52;
    double v53;
    double v56;
    double v59;
    double v60;
    double v63;
    double v64;
    double v67;
    double v68;
    double v71;
    double v74;
    double v75;
    double v78;
    double v79;
    double v82;
    double v83;
    double v86;
    double v89;
    double v90;
    double v93;
    double v94;
    double v97;
    double v98;
    int64_t v99;
    int64_t v102;
    double v663;
    double v508;
    double v509;
    int64_t v510;
    double v512;
    int64_t v513;
    double v515;
    int64_t v517;
    double v518;
    double v519;
    int64_t v520;
    double v521;
    double v522;
    double v523;
    double v524;
    int64_t v525;
    double v527;
    int64_t v528;
    double v530;
    int64_t v533;
    double v534;
    double v535;
    double v536;
    double v537;
    int64_t v539;
    double v540;
    double v542;
    double v543;
    double v544;
    double v547;
    double v548;
    double v549;
    double v550;
    double v551;
    double v552;
    int64_t v553;
    double v562;
    int64_t v563;
    double v565;
    int64_t v566;
    double v568;
    int64_t v570;
    double v571;
    double v572;
    int64_t v573;
    double v574;
    double v575;
    double v576;
    double v577;
    int64_t v578;
    double v580;
    int64_t v581;
    double v583;
    int64_t v586;
    double v587;
    double v588;
    double v589;
    double v590;
    int64_t v592;
    double v593;
    double v595;
    double v596;
    double v597;
    double v600;
    double v601;
    double v602;
    double v603;
    double v604;
    double v605;
    int64_t v606;
    double v615;
    int64_t v616;
    double v618;
    int64_t v619;
    double v621;
    int64_t v623;
    double v624;
    double v625;
    int64_t v626;
    double v627;
    double v628;
    double v629;
    double v630;
    int64_t v631;
    double v633;
    int64_t v634;
    double v636;
    int64_t v639;
    double v640;
    double v641;
    double v642;
    double v643;
    int64_t v645;
    double v646;
    double v648;
    double v649;
    double v650;
    double v653;
    double v654;
    double v655;
    double v656;
    double v657;
    double v658;
    int64_t v659;
    double v197;
    double v199;
    double v202;
    double v203;
    double v204;
    int64_t v205;
    double v207;
    int64_t v208;
    double v210;
    double v213;
    double v214;
    double v215;
    int64_t v216;
    double v218;
    int64_t v219;
    double v221;
    double v225;
    double v226;
    int64_t v227;
    double v229;
    int64_t v230;
    double v232;
    double v236;
    double v237;
    int64_t v238;
    double v240;
    int64_t v241;
    double v243;
    int64_t v244;
    double v248;
    double v249;
    double v251;
    double v252;
    double v254;
    double v255;
    double v258;
    double v259;
    double v264;
    double v267;
    double v270;
    double v271;
    double v277;
    double v280;
    double v283;
    double v284;
    double v286;
    double v289;
    double v291;
    double v295;
    double v296;
    double v297;
    double v300;
    double v302;
    double v303;
    double v304;
    double v307;
    double v309;
    double v310;
    double v311;
    double v314;
    double v315;
    double v316;
    double v317;
    double v318;
    double v319;
    double v320;
    double v322;
    double v324;
    double v326;
    double v328;
    double v330;
    double v331;
    double v332;
    double v333;
    double v334;
    double v335;
    double v336;
    double v337;
    double v338;
    double v339;
    double v340;
    double v341;
    double v342;
    double v343;
    double v344;
    double v345;
    double v346;
    double v347;
    double v348;
    double v349;
    double v350;
    double v351;
    double v352;
    double v353;
    double v354;
    double v355;
    double v356;
    double v357;
    double v358;
    double v359;
    double v360;
    double v361;
    double v362;
    double v363;
    double v364;
    int64_t v365;
    double v368;
    int64_t v369;
    double v371;
    double v372;
    double v375;
    double v378;
    double v381;
    int64_t v390;
    int64_t v391;
    int64_t v393;
    int64_t v394;
    int64_t v395;
    int64_t v396;
    double v398;
    double v401;
    double v402;
    double v403;
    double v406;
    double v407;
    double v408;
    double v410;
    double v411;
    double v412;
    double v413;
    int64_t v414;
    int64_t v416;
    int64_t v432;
    int64_t v433;
    int64_t v417;
    double v420;
    double v421;
    double v423;
    v0 = (char *)(intptr_t)xs[0];
    v1 = xs[1];
    v2 = (char *)(intptr_t)xs[2];
    v3 = xs[3];
    v4 = (char *)(intptr_t)xs[4];
    v5 = xs[5];
    v6 = (char *)(intptr_t)xs[6];
    v7 = xs[7];
    v10 = ((int64_t)0LL); if ((uint64_t)v10 >= (uint64_t)v1) { if (v10 < 0 && v10 + v1 >= 0) v10 += v1; else { out[0] = ((int64_t)0LL); out[1] = v1; out[2] = 0; return 2; } }
    ((double *)v0)[v10] = tier_f(0x3ff0000000000000ULL);
    v13 = ((int64_t)0LL); if ((uint64_t)v13 >= (uint64_t)v3) { if (v13 < 0 && v13 + v3 >= 0) v13 += v3; else { out[0] = ((int64_t)0LL); out[1] = v3; out[2] = 0; return 2; } }
    ((double *)v2)[v13] = tier_f(0x3fefa4033e5ee923ULL);
    v17 = ((int64_t)1LL); if ((uint64_t)v17 >= (uint64_t)v3) { if (v17 < 0 && v17 + v3 >= 0) v17 += v3; else { out[0] = ((int64_t)1LL); out[1] = v3; out[2] = 0; return 2; } }
    ((double *)v2)[v17] = tier_f(0x3fc320c9e9dfebd6ULL);
    { int64_t t0 = ((int64_t)0LL); int64_t t1 = ((int64_t)0LL); int64_t t2 = ((int64_t)0LL); double t3 = tier_f(0x0000000000000000ULL); v22 = t0; v23 = t1; v24 = t2; v25 = t3; goto b3; }
  b1:;
    { cx[0] = ((int64_t)4LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v436 = ((double *)v0)[v10];
    { cd[0] = v436; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)5LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v441 = ((double *)v0)[v31];
    { cd[0] = v441; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)5LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v445 = ((double *)v0)[v34];
    { cd[0] = v445; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)5LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v449 = ((double *)v0)[v37];
    { cd[0] = v449; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { st = tier_fn_3(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)6LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v454 = ((double *)v0)[v517];
    { cd[0] = v454; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)5LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v458 = ((double *)v0)[v570];
    { cd[0] = v458; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)5LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v462 = ((double *)v0)[v623];
    { cd[0] = v462; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { st = tier_fn_3(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)7LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v468 = ((double *)v6)[v553];
    { cd[0] = v468; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)5LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v472 = ((double *)v6)[v606];
    { cd[0] = v472; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)5LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v476 = ((double *)v6)[v659];
    { cd[0] = v476; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)5LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v480 = ((double *)v6)[v244];
    { cd[0] = v480; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)5LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cd[0] = v413; cx[0] = ((int64_t)9LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { st = tier_fn_3(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)8LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    v487 = tier_fdiv(v394, ((int64_t)1000LL));
    { cx[0] = v487; st = tier_fn_4(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)9LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = v396; st = tier_fn_4(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { st = tier_fn_3(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)10LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { st = tier_fn_5(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } v493 = cr[0]; }
    { cx[0] = v493; st = tier_fn_4(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)11LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { st = tier_fn_6(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } v496 = cr[0]; }
    { cx[0] = v496; st = tier_fn_4(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { st = tier_fn_3(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    return 0;
  b3:;
    { st = tier_fn_7(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { st = tier_fn_8(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } v27 = cr[0]; }
    v30 = ((double *)v0)[v10];
    v31 = ((int64_t)1LL); if ((uint64_t)v31 >= (uint64_t)v1) { if (v31 < 0 && v31 + v1 >= 0) v31 += v1; else { out[0] = ((int64_t)1LL); out[1] = v1; out[2] = 0; return 2; } }
    v32 = ((double *)v0)[v31];
    v34 = ((int64_t)2LL); if ((uint64_t)v34 >= (uint64_t)v1) { if (v34 < 0 && v34 + v1 >= 0) v34 += v1; else { out[0] = ((int64_t)2LL); out[1] = v1; out[2] = 0; return 2; } }
    v35 = ((double *)v0)[v34];
    v37 = ((int64_t)3LL); if ((uint64_t)v37 >= (uint64_t)v1) { if (v37 < 0 && v37 + v1 >= 0) v37 += v1; else { out[0] = ((int64_t)3LL); out[1] = v1; out[2] = 0; return 2; } }
    v38 = ((double *)v0)[v37];
    v40 = ((double *)v2)[v13];
    v41 = v30 * v40;
    v43 = ((double *)v2)[v17];
    v44 = v32 * v43;
    v45 = v41 + v44;
    v46 = ((int64_t)2LL); if ((uint64_t)v46 >= (uint64_t)v3) { if (v46 < 0 && v46 + v3 >= 0) v46 += v3; else { out[0] = ((int64_t)2LL); out[1] = v3; out[2] = 0; return 2; } }
    v47 = ((double *)v2)[v46];
    v48 = v35 * v47;
    v49 = v45 + v48;
    v50 = ((int64_t)3LL); if ((uint64_t)v50 >= (uint64_t)v3) { if (v50 < 0 && v50 + v3 >= 0) v50 += v3; else { out[0] = ((int64_t)3LL); out[1] = v3; out[2] = 0; return 2; } }
    v51 = ((double *)v2)[v50];
    v52 = v38 * v51;
    v53 = v49 + v52;
    v56 = v30 * v43;
    v59 = v32 * v40;
    v60 = v56 - v59;
    v63 = v35 * v51;
    v64 = v60 - v63;
    v67 = v38 * v47;
    v68 = v64 + v67;
    v71 = v30 * v47;
    v74 = v32 * v51;
    v75 = v71 + v74;
    v78 = v35 * v40;
    v79 = v75 - v78;
    v82 = v38 * v43;
    v83 = v79 - v82;
    v86 = v30 * v51;
    v89 = v32 * v47;
    v90 = v86 - v89;
    v93 = v35 * v43;
    v94 = v90 + v93;
    v97 = v38 * v40;
    v98 = v94 - v97;
    v99 = isnan(v53) || isnan(tier_f(0x0000000000000000ULL));
    if (v99) { out[0] = ((int64_t)11LL); return 10; }
    v102 = v53 < tier_f(0x0000000000000000ULL);
    v663 = v102 ? tier_f(0xbff0000000000000ULL) : tier_f(0x3ff0000000000000ULL);
    v508 = v663 * tier_f(0x4020000000000000ULL);
    v509 = v68 * v508;
    v510 = isnan(v509) || isnan(tier_f(0xc008000000000000ULL));
    if (v510) { out[0] = ((int64_t)101LL); return 10; }
    v512 = tier_f(0xc008000000000000ULL) > v509 ? tier_f(0xc008000000000000ULL) : v509;
    v513 = isnan(v512) || isnan(tier_f(0x4008000000000000ULL));
    if (v513) { out[0] = ((int64_t)100LL); return 10; }
    v515 = tier_f(0x4008000000000000ULL) < v512 ? tier_f(0x4008000000000000ULL) : v512;
    v517 = ((int64_t)4LL); if ((uint64_t)v517 >= (uint64_t)v1) { if (v517 < 0 && v517 + v1 >= 0) v517 += v1; else { out[0] = ((int64_t)4LL); out[1] = v1; out[2] = 0; return 2; } }
    v518 = ((double *)v0)[v517];
    v519 = v515 - v518;
    v520 = ((int64_t)0LL); if ((uint64_t)v520 >= (uint64_t)v5) { if (v520 < 0 && v520 + v5 >= 0) v520 += v5; else { out[0] = ((int64_t)0LL); out[1] = v5; out[2] = 0; return 2; } }
    v521 = ((double *)v4)[v520];
    v522 = tier_f(0x3feccccccccccccdULL) * v519;
    v523 = tier_f(0x3f50624dd2f1a9fcULL) * v522;
    v524 = v521 + v523;
    v525 = isnan(v524) || isnan(tier_f(0xbfd3333333333333ULL));
    if (v525) { out[0] = ((int64_t)101LL); return 10; }
    v527 = tier_f(0xbfd3333333333333ULL) > v524 ? tier_f(0xbfd3333333333333ULL) : v524;
    v528 = isnan(v527) || isnan(tier_f(0x3fd3333333333333ULL));
    if (v528) { out[0] = ((int64_t)100LL); return 10; }
    v530 = tier_f(0x3fd3333333333333ULL) < v527 ? tier_f(0x3fd3333333333333ULL) : v527;
    ((double *)v4)[v520] = v530;
    v533 = ((int64_t)6LL); if ((uint64_t)v533 >= (uint64_t)v5) { if (v533 < 0 && v533 + v5 >= 0) v533 += v5; else { out[0] = ((int64_t)6LL); out[1] = v5; out[2] = 0; return 2; } }
    v534 = ((double *)v4)[v533];
    v535 = v518 - v534;
    v536 = -v535;
    v537 = v536 / tier_f(0x3f50624dd2f1a9fcULL);
    v539 = ((int64_t)3LL); if ((uint64_t)v539 >= (uint64_t)v5) { if (v539 < 0 && v539 + v5 >= 0) v539 += v5; else { out[0] = ((int64_t)3LL); out[1] = v5; out[2] = 0; return 2; } }
    v540 = ((double *)v4)[v539];
    v542 = v537 - v540;
    v543 = tier_f(0x3fc999999999999aULL) * v542;
    v544 = v540 + v543;
    ((double *)v4)[v539] = v544;
    ((double *)v4)[v533] = v518;
    v547 = tier_f(0x3fbeb851eb851eb8ULL) * v519;
    v548 = ((double *)v4)[v520];
    v549 = v547 + v548;
    v550 = ((double *)v4)[v539];
    v551 = tier_f(0x3f4a36e2eb1c432dULL) * v550;
    v552 = v549 + v551;
    v553 = ((int64_t)0LL); if ((uint64_t)v553 >= (uint64_t)v7) { if (v553 < 0 && v553 + v7 >= 0) v553 += v7; else { out[0] = ((int64_t)0LL); out[1] = v7; out[2] = 0; return 2; } }
    ((double *)v6)[v553] = v552;
    v562 = v83 * v508;
    v563 = isnan(v562) || isnan(tier_f(0xc008000000000000ULL));
    if (v563) { out[0] = ((int64_t)101LL); return 10; }
    v565 = tier_f(0xc008000000000000ULL) > v562 ? tier_f(0xc008000000000000ULL) : v562;
    v566 = isnan(v565) || isnan(tier_f(0x4008000000000000ULL));
    if (v566) { out[0] = ((int64_t)100LL); return 10; }
    v568 = tier_f(0x4008000000000000ULL) < v565 ? tier_f(0x4008000000000000ULL) : v565;
    v570 = ((int64_t)5LL); if ((uint64_t)v570 >= (uint64_t)v1) { if (v570 < 0 && v570 + v1 >= 0) v570 += v1; else { out[0] = ((int64_t)5LL); out[1] = v1; out[2] = 0; return 2; } }
    v571 = ((double *)v0)[v570];
    v572 = v568 - v571;
    v573 = ((int64_t)1LL); if ((uint64_t)v573 >= (uint64_t)v5) { if (v573 < 0 && v573 + v5 >= 0) v573 += v5; else { out[0] = ((int64_t)1LL); out[1] = v5; out[2] = 0; return 2; } }
    v574 = ((double *)v4)[v573];
    v575 = tier_f(0x3feccccccccccccdULL) * v572;
    v576 = tier_f(0x3f50624dd2f1a9fcULL) * v575;
    v577 = v574 + v576;
    v578 = isnan(v577) || isnan(tier_f(0xbfd3333333333333ULL));
    if (v578) { out[0] = ((int64_t)101LL); return 10; }
    v580 = tier_f(0xbfd3333333333333ULL) > v577 ? tier_f(0xbfd3333333333333ULL) : v577;
    v581 = isnan(v580) || isnan(tier_f(0x3fd3333333333333ULL));
    if (v581) { out[0] = ((int64_t)100LL); return 10; }
    v583 = tier_f(0x3fd3333333333333ULL) < v580 ? tier_f(0x3fd3333333333333ULL) : v580;
    ((double *)v4)[v573] = v583;
    v586 = ((int64_t)7LL); if ((uint64_t)v586 >= (uint64_t)v5) { if (v586 < 0 && v586 + v5 >= 0) v586 += v5; else { out[0] = ((int64_t)7LL); out[1] = v5; out[2] = 0; return 2; } }
    v587 = ((double *)v4)[v586];
    v588 = v571 - v587;
    v589 = -v588;
    v590 = v589 / tier_f(0x3f50624dd2f1a9fcULL);
    v592 = ((int64_t)4LL); if ((uint64_t)v592 >= (uint64_t)v5) { if (v592 < 0 && v592 + v5 >= 0) v592 += v5; else { out[0] = ((int64_t)4LL); out[1] = v5; out[2] = 0; return 2; } }
    v593 = ((double *)v4)[v592];
    v595 = v590 - v593;
    v596 = tier_f(0x3fc999999999999aULL) * v595;
    v597 = v593 + v596;
    ((double *)v4)[v592] = v597;
    ((double *)v4)[v586] = v571;
    v600 = tier_f(0x3fbeb851eb851eb8ULL) * v572;
    v601 = ((double *)v4)[v573];
    v602 = v600 + v601;
    v603 = ((double *)v4)[v592];
    v604 = tier_f(0x3f4a36e2eb1c432dULL) * v603;
    v605 = v602 + v604;
    v606 = ((int64_t)1LL); if ((uint64_t)v606 >= (uint64_t)v7) { if (v606 < 0 && v606 + v7 >= 0) v606 += v7; else { out[0] = ((int64_t)1LL); out[1] = v7; out[2] = 0; return 2; } }
    ((double *)v6)[v606] = v605;
    v615 = v98 * v508;
    v616 = isnan(v615) || isnan(tier_f(0xc008000000000000ULL));
    if (v616) { out[0] = ((int64_t)101LL); return 10; }
    v618 = tier_f(0xc008000000000000ULL) > v615 ? tier_f(0xc008000000000000ULL) : v615;
    v619 = isnan(v618) || isnan(tier_f(0x4008000000000000ULL));
    if (v619) { out[0] = ((int64_t)100LL); return 10; }
    v621 = tier_f(0x4008000000000000ULL) < v618 ? tier_f(0x4008000000000000ULL) : v618;
    v623 = ((int64_t)6LL); if ((uint64_t)v623 >= (uint64_t)v1) { if (v623 < 0 && v623 + v1 >= 0) v623 += v1; else { out[0] = ((int64_t)6LL); out[1] = v1; out[2] = 0; return 2; } }
    v624 = ((double *)v0)[v623];
    v625 = v621 - v624;
    v626 = ((int64_t)2LL); if ((uint64_t)v626 >= (uint64_t)v5) { if (v626 < 0 && v626 + v5 >= 0) v626 += v5; else { out[0] = ((int64_t)2LL); out[1] = v5; out[2] = 0; return 2; } }
    v627 = ((double *)v4)[v626];
    v628 = tier_f(0x3feccccccccccccdULL) * v625;
    v629 = tier_f(0x3f50624dd2f1a9fcULL) * v628;
    v630 = v627 + v629;
    v631 = isnan(v630) || isnan(tier_f(0xbfd3333333333333ULL));
    if (v631) { out[0] = ((int64_t)101LL); return 10; }
    v633 = tier_f(0xbfd3333333333333ULL) > v630 ? tier_f(0xbfd3333333333333ULL) : v630;
    v634 = isnan(v633) || isnan(tier_f(0x3fd3333333333333ULL));
    if (v634) { out[0] = ((int64_t)100LL); return 10; }
    v636 = tier_f(0x3fd3333333333333ULL) < v633 ? tier_f(0x3fd3333333333333ULL) : v633;
    ((double *)v4)[v626] = v636;
    v639 = ((int64_t)8LL); if ((uint64_t)v639 >= (uint64_t)v5) { if (v639 < 0 && v639 + v5 >= 0) v639 += v5; else { out[0] = ((int64_t)8LL); out[1] = v5; out[2] = 0; return 2; } }
    v640 = ((double *)v4)[v639];
    v641 = v624 - v640;
    v642 = -v641;
    v643 = v642 / tier_f(0x3f50624dd2f1a9fcULL);
    v645 = ((int64_t)5LL); if ((uint64_t)v645 >= (uint64_t)v5) { if (v645 < 0 && v645 + v5 >= 0) v645 += v5; else { out[0] = ((int64_t)5LL); out[1] = v5; out[2] = 0; return 2; } }
    v646 = ((double *)v4)[v645];
    v648 = v643 - v646;
    v649 = tier_f(0x3fc999999999999aULL) * v648;
    v650 = v646 + v649;
    ((double *)v4)[v645] = v650;
    ((double *)v4)[v639] = v624;
    v653 = tier_f(0x3fbeb851eb851eb8ULL) * v625;
    v654 = ((double *)v4)[v626];
    v655 = v653 + v654;
    v656 = ((double *)v4)[v645];
    v657 = tier_f(0x3f4a36e2eb1c432dULL) * v656;
    v658 = v655 + v657;
    v659 = ((int64_t)2LL); if ((uint64_t)v659 >= (uint64_t)v7) { if (v659 < 0 && v659 + v7 >= 0) v659 += v7; else { out[0] = ((int64_t)2LL); out[1] = v7; out[2] = 0; return 2; } }
    ((double *)v6)[v659] = v658;
    v197 = ((double *)v6)[v553];
    v199 = ((double *)v6)[v606];
    v202 = tier_f(0x3fe0000000000000ULL) - v197;
    v203 = v199 + v202;
    v204 = v658 + v203;
    v205 = isnan(v204) || isnan(tier_f(0x0000000000000000ULL));
    if (v205) { out[0] = ((int64_t)101LL); return 10; }
    v207 = tier_f(0x0000000000000000ULL) > v204 ? tier_f(0x0000000000000000ULL) : v204;
    v208 = isnan(v207) || isnan(tier_f(0x3ff0000000000000ULL));
    if (v208) { out[0] = ((int64_t)100LL); return 10; }
    v210 = tier_f(0x3ff0000000000000ULL) < v207 ? tier_f(0x3ff0000000000000ULL) : v207;
    ((double *)v6)[v553] = v210;
    v213 = tier_f(0x3fe0000000000000ULL) + v197;
    v214 = v199 + v213;
    v215 = v214 - v658;
    v216 = isnan(v215) || isnan(tier_f(0x0000000000000000ULL));
    if (v216) { out[0] = ((int64_t)101LL); return 10; }
    v218 = tier_f(0x0000000000000000ULL) > v215 ? tier_f(0x0000000000000000ULL) : v215;
    v219 = isnan(v218) || isnan(tier_f(0x3ff0000000000000ULL));
    if (v219) { out[0] = ((int64_t)100LL); return 10; }
    v221 = tier_f(0x3ff0000000000000ULL) < v218 ? tier_f(0x3ff0000000000000ULL) : v218;
    ((double *)v6)[v606] = v221;
    v225 = v213 - v199;
    v226 = v658 + v225;
    v227 = isnan(v226) || isnan(tier_f(0x0000000000000000ULL));
    if (v227) { out[0] = ((int64_t)101LL); return 10; }
    v229 = tier_f(0x0000000000000000ULL) > v226 ? tier_f(0x0000000000000000ULL) : v226;
    v230 = isnan(v229) || isnan(tier_f(0x3ff0000000000000ULL));
    if (v230) { out[0] = ((int64_t)100LL); return 10; }
    v232 = tier_f(0x3ff0000000000000ULL) < v229 ? tier_f(0x3ff0000000000000ULL) : v229;
    ((double *)v6)[v659] = v232;
    v236 = v202 - v199;
    v237 = v236 - v658;
    v238 = isnan(v237) || isnan(tier_f(0x0000000000000000ULL));
    if (v238) { out[0] = ((int64_t)101LL); return 10; }
    v240 = tier_f(0x0000000000000000ULL) > v237 ? tier_f(0x0000000000000000ULL) : v237;
    v241 = isnan(v240) || isnan(tier_f(0x3ff0000000000000ULL));
    if (v241) { out[0] = ((int64_t)100LL); return 10; }
    v243 = tier_f(0x3ff0000000000000ULL) < v240 ? tier_f(0x3ff0000000000000ULL) : v240;
    v244 = ((int64_t)3LL); if ((uint64_t)v244 >= (uint64_t)v7) { if (v244 < 0 && v244 + v7 >= 0) v244 += v7; else { out[0] = ((int64_t)3LL); out[1] = v7; out[2] = 0; return 2; } }
    ((double *)v6)[v244] = v243;
    v248 = ((double *)v6)[v553];
    v249 = -v248;
    v251 = ((double *)v6)[v606];
    v252 = v249 + v251;
    v254 = ((double *)v6)[v659];
    v255 = v252 + v254;
    v258 = v255 - v243;
    v259 = tier_f(0x3fd8000000000000ULL) * v258;
    v264 = v248 + v251;
    v267 = v264 - v254;
    v270 = v267 - v243;
    v271 = tier_f(0x3fd8000000000000ULL) * v270;
    v277 = v248 - v251;
    v280 = v277 + v254;
    v283 = v280 - v243;
    v284 = tier_f(0x3fa999999999999aULL) * v283;
    v286 = ((double *)v0)[v517];
    v289 = ((double *)v0)[v570];
    v291 = ((double *)v0)[v623];
    v295 = v289 * tier_f(0x3f789374bc6a7efaULL);
    v296 = v291 * v295;
    v297 = v259 - v296;
    v300 = v297 / tier_f(0x3f7eb851eb851eb8ULL);
    v302 = v291 * tier_f(0xbf789374bc6a7efaULL);
    v303 = v286 * v302;
    v304 = v271 - v303;
    v307 = v304 / tier_f(0x3f7eb851eb851eb8ULL);
    v309 = tier_f(0x0000000000000000ULL) * v286;
    v310 = v289 * v309;
    v311 = v284 - v310;
    v314 = v311 / tier_f(0x3f8ba5e353f7ced9ULL);
    v315 = tier_f(0x3f50624dd2f1a9fcULL) * v300;
    v316 = v286 + v315;
    v317 = tier_f(0x3f50624dd2f1a9fcULL) * v307;
    v318 = v289 + v317;
    v319 = tier_f(0x3f50624dd2f1a9fcULL) * v314;
    v320 = v291 + v319;
    v322 = ((double *)v0)[v10];
    v324 = ((double *)v0)[v31];
    v326 = ((double *)v0)[v34];
    v328 = ((double *)v0)[v37];
    v330 = v316 * v324;
    v331 = v318 * v326;
    v332 = v330 + v331;
    v333 = v320 * v328;
    v334 = v332 + v333;
    v335 = v334 * tier_f(0x3f40624dd2f1a9fcULL);
    v336 = v322 - v335;
    v337 = v316 * v322;
    v338 = v320 * v326;
    v339 = v337 + v338;
    v340 = v318 * v328;
    v341 = v339 - v340;
    v342 = v341 * tier_f(0x3f40624dd2f1a9fcULL);
    v343 = v324 + v342;
    v344 = v318 * v322;
    v345 = v316 * v328;
    v346 = v344 + v345;
    v347 = v320 * v324;
    v348 = v346 - v347;
    v349 = v348 * tier_f(0x3f40624dd2f1a9fcULL);
    v350 = v326 + v349;
    v351 = v320 * v322;
    v352 = v318 * v324;
    v353 = v351 + v352;
    v354 = v316 * v326;
    v355 = v353 - v354;
    v356 = v355 * tier_f(0x3f40624dd2f1a9fcULL);
    v357 = v328 + v356;
    v358 = v336 * v336;
    v359 = v343 * v343;
    v360 = v358 + v359;
    v361 = v350 * v350;
    v362 = v360 + v361;
    v363 = v357 * v357;
    v364 = v362 + v363;
    v365 = !(v364 >= tier_f(0x0000000000000000ULL));
    if (v365) { out[0] = ((int64_t)10LL); { double t = v364; memcpy(&out[8], &t, 8); } return 40; }
    v368 = sqrt(v364);
    v369 = v368 == tier_f(0x0000000000000000ULL);
    if (v369) { return 5; }
    v371 = tier_f(0x3ff0000000000000ULL) / v368;
    v372 = v336 * v371;
    ((double *)v0)[v10] = v372;
    v375 = v343 * v371;
    ((double *)v0)[v31] = v375;
    v378 = v350 * v371;
    ((double *)v0)[v34] = v378;
    v381 = v357 * v371;
    ((double *)v0)[v37] = v381;
    ((double *)v0)[v517] = v316;
    ((double *)v0)[v570] = v318;
    ((double *)v0)[v623] = v320;
    { st = tier_fn_8(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } v390 = cr[0]; }
    if (__builtin_sub_overflow(v390, v27, &v391)) { out[0] = 1; return 3; }
    v393 = v391 & ((int64_t)4294967295LL);
    if (__builtin_add_overflow(v23, v393, &v394)) { out[0] = 0; return 3; }
    v395 = v393 > v24;
    if (v395) { { goto b22; } }
    { goto b23; }
  b21:;
    v398 = ((double *)v6)[v553];
    v401 = ((double *)v6)[v606];
    v402 = tier_f(0x4000000000000000ULL) * v401;
    v403 = v398 + v402;
    v406 = ((double *)v6)[v659];
    v407 = tier_f(0x4010000000000000ULL) * v406;
    v408 = v403 + v407;
    v410 = ((double *)v6)[v244];
    v411 = tier_f(0x4020000000000000ULL) * v410;
    v412 = v408 + v411;
    v413 = v25 + v412;
    v414 = tier_fmod(v22, ((int64_t)100LL));
    v416 = v414 == ((int64_t)99LL);
    if (v416) { { goto b25; } }
    { goto b24; }
  b22:;
    { int64_t t0 = v393; v396 = t0; goto b21; }
  b23:;
    { int64_t t0 = v24; v396 = t0; goto b21; }
  b24:;
    v432 = (int64_t)((uint64_t)v22 + (uint64_t)((int64_t)1LL));
    v433 = v432 < ((int64_t)1000LL);
    if (v433) { { int64_t t0 = v432; int64_t t1 = v394; int64_t t2 = v396; double t3 = v413; v22 = t0; v23 = t1; v24 = t2; v25 = t3; goto b3; } }
    { goto b1; }
  b25:;
    v417 = (int64_t)((uint64_t)v22 + (uint64_t)((int64_t)1LL));
    v420 = ((double *)v0)[v31];
    v421 = tier_f(0x405ca5dc1e7967cbULL) * v420;
    v423 = ((double *)v0)[v517];
    { cx[0] = ((int64_t)0LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = v417; st = tier_fn_4(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)1LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cd[0] = v421; cx[0] = ((int64_t)3LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)2LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cd[0] = v423; cx[0] = ((int64_t)4LL); st = tier_fn_2(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { cx[0] = ((int64_t)3LL); st = tier_fn_1(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { st = tier_fn_3(cx, cd, cr); if (st != 0) { memcpy(out, cr, sizeof cr); return st; } }
    { goto b24; }
}
int64_t tier_fn_1(const int64_t *xs, const double *ds, int64_t *out) { (void)xs; (void)ds; (void)out; bm_puts(bm_strings[xs[0]]); return 0; }
int64_t tier_fn_2(const int64_t *xs, const double *ds, int64_t *out) { (void)xs; (void)ds; (void)out; bm_putf(ds[0], xs[0]); return 0; }
int64_t tier_fn_3(const int64_t *xs, const double *ds, int64_t *out) { (void)xs; (void)ds; (void)out; bm_putnl(); return 0; }
int64_t tier_fn_4(const int64_t *xs, const double *ds, int64_t *out) { (void)xs; (void)ds; (void)out; bm_putint(xs[0]); return 0; }
int64_t tier_fn_5(const int64_t *xs, const double *ds, int64_t *out) { (void)xs; (void)ds; (void)out; out[0] = bm_ticks(); return 0; }
int64_t tier_fn_6(const int64_t *xs, const double *ds, int64_t *out) { (void)xs; (void)ds; (void)out; out[0] = bm_overruns(); return 0; }
int64_t tier_fn_7(const int64_t *xs, const double *ds, int64_t *out) { (void)xs; (void)ds; (void)out; bm_wait_tick(); return 0; }
int64_t tier_fn_8(const int64_t *xs, const double *ds, int64_t *out) { (void)xs; (void)ds; (void)out; out[0] = bm_cycles(); return 0; }

static double bm_list_0[7];
static double bm_list_1[4];
static double bm_list_2[9];
static double bm_list_3[4];
int bm_main(void) {
    int64_t xs[9]; double ds[1] = {0.0}; int64_t out[16];
    xs[0] = (int64_t)(intptr_t)bm_list_0; xs[1] = 7;
    xs[2] = (int64_t)(intptr_t)bm_list_1; xs[3] = 4;
    xs[4] = (int64_t)(intptr_t)bm_list_2; xs[5] = 9;
    xs[6] = (int64_t)(intptr_t)bm_list_3; xs[7] = 4;
    int64_t status = tier_fn_0(xs, ds, out);
    if (status != 0) bm_panic_status(status, out);
    return 0;
}
