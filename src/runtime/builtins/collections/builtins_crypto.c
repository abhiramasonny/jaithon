// Crypto for jairos security (`__prim__.bytes_*`): Ed25519, X25519, SHA-512 ported from TweetNaCl 20140427 (public
// domain), ChaCha20-Poly1305 (RFC 8439), AES-256-GCM (ARMv8 AES and PMULL when present) and system entropy.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__APPLE__)
#  include <sys/random.h>
#endif

#include "runtime/builtins/text/builtins_str.h"
#include "runtime/runtime.h"
#include "vm/gc.h"

#define FOR(i,n) for (i = 0;i < n;++i)
#define sv static void

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t i64;
typedef i64 gf[16];

static const u8 _9[32] = {9};
static const gf
  gf0,
  gf1 = {1},
  _121665 = {0xDB41,1},
  D = {0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070, 0xe898, 0x7779, 0x4079, 0x8cc7, 0xfe73, 0x2b6f, 0x6cee, 0x5203},
  D2 = {0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0, 0xd130, 0xeef3, 0x80f2, 0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406},
  X = {0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c, 0xdc5c, 0xfdd6, 0xe231, 0xc0a4, 0x53fe, 0xcd6e, 0x36d3, 0x2169},
  Y = {0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666},
  I = {0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43, 0xd7a7, 0x3dfb, 0x0099, 0x2b4d, 0xdf0b, 0x4fc1, 0x2480, 0x2b83};

static u64 dl64(const u8 *x)
{
  u64 i,u=0;
  FOR(i,8) u=(u<<8)|x[i];
  return u;
}


sv ts64(u8 *x,u64 u)
{
  int i;
  for (i = 7;i >= 0;--i) { x[i] = u; u >>= 8; }
}

static int vn(const u8 *x,const u8 *y,int n)
{
  int i;
  u32 d = 0;
  FOR(i,n) d |= x[i]^y[i];
  return (1 & ((d - 1) >> 8)) - 1;
}


static int crypto_verify_32(const u8 *x,const u8 *y)
{
  return vn(x,y,32);
}

sv set25519(gf r, const gf a)
{
  int i;
  FOR(i,16) r[i]=a[i];
}

sv car25519(gf o)
{
  int i;
  i64 c;
  FOR(i,16) {
    o[i]+=(1LL<<16);
    c=o[i]>>16;
    o[(i+1)*(i<15)]+=c-1+37*(c-1)*(i==15);
    o[i]-=c*65536;
  }
}

sv sel25519(gf p,gf q,int b)
{
  i64 t,i,c=~(b-1);
  FOR(i,16) {
    t= c&(p[i]^q[i]);
    p[i]^=t;
    q[i]^=t;
  }
}

sv pack25519(u8 *o,const gf n)
{
  int i,j,b;
  gf m,t;
  FOR(i,16) t[i]=n[i];
  car25519(t);
  car25519(t);
  car25519(t);
  FOR(j,2) {
    m[0]=t[0]-0xffed;
    for(i=1;i<15;i++) {
      m[i]=t[i]-0xffff-((m[i-1]>>16)&1);
      m[i-1]&=0xffff;
    }
    m[15]=t[15]-0x7fff-((m[14]>>16)&1);
    b=(m[15]>>16)&1;
    m[14]&=0xffff;
    sel25519(t,m,1-b);
  }
  FOR(i,16) {
    o[2*i]=t[i]&0xff;
    o[2*i+1]=t[i]>>8;
  }
}

static int neq25519(const gf a, const gf b)
{
  u8 c[32],d[32];
  pack25519(c,a);
  pack25519(d,b);
  return crypto_verify_32(c,d);
}

static u8 par25519(const gf a)
{
  u8 d[32];
  pack25519(d,a);
  return d[0]&1;
}

sv unpack25519(gf o, const u8 *n)
{
  int i;
  FOR(i,16) o[i]=n[2*i]+((i64)n[2*i+1]<<8);
  o[15]&=0x7fff;
}

sv A(gf o,const gf a,const gf b)
{
  int i;
  FOR(i,16) o[i]=a[i]+b[i];
}

sv Z(gf o,const gf a,const gf b)
{
  int i;
  FOR(i,16) o[i]=a[i]-b[i];
}

sv M(gf o,const gf a,const gf b)
{
  i64 i,j,t[31];
  FOR(i,31) t[i]=0;
  FOR(i,16) FOR(j,16) t[i+j]+=a[i]*b[j];
  FOR(i,15) t[i]+=38*t[i+16];
  FOR(i,16) o[i]=t[i];
  car25519(o);
  car25519(o);
}

sv S(gf o,const gf a)
{
  M(o,a,a);
}

sv inv25519(gf o,const gf i)
{
  gf c;
  int a;
  FOR(a,16) c[a]=i[a];
  for(a=253;a>=0;a--) {
    S(c,c);
    if(a!=2&&a!=4) M(c,c,i);
  }
  FOR(a,16) o[a]=c[a];
}

sv pow2523(gf o,const gf i)
{
  gf c;
  int a;
  FOR(a,16) c[a]=i[a];
  for(a=250;a>=0;a--) {
    S(c,c);
    if(a!=1) M(c,c,i);
  }
  FOR(a,16) o[a]=c[a];
}

static int crypto_scalarmult(u8 *q,const u8 *n,const u8 *p)
{
  u8 z[32];
  i64 x[80],r,i;
  gf a,b,c,d,e,f;
  FOR(i,31) z[i]=n[i];
  z[31]=(n[31]&127)|64;
  z[0]&=248;
  unpack25519(x,p);
  FOR(i,16) {
    b[i]=x[i];
    d[i]=a[i]=c[i]=0;
  }
  a[0]=d[0]=1;
  for(i=254;i>=0;--i) {
    r=(z[i>>3]>>(i&7))&1;
    sel25519(a,b,r);
    sel25519(c,d,r);
    A(e,a,c);
    Z(a,a,c);
    A(c,b,d);
    Z(b,b,d);
    S(d,e);
    S(f,a);
    M(a,c,a);
    M(c,b,e);
    A(e,a,c);
    Z(a,a,c);
    S(b,a);
    Z(c,d,f);
    M(a,c,_121665);
    A(a,a,d);
    M(c,c,a);
    M(a,d,f);
    M(d,b,x);
    S(b,e);
    sel25519(a,b,r);
    sel25519(c,d,r);
  }
  FOR(i,16) {
    x[i+16]=a[i];
    x[i+32]=c[i];
    x[i+48]=b[i];
    x[i+64]=d[i];
  }
  inv25519(x+32,x+32);
  M(x+16,x+16,x+32);
  pack25519(q,x+16);
  return 0;
}

static u64 R(u64 x,int c) { return (x >> c) | (x << (64 - c)); }
static u64 Ch(u64 x,u64 y,u64 z) { return (x & y) ^ (~x & z); }
static u64 Maj(u64 x,u64 y,u64 z) { return (x & y) ^ (x & z) ^ (y & z); }
static u64 Sigma0(u64 x) { return R(x,28) ^ R(x,34) ^ R(x,39); }
static u64 Sigma1(u64 x) { return R(x,14) ^ R(x,18) ^ R(x,41); }
static u64 sigma0(u64 x) { return R(x, 1) ^ R(x, 8) ^ (x >> 7); }
static u64 sigma1(u64 x) { return R(x,19) ^ R(x,61) ^ (x >> 6); }

static const u64 K[80] = 
{
  0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
  0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
  0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
  0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
  0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
  0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
  0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
  0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
  0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
  0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
  0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
  0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
  0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
  0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
  0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
  0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
  0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
  0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
  0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
  0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

static int crypto_hashblocks(u8 *x,const u8 *m,u64 n)
{
  u64 z[8],b[8],a[8],w[16],t;
  int i,j;

  FOR(i,8) z[i] = a[i] = dl64(x + 8 * i);

  while (n >= 128) {
    FOR(i,16) w[i] = dl64(m + 8 * i);

    FOR(i,80) {
      FOR(j,8) b[j] = a[j];
      t = a[7] + Sigma1(a[4]) + Ch(a[4],a[5],a[6]) + K[i] + w[i%16];
      b[7] = t + Sigma0(a[0]) + Maj(a[0],a[1],a[2]);
      b[3] += t;
      FOR(j,8) a[(j+1)%8] = b[j];
      if (i%16 == 15)
	FOR(j,16)
	  w[j] += w[(j+9)%16] + sigma0(w[(j+1)%16]) + sigma1(w[(j+14)%16]);
    }

    FOR(i,8) { a[i] += z[i]; z[i] = a[i]; }

    m += 128;
    n -= 128;
  }

  FOR(i,8) ts64(x+8*i,z[i]);

  return n;
}

static const u8 iv[64] = {
  0x6a,0x09,0xe6,0x67,0xf3,0xbc,0xc9,0x08,
  0xbb,0x67,0xae,0x85,0x84,0xca,0xa7,0x3b,
  0x3c,0x6e,0xf3,0x72,0xfe,0x94,0xf8,0x2b,
  0xa5,0x4f,0xf5,0x3a,0x5f,0x1d,0x36,0xf1,
  0x51,0x0e,0x52,0x7f,0xad,0xe6,0x82,0xd1,
  0x9b,0x05,0x68,0x8c,0x2b,0x3e,0x6c,0x1f,
  0x1f,0x83,0xd9,0xab,0xfb,0x41,0xbd,0x6b,
  0x5b,0xe0,0xcd,0x19,0x13,0x7e,0x21,0x79
} ;

static int crypto_hash(u8 *out,const u8 *m,u64 n)
{
  u8 h[64],x[256];
  u64 i,b = n;

  FOR(i,64) h[i] = iv[i];

  crypto_hashblocks(h,m,n);
  m += n;
  n &= 127;
  m -= n;

  FOR(i,256) x[i] = 0;
  FOR(i,n) x[i] = m[i];
  x[n] = 128;

  n = 256-128*(n<112);
  x[n-9] = b >> 61;
  ts64(x+n-8,b<<3);
  crypto_hashblocks(h,x,n);

  FOR(i,64) out[i] = h[i];

  return 0;
}

sv add(gf p[4],gf q[4])
{
  gf a,b,c,d,t,e,f,g,h;
  
  Z(a, p[1], p[0]);
  Z(t, q[1], q[0]);
  M(a, a, t);
  A(b, p[0], p[1]);
  A(t, q[0], q[1]);
  M(b, b, t);
  M(c, p[3], q[3]);
  M(c, c, D2);
  M(d, p[2], q[2]);
  A(d, d, d);
  Z(e, b, a);
  Z(f, d, c);
  A(g, d, c);
  A(h, b, a);

  M(p[0], e, f);
  M(p[1], h, g);
  M(p[2], g, f);
  M(p[3], e, h);
}

sv cswap(gf p[4],gf q[4],u8 b)
{
  int i;
  FOR(i,4)
    sel25519(p[i],q[i],b);
}

sv pack(u8 *r,gf p[4])
{
  gf tx, ty, zi;
  inv25519(zi, p[2]); 
  M(tx, p[0], zi);
  M(ty, p[1], zi);
  pack25519(r, ty);
  r[31] ^= par25519(tx) << 7;
}

sv scalarmult(gf p[4],gf q[4],const u8 *s)
{
  int i;
  set25519(p[0],gf0);
  set25519(p[1],gf1);
  set25519(p[2],gf1);
  set25519(p[3],gf0);
  for (i = 255;i >= 0;--i) {
    u8 b = (s[i/8]>>(i&7))&1;
    cswap(p,q,b);
    add(q,p);
    add(p,p);
    cswap(p,q,b);
  }
}

sv scalarbase(gf p[4],const u8 *s)
{
  gf q[4];
  set25519(q[0],X);
  set25519(q[1],Y);
  set25519(q[2],gf1);
  M(q[3],X,Y);
  scalarmult(p,q,s);
}

static const i64 L[32] = {0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10};

sv modL(u8 *r,i64 x[64])
{
  i64 carry,i,j;
  for (i = 63;i >= 32;--i) {
    carry = 0;
    for (j = i - 32;j < i - 12;++j) {
      x[j] += carry - 16 * x[i] * L[j - (i - 32)];
      carry = (x[j] + 128) >> 8;
      x[j] -= carry * 256;
    }
    x[j] += carry;
    x[i] = 0;
  }
  carry = 0;
  FOR(j,32) {
    x[j] += carry - (x[31] >> 4) * L[j];
    carry = x[j] >> 8;
    x[j] &= 255;
  }
  FOR(j,32) x[j] -= carry * L[j];
  FOR(i,32) {
    x[i+1] += x[i] >> 8;
    r[i] = x[i] & 255;
  }
}

sv reduce(u8 *r)
{
  i64 x[64],i;
  FOR(i,64) x[i] = (i64) r[i];
  FOR(i,64) r[i] = 0;
  modL(r,x);
}

static int crypto_sign(u8 *sm,u64 *smlen,const u8 *m,u64 n,const u8 *sk)
{
  u8 d[64],h[64],r[64];
  u64 i,j;
  i64 x[64];
  gf p[4];

  crypto_hash(d, sk, 32);
  d[0] &= 248;
  d[31] &= 127;
  d[31] |= 64;

  *smlen = n+64;
  FOR(i,n) sm[64 + i] = m[i];
  FOR(i,32) sm[32 + i] = d[32 + i];

  crypto_hash(r, sm+32, n+32);
  reduce(r);
  scalarbase(p,r);
  pack(sm,p);

  FOR(i,32) sm[i+32] = sk[i+32];
  crypto_hash(h,sm,n + 64);
  reduce(h);

  FOR(i,64) x[i] = 0;
  FOR(i,32) x[i] = (i64) r[i];
  FOR(i,32) FOR(j,32) x[i+j] += (i64) h[i] * (i64) d[j];
  modL(sm + 32,x);

  return 0;
}

static int unpackneg(gf r[4],const u8 p[32])
{
  gf t, chk, num, den, den2, den4, den6;
  set25519(r[2],gf1);
  unpack25519(r[1],p);
  S(num,r[1]);
  M(den,num,D);
  Z(num,num,r[2]);
  A(den,r[2],den);

  S(den2,den);
  S(den4,den2);
  M(den6,den4,den2);
  M(t,den6,num);
  M(t,t,den);

  pow2523(t,t);
  M(t,t,num);
  M(t,t,den);
  M(t,t,den);
  M(r[0],t,den);

  S(chk,r[0]);
  M(chk,chk,den);
  if (neq25519(chk, num)) M(r[0],r[0],I);

  S(chk,r[0]);
  M(chk,chk,den);
  if (neq25519(chk, num)) return -1;

  if (par25519(r[0]) == (p[31]>>7)) Z(r[0],gf0,r[0]);

  M(r[3],r[0],r[1]);
  return 0;
}

static int crypto_sign_open(u8 *m,u64 *mlen,const u8 *sm,u64 n,const u8 *pk)
{
  u64 i;
  u8 t[32],h[64];
  gf p[4],q[4];

  *mlen = -1;
  if (n < 64) return -1;

  if (unpackneg(q,pk)) return -1;

  FOR(i,n) m[i] = sm[i];
  FOR(i,32) m[i+32] = pk[i];
  crypto_hash(h,m,n);
  reduce(h);
  scalarmult(p,q,h);

  scalarbase(q,sm + 32);
  add(p,q);
  pack(t,p);

  n -= 64;
  if (crypto_verify_32(sm, t)) {
    FOR(i,n) m[i] = 0;
    return -1;
  }

  FOR(i,n) m[i] = sm[i + 64];
  *mlen = n;
  return 0;
}

static u32 le32(const u8 *p) { return (u32)p[0] | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24; }

static void put32(u8 *p, u32 v) {
    p[0] = (u8)v;
    p[1] = (u8)(v >> 8);
    p[2] = (u8)(v >> 16);
    p[3] = (u8)(v >> 24);
}

#define ROTL(v, n) (((v) << (n)) | ((v) >> (32 - (n))))
#define QR(a, b, c, d)                                                                             \
    a += b; d ^= a; d = ROTL(d, 16);                                                               \
    c += d; b ^= c; b = ROTL(b, 12);                                                               \
    a += b; d ^= a; d = ROTL(d, 8);                                                                \
    c += d; b ^= c; b = ROTL(b, 7)

static void chachaBlock(u8 out[64], const u8 key[32], u32 counter, const u8 nonce[12]) {
    u32 in[16], x[16];
    in[0] = 0x61707865;
    in[1] = 0x3320646e;
    in[2] = 0x79622d32;
    in[3] = 0x6b206574;
    for (int i = 0; i < 8; i++) in[4 + i] = le32(key + 4 * i);
    in[12] = counter;
    for (int i = 0; i < 3; i++) in[13 + i] = le32(nonce + 4 * i);
    memcpy(x, in, sizeof x);
    for (int i = 0; i < 10; i++) {
        QR(x[0], x[4], x[8], x[12]);
        QR(x[1], x[5], x[9], x[13]);
        QR(x[2], x[6], x[10], x[14]);
        QR(x[3], x[7], x[11], x[15]);
        QR(x[0], x[5], x[10], x[15]);
        QR(x[1], x[6], x[11], x[12]);
        QR(x[2], x[7], x[8], x[13]);
        QR(x[3], x[4], x[9], x[14]);
    }
    for (int i = 0; i < 16; i++) put32(out + 4 * i, x[i] + in[i]);
}

static void chachaXor(u8 *dst, const u8 *src, size_t length, const u8 key[32], u32 counter,
                      const u8 nonce[12]) {
    u8 block[64];
    while (length > 0) {
        chachaBlock(block, key, counter++, nonce);
        size_t n = length < 64 ? length : 64;
        for (size_t i = 0; i < n; i++) dst[i] = src[i] ^ block[i];
        dst += n;
        src += n;
        length -= n;
    }
    memset(block, 0, sizeof block);
}

typedef struct {
    u32 r[5], s[4], h[5];
    u8  pad[16];
} Poly;

static void polyInit(Poly *p, const u8 key[32]) {
    p->r[0] = le32(key) & 0x3ffffff;
    p->r[1] = (le32(key + 3) >> 2) & 0x3ffff03;
    p->r[2] = (le32(key + 6) >> 4) & 0x3ffc0ff;
    p->r[3] = (le32(key + 9) >> 6) & 0x3f03fff;
    p->r[4] = (le32(key + 12) >> 8) & 0x00fffff;
    for (int i = 0; i < 4; i++) p->s[i] = p->r[i + 1] * 5;
    memset(p->h, 0, sizeof p->h);
    memcpy(p->pad, key + 16, 16);
}

static void polyBlocks(Poly *p, const u8 *m, size_t length) {
    const u32 mask = 0x3ffffff;
    u32 r0 = p->r[0], r1 = p->r[1], r2 = p->r[2], r3 = p->r[3], r4 = p->r[4];
    u32 s1 = p->s[0], s2 = p->s[1], s3 = p->s[2], s4 = p->s[3];
    u32 h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4];
    while (length >= 16) {
        h0 += le32(m) & mask;
        h1 += (le32(m + 3) >> 2) & mask;
        h2 += (le32(m + 6) >> 4) & mask;
        h3 += (le32(m + 9) >> 6) & mask;
        h4 += (le32(m + 12) >> 8) | (1u << 24);
        u64 d0 = (u64)h0 * r0 + (u64)h1 * s4 + (u64)h2 * s3 + (u64)h3 * s2 + (u64)h4 * s1;
        u64 d1 = (u64)h0 * r1 + (u64)h1 * r0 + (u64)h2 * s4 + (u64)h3 * s3 + (u64)h4 * s2;
        u64 d2 = (u64)h0 * r2 + (u64)h1 * r1 + (u64)h2 * r0 + (u64)h3 * s4 + (u64)h4 * s3;
        u64 d3 = (u64)h0 * r3 + (u64)h1 * r2 + (u64)h2 * r1 + (u64)h3 * r0 + (u64)h4 * s4;
        u64 d4 = (u64)h0 * r4 + (u64)h1 * r3 + (u64)h2 * r2 + (u64)h3 * r1 + (u64)h4 * r0;
        u32 c = (u32)(d0 >> 26);
        h0 = (u32)d0 & mask;
        d1 += c;
        c = (u32)(d1 >> 26);
        h1 = (u32)d1 & mask;
        d2 += c;
        c = (u32)(d2 >> 26);
        h2 = (u32)d2 & mask;
        d3 += c;
        c = (u32)(d3 >> 26);
        h3 = (u32)d3 & mask;
        d4 += c;
        c = (u32)(d4 >> 26);
        h4 = (u32)d4 & mask;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= mask;
        h1 += c;
        m += 16;
        length -= 16;
    }
    p->h[0] = h0;
    p->h[1] = h1;
    p->h[2] = h2;
    p->h[3] = h3;
    p->h[4] = h4;
}

static void polyPadded(Poly *p, const u8 *m, size_t length) {
    size_t full = length & ~(size_t)15;
    polyBlocks(p, m, full);
    if (full < length) {
        u8 last[16] = {0};
        memcpy(last, m + full, length - full);
        polyBlocks(p, last, 16);
    }
}

static void polyFinish(Poly *p, u8 tag[16]) {
    const u32 mask = 0x3ffffff;
    u32 h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4];
    u32 c = h1 >> 26;
    h1 &= mask;
    h2 += c;
    c = h2 >> 26;
    h2 &= mask;
    h3 += c;
    c = h3 >> 26;
    h3 &= mask;
    h4 += c;
    c = h4 >> 26;
    h4 &= mask;
    h0 += c * 5;
    c = h0 >> 26;
    h0 &= mask;
    h1 += c;
    u32 g0 = h0 + 5;
    c = g0 >> 26;
    g0 &= mask;
    u32 g1 = h1 + c;
    c = g1 >> 26;
    g1 &= mask;
    u32 g2 = h2 + c;
    c = g2 >> 26;
    g2 &= mask;
    u32 g3 = h3 + c;
    c = g3 >> 26;
    g3 &= mask;
    u32 g4 = h4 + c - (1u << 26);
    u32 keep = (g4 >> 31) - 1;
    h0 = (h0 & ~keep) | (g0 & keep);
    h1 = (h1 & ~keep) | (g1 & keep);
    h2 = (h2 & ~keep) | (g2 & keep);
    h3 = (h3 & ~keep) | (g3 & keep);
    h4 = (h4 & ~keep) | (g4 & keep);
    u32 w0 = h0 | (h1 << 26);
    u32 w1 = (h1 >> 6) | (h2 << 20);
    u32 w2 = (h2 >> 12) | (h3 << 14);
    u32 w3 = (h3 >> 18) | (h4 << 8);
    u64 f = (u64)w0 + le32(p->pad);
    put32(tag, (u32)f);
    f = (u64)w1 + le32(p->pad + 4) + (f >> 32);
    put32(tag + 4, (u32)f);
    f = (u64)w2 + le32(p->pad + 8) + (f >> 32);
    put32(tag + 8, (u32)f);
    f = (u64)w3 + le32(p->pad + 12) + (f >> 32);
    put32(tag + 12, (u32)f);
    memset(p, 0, sizeof *p);
}

static void aeadTag(u8 tag[16], const u8 key[32], const u8 nonce[12], const u8 *aad, size_t aadLength,
                    const u8 *ct, size_t ctLength) {
    u8 block[64];
    chachaBlock(block, key, 0, nonce);
    Poly p;
    polyInit(&p, block);
    memset(block, 0, sizeof block);
    polyPadded(&p, aad, aadLength);
    polyPadded(&p, ct, ctLength);
    u8 lengths[16];
    for (int i = 0; i < 8; i++) {
        lengths[i] = (u8)((u64)aadLength >> (8 * i));
        lengths[8 + i] = (u8)((u64)ctLength >> (8 * i));
    }
    polyBlocks(&p, lengths, 16);
    polyFinish(&p, tag);
}

static bool argData(Value v, int index, const char *name, const u8 **data, size_t *length) {
    if (IS_BYTES(v)) {
        *data = AS_BYTES(v)->data;
        *length = AS_BYTES(v)->length;
        return true;
    }
    if (IS_STRING(v)) {
        *data = (const u8 *)AS_STRING(v)->chars;
        *length = AS_STRING(v)->length;
        return true;
    }
    return jaiThrow(vm.cTypeError, "%s(): argument %d must be bytes or str, got %s", name, index + 1,
                    jaiTypeNameStatic(v));
}

static bool argKey(Value v, int index, const char *name, size_t want, const u8 **data) {
    size_t length;
    if (!argData(v, index, name, data, &length)) return false;
    if (length != want)
        return jaiThrow(vm.cValueError, "%s(): argument %d must be %zu bytes, got %zu", name, index + 1, want,
                        length);
    return true;
}

static bool newBytes(size_t length, ObjBytes **out) {
    *out = jaiBytesNew(NULL, length);
    return *out != NULL;
}

static bool fillRandom(u8 *dst, size_t length) {
    while (length > 0) {
        size_t n = length < 256 ? length : 256;
        if (getentropy(dst, n) != 0) return false;
        dst += n;
        length -= n;
    }
    return true;
}

static bool primRandom(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t n;
    if (!jaiArgInt(args[0], 0, "bytes_random", &n)) return false;
    if (n < 0) return jaiThrow(vm.cValueError, "bytes_random(): length must be >= 0, got %lld", (long long)n);
    ObjBytes *b;
    if (!newBytes((size_t)n, &b)) return false;
    if (!fillRandom(b->data, (size_t)n))
        return jaiThrow(vm.cRuntimeError, "bytes_random(): the system entropy source failed");
    *out = OBJ_VAL(b);
    return true;
}

static bool primSha512(int argc, Value *args, Value *out) {
    (void)argc;
    const u8 *data;
    size_t length;
    if (!argData(args[0], 0, "bytes_sha512", &data, &length)) return false;
    ObjBytes *b;
    if (!newBytes(64, &b)) return false;
    crypto_hash(b->data, data, length);
    *out = OBJ_VAL(b);
    return true;
}

static void edPublic(u8 pk[32], const u8 seed[32]) {
    u8 d[64];
    gf p[4];
    crypto_hash(d, seed, 32);
    d[0] &= 248;
    d[31] &= 127;
    d[31] |= 64;
    scalarbase(p, d);
    pack(pk, p);
    memset(d, 0, sizeof d);
}

static bool primEdPublic(int argc, Value *args, Value *out) {
    (void)argc;
    const u8 *seed;
    if (!argKey(args[0], 0, "bytes_ed25519_public", 32, &seed)) return false;
    ObjBytes *b;
    if (!newBytes(32, &b)) return false;
    edPublic(b->data, seed);
    *out = OBJ_VAL(b);
    return true;
}

static bool primEdSign(int argc, Value *args, Value *out) {
    (void)argc;
    const u8 *seed, *msg;
    size_t length;
    if (!argKey(args[0], 0, "bytes_ed25519_sign", 32, &seed)) return false;
    if (!argData(args[1], 1, "bytes_ed25519_sign", &msg, &length)) return false;
    u8 sk[64];
    memcpy(sk, seed, 32);
    edPublic(sk + 32, seed);
    u8 *sm = (u8 *)malloc(length + 64);
    if (sm == NULL) return jaiThrow(vm.cRuntimeError, "bytes_ed25519_sign(): out of memory");
    u64 smLength;
    crypto_sign(sm, &smLength, msg, length, sk);
    memset(sk, 0, sizeof sk);
    ObjBytes *b = jaiBytesNew(sm, 64);
    free(sm);
    if (b == NULL) return false;
    *out = OBJ_VAL(b);
    return true;
}

static bool scalarBelowL(const u8 s[32]) {
    for (int i = 31; i >= 0; i--) {
        if (s[i] < L[i]) return true;
        if (s[i] > L[i]) return false;
    }
    return false;
}

static bool primEdVerify(int argc, Value *args, Value *out) {
    (void)argc;
    const u8 *pk, *msg, *sig;
    size_t length;
    if (!argKey(args[0], 0, "bytes_ed25519_verify", 32, &pk)) return false;
    if (!argData(args[1], 1, "bytes_ed25519_verify", &msg, &length)) return false;
    if (!argKey(args[2], 2, "bytes_ed25519_verify", 64, &sig)) return false;
    if (!scalarBelowL(sig + 32)) {
        *out = BOOL_VAL(false);
        return true;
    }
    u8 *sm = (u8 *)malloc(length + 64);
    u8 *m = (u8 *)malloc(length + 64);
    if (sm == NULL || m == NULL) {
        free(sm);
        free(m);
        return jaiThrow(vm.cRuntimeError, "bytes_ed25519_verify(): out of memory");
    }
    memcpy(sm, sig, 64);
    if (length > 0) memcpy(sm + 64, msg, length);
    u64 mLength;
    int bad = crypto_sign_open(m, &mLength, sm, length + 64, pk);
    free(sm);
    free(m);
    *out = BOOL_VAL(bad == 0);
    return true;
}

static bool primX25519(int argc, Value *args, Value *out) {
    (void)argc;
    const u8 *scalar, *point;
    if (!argKey(args[0], 0, "bytes_x25519", 32, &scalar)) return false;
    if (!argKey(args[1], 1, "bytes_x25519", 32, &point)) return false;
    u8 shared[32];
    crypto_scalarmult(shared, scalar, point);
    u8 any = 0;
    for (int i = 0; i < 32; i++) any |= shared[i];
    if (any == 0) {
        return jaiThrow(vm.cValueError,
                        "bytes_x25519(): the peer point has low order (the shared secret is all zero); refusing it");
    }
    ObjBytes *b = jaiBytesNew(shared, 32);
    memset(shared, 0, sizeof shared);
    if (b == NULL) return false;
    *out = OBJ_VAL(b);
    return true;
}

static bool primX25519Base(int argc, Value *args, Value *out) {
    (void)argc;
    const u8 *scalar;
    if (!argKey(args[0], 0, "bytes_x25519_base", 32, &scalar)) return false;
    ObjBytes *b;
    if (!newBytes(32, &b)) return false;
    crypto_scalarmult(b->data, scalar, _9);
    *out = OBJ_VAL(b);
    return true;
}

static bool primSeal(int argc, Value *args, Value *out) {
    (void)argc;
    const u8 *key, *nonce, *aad, *pt;
    size_t aadLength, ptLength;
    if (!argKey(args[0], 0, "bytes_aead_seal", 32, &key)) return false;
    if (!argKey(args[1], 1, "bytes_aead_seal", 12, &nonce)) return false;
    if (!argData(args[2], 2, "bytes_aead_seal", &aad, &aadLength)) return false;
    if (!argData(args[3], 3, "bytes_aead_seal", &pt, &ptLength)) return false;
    ObjBytes *b;
    if (!newBytes(ptLength + 16, &b)) return false;
    chachaXor(b->data, pt, ptLength, key, 1, nonce);
    aeadTag(b->data + ptLength, key, nonce, aad, aadLength, b->data, ptLength);
    *out = OBJ_VAL(b);
    return true;
}

static bool primOpen(int argc, Value *args, Value *out) {
    (void)argc;
    const u8 *key, *nonce, *aad, *ct;
    size_t aadLength, ctLength;
    if (!argKey(args[0], 0, "bytes_aead_open", 32, &key)) return false;
    if (!argKey(args[1], 1, "bytes_aead_open", 12, &nonce)) return false;
    if (!argData(args[2], 2, "bytes_aead_open", &aad, &aadLength)) return false;
    if (!argData(args[3], 3, "bytes_aead_open", &ct, &ctLength)) return false;
    if (ctLength < 16) {
        *out = NULL_VAL;
        return true;
    }
    size_t body = ctLength - 16;
    u8 tag[16];
    aeadTag(tag, key, nonce, aad, aadLength, ct, body);
    u32 diff = 0;
    for (int i = 0; i < 16; i++) diff |= (u32)(tag[i] ^ ct[body + i]);
    if (diff != 0) {
        *out = NULL_VAL;
        return true;
    }
    ObjBytes *b;
    if (!newBytes(body, &b)) return false;
    chachaXor(b->data, ct, body, key, 1, nonce);
    *out = OBJ_VAL(b);
    return true;
}

#if defined(__ARM_FEATURE_AES) && defined(__aarch64__)
#  include <arm_neon.h>
#  define GCM_HW 1
#else
#  define GCM_HW 0
#endif

static u8 gSbox[256];
static bool gSboxReady;

static u8 rotl8(u8 x, int n) { return (u8)((x << n) | (x >> (8 - n))); }

static void sboxInit(void) {
    if (gSboxReady) return;
    u8 p = 1, q = 1;
    do {
        p = (u8)(p ^ (u8)(p << 1) ^ ((p & 0x80) ? 0x1B : 0));
        q = (u8)(q ^ (u8)(q << 1));
        q = (u8)(q ^ (u8)(q << 2));
        q = (u8)(q ^ (u8)(q << 4));
        if (q & 0x80) q ^= 0x09;
        gSbox[p] = (u8)(q ^ rotl8(q, 1) ^ rotl8(q, 2) ^ rotl8(q, 3) ^ rotl8(q, 4) ^ 0x63);
    } while (p != 1);
    gSbox[0] = 0x63;
    gSboxReady = true;
}

typedef struct {
    u8  rk[240];
    u64 h[2];
    u64 hpow[4][2];
} Gcm;

static void aesExpand(u8 rk[240], const u8 key[32]) {
    static const u8 rcon[8] = {0, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40};
    memcpy(rk, key, 32);
    for (int i = 8; i < 60; i++) {
        u8 t[4];
        memcpy(t, rk + 4 * (i - 1), 4);
        if (i % 8 == 0) {
            u8 first = t[0];
            t[0] = (u8)(gSbox[t[1]] ^ rcon[i / 8]);
            t[1] = gSbox[t[2]];
            t[2] = gSbox[t[3]];
            t[3] = gSbox[first];
        } else if (i % 8 == 4) {
            for (int j = 0; j < 4; j++) t[j] = gSbox[t[j]];
        }
        for (int j = 0; j < 4; j++) rk[4 * i + j] = (u8)(rk[4 * (i - 8) + j] ^ t[j]);
    }
}

static u8 xtime(u8 x) { return (u8)((x << 1) ^ ((x & 0x80) ? 0x1B : 0)); }

static void aesBlockSoft(const u8 rk[240], const u8 in[16], u8 out[16]) {
    u8 s[16];
    for (int i = 0; i < 16; i++) s[i] = (u8)(in[i] ^ rk[i]);
    for (int r = 1; r <= 14; r++) {
        u8 t[16];
        for (int c = 0; c < 4; c++)
            for (int row = 0; row < 4; row++) t[4 * c + row] = gSbox[s[4 * ((c + row) % 4) + row]];
        if (r != 14) {
            for (int c = 0; c < 4; c++) {
                u8 *col = t + 4 * c;
                u8 a0 = col[0], a1 = col[1], a2 = col[2], a3 = col[3];
                u8 all = (u8)(a0 ^ a1 ^ a2 ^ a3);
                col[0] = (u8)(a0 ^ all ^ xtime((u8)(a0 ^ a1)));
                col[1] = (u8)(a1 ^ all ^ xtime((u8)(a1 ^ a2)));
                col[2] = (u8)(a2 ^ all ^ xtime((u8)(a2 ^ a3)));
                col[3] = (u8)(a3 ^ all ^ xtime((u8)(a3 ^ a0)));
            }
        }
        for (int i = 0; i < 16; i++) s[i] = (u8)(t[i] ^ rk[16 * r + i]);
    }
    memcpy(out, s, 16);
}

static u64 rbit64(u64 x) {
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    return x;
}

#if !GCM_HW
static u64 le64(const u8 *p) {
    u64 v;
    memcpy(&v, p, 8);
    return v;
}
#endif

static void put64(u8 *p, u64 v) { memcpy(p, &v, 8); }

static void clmul64(u64 a, u64 b, u64 *lo, u64 *hi) {
#if GCM_HW
    poly128_t r = vmull_p64((poly64_t)a, (poly64_t)b);
    uint64x2_t v = vreinterpretq_u64_p128(r);
    *lo = vgetq_lane_u64(v, 0);
    *hi = vgetq_lane_u64(v, 1);
#else
    u64 l = 0, h = 0;
    for (int i = 0; i < 64; i++) {
        if ((b >> i) & 1) {
            l ^= a << i;
            if (i) h ^= a >> (64 - i);
        }
    }
    *lo = l;
    *hi = h;
#endif
}

static void gfMulWide(u64 w[4], const u64 a[2], const u64 b[2]) {
    u64 l0, l1, h0, h1, m0, m1;
    clmul64(a[0], b[0], &l0, &l1);
    clmul64(a[1], b[1], &h0, &h1);
    clmul64(a[0] ^ a[1], b[0] ^ b[1], &m0, &m1);
    m0 ^= l0 ^ h0;
    m1 ^= l1 ^ h1;
    w[0] ^= l0;
    w[1] ^= l1 ^ m0;
    w[2] ^= h0 ^ m1;
    w[3] ^= h1;
}

static void gfReduce(u64 r[2], const u64 w[4]) {
    u64 r0 = w[0], r1 = w[1], r2 = w[2], r3 = w[3];
    u64 c0l, c0h, c1l, c1h, dl, dh;
    clmul64(r2, 0x87, &c0l, &c0h);
    clmul64(r3, 0x87, &c1l, &c1h);
    clmul64(c1h, 0x87, &dl, &dh);
    r[0] = r0 ^ c0l ^ dl;
    r[1] = r1 ^ c0h ^ c1l;
}

static void gfMul(u64 r[2], const u64 a[2], const u64 b[2]) {
    u64 w[4] = {0, 0, 0, 0};
    gfMulWide(w, a, b);
    gfReduce(r, w);
}

static void blockToField(const u8 b[16], u64 out[2]) {
#if GCM_HW
    uint64x2_t v = vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(b)));
    out[0] = vgetq_lane_u64(v, 0);
    out[1] = vgetq_lane_u64(v, 1);
#else
    out[0] = rbit64(le64(b));
    out[1] = rbit64(le64(b + 8));
#endif
}

static void gcmEncryptBlock(const Gcm *g, const u8 in[16], u8 out[16]);

static void gcmInit(Gcm *g, const u8 key[32]) {
    sboxInit();
    aesExpand(g->rk, key);
    u8 zero[16] = {0}, h[16];
    gcmEncryptBlock(g, zero, h);
    blockToField(h, g->h);
    memcpy(g->hpow[0], g->h, sizeof g->h);
    for (int i = 1; i < 4; i++) gfMul(g->hpow[i], g->hpow[i - 1], g->h);
}

#if GCM_HW
static void gcmEncryptBlock(const Gcm *g, const u8 in[16], u8 out[16]) {
    uint8x16_t b = vld1q_u8(in);
    for (int r = 0; r < 13; r++) b = vaesmcq_u8(vaeseq_u8(b, vld1q_u8(g->rk + 16 * r)));
    b = veorq_u8(vaeseq_u8(b, vld1q_u8(g->rk + 16 * 13)), vld1q_u8(g->rk + 16 * 14));
    vst1q_u8(out, b);
}
#else
static void gcmEncryptBlock(const Gcm *g, const u8 in[16], u8 out[16]) { aesBlockSoft(g->rk, in, out); }
#endif

static void ctrInc(u8 ctr[16]) {
    u32 c = (u32)ctr[12] << 24 | (u32)ctr[13] << 16 | (u32)ctr[14] << 8 | ctr[15];
    c++;
    ctr[12] = (u8)(c >> 24);
    ctr[13] = (u8)(c >> 16);
    ctr[14] = (u8)(c >> 8);
    ctr[15] = (u8)c;
}

static void gcmCtr(const Gcm *g, u8 ctr[16], u8 *dst, const u8 *src, size_t length) {
#if GCM_HW
    uint8x16_t rk[15];
    for (int r = 0; r < 15; r++) rk[r] = vld1q_u8(g->rk + 16 * r);
    while (length >= 64) {
        u8 c[64];
        for (int k = 0; k < 4; k++) {
            memcpy(c + 16 * k, ctr, 16);
            ctrInc(ctr);
        }
        uint8x16_t b0 = vld1q_u8(c), b1 = vld1q_u8(c + 16), b2 = vld1q_u8(c + 32), b3 = vld1q_u8(c + 48);
        for (int r = 0; r < 13; r++) {
            b0 = vaesmcq_u8(vaeseq_u8(b0, rk[r]));
            b1 = vaesmcq_u8(vaeseq_u8(b1, rk[r]));
            b2 = vaesmcq_u8(vaeseq_u8(b2, rk[r]));
            b3 = vaesmcq_u8(vaeseq_u8(b3, rk[r]));
        }
        b0 = veorq_u8(vaeseq_u8(b0, rk[13]), rk[14]);
        b1 = veorq_u8(vaeseq_u8(b1, rk[13]), rk[14]);
        b2 = veorq_u8(vaeseq_u8(b2, rk[13]), rk[14]);
        b3 = veorq_u8(vaeseq_u8(b3, rk[13]), rk[14]);
        vst1q_u8(dst, veorq_u8(b0, vld1q_u8(src)));
        vst1q_u8(dst + 16, veorq_u8(b1, vld1q_u8(src + 16)));
        vst1q_u8(dst + 32, veorq_u8(b2, vld1q_u8(src + 32)));
        vst1q_u8(dst + 48, veorq_u8(b3, vld1q_u8(src + 48)));
        dst += 64;
        src += 64;
        length -= 64;
    }
#endif
    while (length > 0) {
        u8 ks[16];
        gcmEncryptBlock(g, ctr, ks);
        ctrInc(ctr);
        size_t n = length < 16 ? length : 16;
        for (size_t i = 0; i < n; i++) dst[i] = src[i] ^ ks[i];
        dst += n;
        src += n;
        length -= n;
    }
}

#if GCM_HW
static inline uint64x2_t pmullLo(uint64x2_t a, uint64x2_t b) {
    return vreinterpretq_u64_p128(vmull_p64((poly64_t)vgetq_lane_u64(a, 0), (poly64_t)vgetq_lane_u64(b, 0)));
}

static inline uint64x2_t pmullHi(uint64x2_t a, uint64x2_t b) {
    return vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(a), vreinterpretq_p64_u64(b)));
}

static inline void vMulAcc(uint64x2_t a, uint64x2_t b, uint64x2_t bk, uint64x2_t *lo, uint64x2_t *mid,
                           uint64x2_t *hi) {
    *lo = veorq_u64(*lo, pmullLo(a, b));
    *hi = veorq_u64(*hi, pmullHi(a, b));
    uint64x2_t ak = veorq_u64(a, vextq_u64(a, a, 1));
    *mid = veorq_u64(*mid, pmullLo(ak, bk));
}

static inline uint64x2_t vReduce(uint64x2_t lo, uint64x2_t mid, uint64x2_t hi) {
    mid = veorq_u64(mid, veorq_u64(lo, hi));
    uint64x2_t zero = vdupq_n_u64(0);
    uint64x2_t w01 = veorq_u64(lo, vextq_u64(zero, mid, 1));
    uint64x2_t w23 = veorq_u64(hi, vextq_u64(mid, zero, 1));
    uint64x2_t p = vdupq_n_u64(0x87);
    uint64x2_t c = pmullLo(w23, p);
    uint64x2_t d = pmullHi(w23, p);
    uint64x2_t e = pmullHi(d, p);
    return veorq_u64(veorq_u64(w01, c), veorq_u64(vextq_u64(zero, d, 1), e));
}

static inline uint64x2_t vField(const u8 *b) { return vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(b))); }

static void ghashHw(const Gcm *g, u64 y[2], const u8 *m, size_t length) {
    uint64x2_t acc = vld1q_u64(y);
    uint64x2_t h[4], hk[4];
    for (int i = 0; i < 4; i++) {
        h[i] = vld1q_u64(g->hpow[i]);
        hk[i] = veorq_u64(h[i], vextq_u64(h[i], h[i], 1));
    }
    uint64x2_t zero = vdupq_n_u64(0);
    while (length >= 64) {
        uint64x2_t lo = zero, mid = zero, hi = zero;
        vMulAcc(veorq_u64(acc, vField(m)), h[3], hk[3], &lo, &mid, &hi);
        vMulAcc(vField(m + 16), h[2], hk[2], &lo, &mid, &hi);
        vMulAcc(vField(m + 32), h[1], hk[1], &lo, &mid, &hi);
        vMulAcc(vField(m + 48), h[0], hk[0], &lo, &mid, &hi);
        acc = vReduce(lo, mid, hi);
        m += 64;
        length -= 64;
    }
    while (length > 0) {
        u8 block[16] = {0};
        size_t n = length < 16 ? length : 16;
        memcpy(block, m, n);
        uint64x2_t lo = zero, mid = zero, hi = zero;
        vMulAcc(veorq_u64(acc, vField(block)), h[0], hk[0], &lo, &mid, &hi);
        acc = vReduce(lo, mid, hi);
        m += n;
        length -= n;
    }
    vst1q_u64(y, acc);
}
#endif

#if !GCM_HW
static void ghashFour(const Gcm *g, u64 y[2], const u8 *m) {
    u64 x0[2], x1[2], x2[2], x3[2], w[4] = {0, 0, 0, 0};
    blockToField(m, x0);
    blockToField(m + 16, x1);
    blockToField(m + 32, x2);
    blockToField(m + 48, x3);
    x0[0] ^= y[0];
    x0[1] ^= y[1];
    gfMulWide(w, x0, g->hpow[3]);
    gfMulWide(w, x1, g->hpow[2]);
    gfMulWide(w, x2, g->hpow[1]);
    gfMulWide(w, x3, g->hpow[0]);
    gfReduce(y, w);
}

#endif

static void ghash(const Gcm *g, u64 y[2], const u8 *m, size_t length) {
#if GCM_HW
    ghashHw(g, y, m, length);
#else
    while (length >= 64) {
        ghashFour(g, y, m);
        m += 64;
        length -= 64;
    }
    while (length > 0) {
        u8 block[16] = {0};
        size_t n = length < 16 ? length : 16;
        memcpy(block, m, n);
        u64 x[2];
        blockToField(block, x);
        x[0] ^= y[0];
        x[1] ^= y[1];
        gfMul(y, x, g->h);
        m += n;
        length -= n;
    }
#endif
}

static void gcmFinish(const Gcm *g, u64 y[2], const u8 nonce[12], size_t aadLength, size_t ctLength, u8 tag[16]) {
    u8 lens[16];
    u64 abits = (u64)aadLength * 8, cbits = (u64)ctLength * 8;
    for (int i = 0; i < 8; i++) {
        lens[i] = (u8)(abits >> (56 - 8 * i));
        lens[8 + i] = (u8)(cbits >> (56 - 8 * i));
    }
    ghash(g, y, lens, 16);
    u8 s[16];
    put64(s, rbit64(y[0]));
    put64(s + 8, rbit64(y[1]));
    u8 j0[16], ek[16];
    memcpy(j0, nonce, 12);
    j0[12] = 0;
    j0[13] = 0;
    j0[14] = 0;
    j0[15] = 1;
    gcmEncryptBlock(g, j0, ek);
    for (int i = 0; i < 16; i++) tag[i] = (u8)(s[i] ^ ek[i]);
}

static void gcmTag(const Gcm *g, const u8 nonce[12], const u8 *aad, size_t aadLength, const u8 *ct, size_t ctLength,
                   u8 tag[16]) {
    u64 y[2] = {0, 0};
    ghash(g, y, aad, aadLength);
    ghash(g, y, ct, ctLength);
    gcmFinish(g, y, nonce, aadLength, ctLength, tag);
}

static void gcmSealFused(const Gcm *g, const u8 nonce[12], const u8 *aad, size_t aadLength, u8 *dst, const u8 *src,
                         size_t length, u8 tag[16]) {
    u8 ctr[16], chunk[4096];
    memcpy(ctr, nonce, 12);
    ctr[12] = 0;
    ctr[13] = 0;
    ctr[14] = 0;
    ctr[15] = 2;
    u64 y[2] = {0, 0};
    ghash(g, y, aad, aadLength);
    size_t done = 0;
    while (done < length) {
        size_t n = length - done < sizeof chunk ? length - done : sizeof chunk;
        gcmCtr(g, ctr, chunk, src + done, n);
        memcpy(dst + done, chunk, n);
        ghash(g, y, chunk, n);
        done += n;
    }
    gcmFinish(g, y, nonce, aadLength, length, tag);
    memset(chunk, 0, sizeof chunk);
}

static bool gcmOpen(const Gcm *g, const u8 nonce[12], const u8 *aad, size_t aadLength, u8 *dst, const u8 *ct,
                    size_t length, const u8 tag[16]) {
    u8 want[16];
    gcmTag(g, nonce, aad, aadLength, ct, length, want);
    u32 diff = 0;
    for (int i = 0; i < 16; i++) diff |= (u32)(want[i] ^ tag[i]);
    if (diff != 0) return false;
    if (dst != NULL) {
        u8 ctr[16];
        memcpy(ctr, nonce, 12);
        ctr[12] = 0;
        ctr[13] = 0;
        ctr[14] = 0;
        ctr[15] = 2;
        gcmCtr(g, ctr, dst, ct, length);
    }
    return true;
}

static bool gcmArgs(Value *args, const char *name, Gcm *g, const u8 **nonce, const u8 **aad, size_t *aadLength) {
    const u8 *key;
    if (!argKey(args[0], 0, name, 32, &key)) return false;
    if (!argKey(args[1], 1, name, 12, nonce)) return false;
    if (!argData(args[2], 2, name, aad, aadLength)) return false;
    gcmInit(g, key);
    return true;
}

static bool primGcmSeal(int argc, Value *args, Value *out) {
    (void)argc;
    Gcm g;
    const u8 *nonce, *aad, *pt;
    size_t aadLength, ptLength;
    if (!gcmArgs(args, "bytes_gcm_seal", &g, &nonce, &aad, &aadLength)) return false;
    if (!argData(args[3], 3, "bytes_gcm_seal", &pt, &ptLength)) return false;
    ObjBytes *b;
    if (!newBytes(ptLength + 16, &b)) return false;
    gcmSealFused(&g, nonce, aad, aadLength, b->data, pt, ptLength, b->data + ptLength);
    memset(&g, 0, sizeof g);
    *out = OBJ_VAL(b);
    return true;
}

static bool primGcmOpen(int argc, Value *args, Value *out) {
    (void)argc;
    Gcm g;
    const u8 *nonce, *aad, *ct;
    size_t aadLength, ctLength;
    if (!gcmArgs(args, "bytes_gcm_open", &g, &nonce, &aad, &aadLength)) return false;
    if (!argData(args[3], 3, "bytes_gcm_open", &ct, &ctLength)) return false;
    if (ctLength < 16) {
        *out = NULL_VAL;
        return true;
    }
    ObjBytes *b;
    if (!newBytes(ctLength - 16, &b)) return false;
    bool ok = gcmOpen(&g, nonce, aad, aadLength, b->data, ct, ctLength - 16, ct + ctLength - 16);
    memset(&g, 0, sizeof g);
    *out = ok ? OBJ_VAL(b) : NULL_VAL;
    return true;
}

static bool shmArgs(Value *args, const char *name, u8 **region, int64_t *length, Gcm *g, const u8 **nonce,
                    const u8 **aad, size_t *aadLength) {
    int64_t offset;
    if (!jaiArgInt(args[1], 1, name, &offset)) return false;
    if (!jaiArgInt(args[2], 2, name, length)) return false;
    if (*length < 0) return jaiThrow(vm.cValueError, "%s(): length must be >= 0", name);
    if (!jaiShmRange(args[0], offset, *length + 16, name, region)) return false;
    return gcmArgs(args + 3, name, g, nonce, aad, aadLength);
}

static bool primGcmSealShm(int argc, Value *args, Value *out) {
    (void)argc;
    u8 *region;
    int64_t length;
    Gcm g;
    const u8 *nonce, *aad;
    size_t aadLength;
    if (!shmArgs(args, "bytes_gcm_seal_shm", &region, &length, &g, &nonce, &aad, &aadLength)) return false;
    bool encrypt = IS_BOOL(args[6]) && AS_BOOL(args[6]);
    const u8 *src = region;
    if (!IS_NULL(args[7])) {
        size_t dataLength;
        if (!argData(args[7], 7, "bytes_gcm_seal_shm", &src, &dataLength)) return false;
        if (dataLength != (size_t)length) {
            memset(&g, 0, sizeof g);
            return jaiThrow(vm.cValueError, "bytes_gcm_seal_shm(): data is %zu bytes, the region %lld", dataLength,
                            (long long)length);
        }
    }
    if (encrypt) {
        gcmSealFused(&g, nonce, aad, aadLength, region, src, (size_t)length, region + length);
    } else {
        u8 tag[16];
        gcmTag(&g, nonce, aad, aadLength, src, (size_t)length, tag);
        if (src != region) memcpy(region, src, (size_t)length);
        memcpy(region + length, tag, 16);
    }
    memset(&g, 0, sizeof g);
    *out = NULL_VAL;
    return true;
}

static bool primGcmOpenShm(int argc, Value *args, Value *out) {
    (void)argc;
    u8 *region;
    int64_t length;
    Gcm g;
    const u8 *nonce, *aad;
    size_t aadLength;
    if (!shmArgs(args, "bytes_gcm_open_shm", &region, &length, &g, &nonce, &aad, &aadLength)) return false;
    bool decrypt = IS_BOOL(args[6]) && AS_BOOL(args[6]);
    ObjBytes *b = jaiBytesNew(region, (size_t)length);
    if (b == NULL) return false;
    u8 tag[16];
    memcpy(tag, region + length, 16);
    bool ok = gcmOpen(&g, nonce, aad, aadLength, decrypt ? b->data : NULL, b->data, (size_t)length, tag);
    memset(&g, 0, sizeof g);
    *out = ok ? OBJ_VAL(b) : NULL_VAL;
    return true;
}

static bool primAesBlock(int argc, Value *args, Value *out) {
    (void)argc;
    const u8 *key, *block;
    if (!argKey(args[0], 0, "bytes_aes_block", 32, &key)) return false;
    if (!argKey(args[1], 1, "bytes_aes_block", 16, &block)) return false;
    Gcm g;
    sboxInit();
    aesExpand(g.rk, key);
    ObjBytes *b;
    if (!newBytes(16, &b)) return false;
    if (IS_BOOL(args[2]) && AS_BOOL(args[2])) aesBlockSoft(g.rk, block, b->data);
    else gcmEncryptBlock(&g, block, b->data);
    memset(&g, 0, sizeof g);
    *out = OBJ_VAL(b);
    return true;
}

static bool primGcmTag(int argc, Value *args, Value *out) {
    (void)argc;
    Gcm g;
    const u8 *nonce, *aad, *data;
    size_t aadLength, dataLength;
    if (!gcmArgs(args, "bytes_gcm_tag", &g, &nonce, &aad, &aadLength)) return false;
    if (!argData(args[3], 3, "bytes_gcm_tag", &data, &dataLength)) return false;
    ObjBytes *b;
    if (!newBytes(16, &b)) return false;
    gcmTag(&g, nonce, aad, aadLength, data, dataLength, b->data);
    memset(&g, 0, sizeof g);
    *out = OBJ_VAL(b);
    return true;
}

static bool primGcmHardware(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = BOOL_VAL(GCM_HW != 0);
    return true;
}

void jaiCryptoRegisterPrimitives(ObjModule *ns) {
    jaiStrDefinePrim(ns, "bytes_random", primRandom, 1, 1);
    jaiStrDefinePrim(ns, "bytes_sha512", primSha512, 1, 1);
    jaiStrDefinePrim(ns, "bytes_ed25519_public", primEdPublic, 1, 1);
    jaiStrDefinePrim(ns, "bytes_ed25519_sign", primEdSign, 2, 2);
    jaiStrDefinePrim(ns, "bytes_ed25519_verify", primEdVerify, 3, 3);
    jaiStrDefinePrim(ns, "bytes_x25519", primX25519, 2, 2);
    jaiStrDefinePrim(ns, "bytes_x25519_base", primX25519Base, 1, 1);
    jaiStrDefinePrim(ns, "bytes_aead_seal", primSeal, 4, 4);
    jaiStrDefinePrim(ns, "bytes_aead_open", primOpen, 4, 4);
    jaiStrDefinePrim(ns, "bytes_gcm_seal", primGcmSeal, 4, 4);
    jaiStrDefinePrim(ns, "bytes_gcm_open", primGcmOpen, 4, 4);
    jaiStrDefinePrim(ns, "bytes_gcm_seal_shm", primGcmSealShm, 8, 8);
    jaiStrDefinePrim(ns, "bytes_gcm_open_shm", primGcmOpenShm, 7, 7);
    jaiStrDefinePrim(ns, "bytes_gcm_hardware", primGcmHardware, 0, 0);
    jaiStrDefinePrim(ns, "bytes_gcm_tag", primGcmTag, 4, 4);
    jaiStrDefinePrim(ns, "bytes_aes_block", primAesBlock, 3, 3);
}
