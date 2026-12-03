#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RECORDS 100000L

enum { K_NULL, K_BOOL, K_INT, K_STR, K_ARR, K_OBJ };

typedef struct Value {
    int kind;
    long num;
    const char *s;
    long slen;
    long n;
    struct Value *kids;
    struct Value *keys;
} Value;

typedef struct { const char *p; } Parser;

static void skip(Parser *ps) {
    while (*ps->p == ' ' || *ps->p == '\n') ps->p++;
}

static Value parse_value(Parser *ps);

static Value parse_string(Parser *ps) {
    Value v = {K_STR, 0, 0, 0, 0, 0, 0};
    ps->p++;
    v.s = ps->p;
    while (*ps->p != '"') ps->p++;
    v.slen = ps->p - v.s;
    ps->p++;
    return v;
}

static Value parse_value(Parser *ps) {
    skip(ps);
    char c = *ps->p;
    Value v = {K_NULL, 0, 0, 0, 0, 0, 0};
    if (c == '{') {
        v.kind = K_OBJ;
        ps->p++;
        long cap = 8;
        v.kids = malloc(cap * sizeof(Value));
        v.keys = malloc(cap * sizeof(Value));
        skip(ps);
        if (*ps->p == '}') { ps->p++; return v; }
        for (;;) {
            skip(ps);
            Value k = parse_string(ps);
            skip(ps);
            ps->p++;
            Value val = parse_value(ps);
            if (v.n == cap) {
                cap *= 2;
                v.kids = realloc(v.kids, cap * sizeof(Value));
                v.keys = realloc(v.keys, cap * sizeof(Value));
            }
            v.keys[v.n] = k;
            v.kids[v.n++] = val;
            skip(ps);
            if (*ps->p == ',') { ps->p++; continue; }
            ps->p++;
            break;
        }
    } else if (c == '[') {
        v.kind = K_ARR;
        ps->p++;
        long cap = 8;
        v.kids = malloc(cap * sizeof(Value));
        skip(ps);
        if (*ps->p == ']') { ps->p++; return v; }
        for (;;) {
            Value val = parse_value(ps);
            if (v.n == cap) {
                cap *= 2;
                v.kids = realloc(v.kids, cap * sizeof(Value));
            }
            v.kids[v.n++] = val;
            skip(ps);
            if (*ps->p == ',') { ps->p++; continue; }
            ps->p++;
            break;
        }
    } else if (c == '"') {
        v = parse_string(ps);
    } else if (c == 't') {
        v.kind = K_BOOL; v.num = 1; ps->p += 4;
    } else if (c == 'f') {
        v.kind = K_BOOL; v.num = 0; ps->p += 5;
    } else if (c == 'n') {
        ps->p += 4;
    } else {
        v.kind = K_INT;
        long neg = 0;
        if (*ps->p == '-') { neg = 1; ps->p++; }
        while (*ps->p >= '0' && *ps->p <= '9') v.num = v.num * 10 + (*ps->p++ - '0');
        if (neg) v.num = -v.num;
    }
    return v;
}

static const Value *field(const Value *obj, const char *name) {
    long len = (long)strlen(name);
    for (long i = 0; i < obj->n; i++)
        if (obj->keys[i].slen == len && memcmp(obj->keys[i].s, name, len) == 0) return &obj->kids[i];
    return NULL;
}

int main(void) {
    char *doc = malloc(RECORDS * 400 + 16);
    long len = 0;
    doc[len++] = '[';
    for (long i = 0; i < RECORDS; i++) {
        if (i) doc[len++] = ',';
        len += sprintf(doc + len, "{\"id\":%ld,\"name\":\"user_%ld\",\"score\":%ld,\"ok\":%s,\"tags\":[", i, i, (i * 37) % 1000, i % 3 == 0 ? "true" : "false");
        long nt = 2 + i % 3;
        for (long t = 0; t < nt; t++) len += sprintf(doc + len, "%s\"t%ld\"", t ? "," : "", (i + t * 7) % 50);
        len += sprintf(doc + len, "],\"pos\":{\"x\":%ld,\"y\":%ld},\"note\":\"lorem ipsum dolor sit amet lorem ipsum dolor sit amet lorem ipsum dolor sit amet \"}", i % 1000, (i * 7) % 1000);
    }
    doc[len++] = ']';
    doc[len] = 0;

    Parser ps = {doc};
    Value root = parse_value(&ps);
    long score = 0, pos = 0, oks = 0, tags = 0;
    for (long i = 0; i < root.n; i++) {
        const Value *r = &root.kids[i];
        score += field(r, "score")->num;
        const Value *p = field(r, "pos");
        pos += field(p, "x")->num + field(p, "y")->num;
        if (field(r, "ok")->num) oks++;
        tags += field(r, "tags")->n;
    }
    printf("%ld\n%ld\n%ld\n%ld\n%ld\n%ld\n", len, root.n, score, pos, oks, tags);
    return 0;
}
