// jit_why.c says why a body declined: the named reason, the local whose kind
// would not settle, and the chain of refusals behind the first one.

#include "vm/jit/jit_field_read.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include "vm/jit/jit_internal.h"

const char *jitFnLabel(const ObjFunction *fn) {
    enum { WAYS = 4, WIDTH = 160 };
    static char ring[WAYS][WIDTH];
    static unsigned next;
    char *out = ring[next++ % WAYS];
    const char *base = (fn != NULL && fn->name != NULL) ? fn->name->chars
                                                        : "<anon>";
    if (fn != NULL && fn->module != NULL && fn->module->name != NULL) {
        snprintf(out, WIDTH, "%s.%s", fn->module->name->chars, base);
    } else {
        snprintf(out, WIDTH, "%s", base);
    }
    return out;
}

void jitPerfMapNote(const void *entry, unsigned words, const ObjFunction *fn,
                    long top) {
    static int on = -1;
    static FILE *fp;
    if (on < 0) {
        const char *v = getenv("JAI_JIT_PERFMAP");
        on = (v != NULL && v[0] != '\0' && v[0] != '0') ? 1 : 0;
        if (on) {
            char path[64];
            snprintf(path, sizeof path, "/tmp/jaithon-perf-%d.map",
                     (int)getpid());
            fp = fopen(path, "w");
            if (fp == NULL) on = 0;
        }
    }
    if (!on || entry == NULL) return;
    if (top >= 0) {
        fprintf(fp, "%lx %x %s@osr%ld\n", (unsigned long)(uintptr_t)entry,
                words * 4u, jitFnLabel(fn), top);
    } else {
        fprintf(fp, "%lx %x %s\n", (unsigned long)(uintptr_t)entry,
                words * 4u, jitFnLabel(fn));
    }
    fflush(fp);
}

#if (defined(__aarch64__) || defined(__arm64__))

bool jitChainOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAI_JIT_CHAIN");
        cached = (v != NULL && v[0] != '\0' && v[0] != '0') ? 1 : 0;
    }
    return cached != 0;
}

void reportChain(const Emit *proto, Emit *first, ObjClosure *closure,
                        ObjFunction *fn) {
    static Emit probe;
    uint32_t skips[JIT_MAX_CHAIN];
    unsigned n = 0;
    const char *name = jitFnLabel(fn);

    fprintf(stderr, "[jit] chain %s:\n", name);
    fprintf(stderr, "[jit]   (link 1 is measured; the links below are probed "
                    "by forcing it unarmed,\n[jit]    which skips the rest of "
                    "its block -- treat them as hints, not facts)\n");
    fprintf(stderr, "[jit]   1. %s  (at %u)\n", declineReason(first),
            first->curOffset);
    skips[n++] = first->curOffset;

    for (unsigned link = 2; link <= JIT_MAX_CHAIN; link++) {
        memcpy(&probe, proto, sizeof probe);
        memcpy(probe.chainSkip, skips, n * sizeof skips[0]);
        probe.chainSkipCount = n;
        if (compileBody(&probe, closure)) {
            fprintf(stderr, "[jit]   %u. compiles, once the %u above %s "
                            "cleared\n", link, n, n == 1 ? "is" : "are");
            return;
        }
        if (probe.curOffset == skips[n - 1]) {
            fprintf(stderr,
                    "[jit]   ... cannot look past link %u: stepping over it "
                    "gives \"%s\"\n", n, declineReason(&probe));
            return;
        }
        fprintf(stderr, "[jit]   %u. %s  (at %u)\n", link,
                declineReason(&probe), probe.curOffset);
        if (n >= JIT_MAX_CHAIN) {
            fprintf(stderr, "[jit]   ... and the chain runs longer than %u\n",
                    JIT_MAX_CHAIN);
            return;
        }
        skips[n++] = probe.curOffset;
    }
}

bool subWhy(Emit *e, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->whySub, sizeof e->whySub, fmt, ap);
    va_end(ap);
    return false;
}

const char *declineReason(Emit *e) {
    if (e->whyNot != NULL) return e->whyNot;
    const char *name = jaiOpName((OpCode)e->lastOp);
    if (e->whySub[0] == '\0') return name;
    snprintf(e->whyBuf, sizeof e->whyBuf, "%s: %s", name, e->whySub);
    return e->whyBuf;
}

bool jitCollectClashes(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_COLLECT_CLASHES");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

const char *kindClash(Emit *e, unsigned slot) {
    snprintf(e->whyBuf, sizeof e->whyBuf,
             "local %u was given two kinds, %s and %s", slot,
             slotKindName(e->localKind[slot]), slotKindName(e->clashKind));
    return e->whyBuf;
}

const char *unarmedDetail(const ObjFunction *fn, uint8_t op,
                                 uint32_t at) {
    if (op != OP_GET_GLOBAL) return "";
    if ((size_t)at + 4 > (size_t)fn->chunk.count) return "";
    uint32_t idx = jaiReadU24(fn->chunk.code + at + 1);
    if (idx >= (uint32_t)fn->chunk.constants.count) return "";
    Value name = fn->chunk.constants.data[idx];
    if (!IS_STRING(name)) return "";
    static char buf[96];
    snprintf(buf, sizeof buf, " (`%s`)", AS_STRING(name)->chars);
    return buf;
}

#endif
