// Arms that build objects: the list, dict, set and tuple literals,
// the f-string, and the element stamp that follows a literal.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool emitBuildList(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned n = jaiReadU16(code + off + 1);
        if (n > JIT_MAX_ARGS_OUT) return false;
        if (!e->callsOut) return false;
        if (e->depth < n) return false;
        Value elemSeen = NULL_VAL;
        if (!buildListExemplar(e, e->depth - n, n, &elemSeen)) {
            elemSeen = NULL_VAL;
        }
        if (!emitDescriptor(e, NULL_VAL, e->depth - n, n,
                            (void *)&jitBuildList)) {
            return false;
        }
        for (unsigned i = 0; i < n; i++) {
            unsigned r;
            if (!popValue(e, &r, NULL)) return false;
        }
        if (!pushValue(e, SLOT_LIST, 0, NULL)) return false;
        e->stackElem[e->depth - 1] = elemSeen;
        e->stackElemDecl[e->depth - 1] =
            IS_INT(elemSeen)   ? (uint8_t)(FIELD_KIND_INT   + 1)
          : IS_FLOAT(elemSeen) ? (uint8_t)(FIELD_KIND_FLOAT + 1)
          : IS_BOOL(elemSeen)  ? (uint8_t)(FIELD_KIND_BOOL  + 1)
                               : (uint8_t)0;
        emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result) + 8));
        e->wroteHeap = true;
        off += 3;
        break;
    } while (0);
    *offp = off;
    return true;
}

JitArmResult emitBuildDictSet(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        bool isDict = code[off] == OP_BUILD_DICT;
        unsigned n = jaiReadU16(code + off + 1);
        unsigned operands = isDict ? n * 2u : n;
        if (!jitTuple() || operands > JIT_MAX_ARGS_OUT || !e->callsOut ||
            e->depth < operands) {
            goto unarmedOpcode;
        }
        if (!emitDescriptor(e, NULL_VAL, e->depth - operands, operands,
                            isDict ? (void *)&jitBuildDict
                                   : (void *)&jitBuildSet)) {
            return false;
        }
        for (unsigned i = 0; i < operands; i++) {
            unsigned r;
            if (!popValue(e, &r, NULL)) return false;
        }
        if (!pushValue(e, SLOT_OBJ, 0, NULL)) return false;
        e->stackObjType[e->depth - 1] =
            (uint8_t)((isDict ? OBJ_DICT : OBJ_SET) + 1);
        emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result) + 8));
        e->wroteHeap = true;
        off += 3;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

JitArmResult emitBuildTuple(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned n = jaiReadU16(code + off + 1);
        if (!jitTuple() || n > JIT_MAX_ARGS_OUT || !e->callsOut ||
            e->depth < n) {
            goto unarmedOpcode;
        }
        if (!emitDescriptor(e, NULL_VAL, e->depth - n, n,
                            (void *)&jitBuildTuple)) {
            return false;
        }
        for (unsigned i = 0; i < n; i++) {
            unsigned r;
            if (!popValue(e, &r, NULL)) return false;
        }
        if (!pushValue(e, SLOT_OBJ, 0, NULL)) return false;
        e->stackObjType[e->depth - 1] = (uint8_t)(OBJ_TUPLE + 1);
        emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result) + 8));
        e->wroteHeap = true;
        off += 3;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

JitArmResult emitElemKind(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        uint8_t packed = code[off + 1];
        if (e->depth == 0) return false;
        if (e->stack[e->depth - 1] != SLOT_LIST) {
            uint8_t built = e->stackObjType[e->depth - 1];
            if (built == (uint8_t)(OBJ_SET + 1) ||
                built == (uint8_t)(OBJ_TUPLE + 1)) {
                off += 2;
                break;
            }
            if (built != (uint8_t)(OBJ_DICT + 1)) {
                goto unarmedOpcode;
            }
            unsigned dr = valueXReg(e, e->valueDepth - 1);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, dr,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_DICT));
            branchOnDeoptInstStart(e, JAI_A64_NE);
            emitConst64(e, JIT_SCRATCH_A, (int64_t)((packed >> 4) & 0xFu));
            emit(e, jaiA64StrByte(JIT_SCRATCH_A, dr,
                                  (unsigned)offsetof(ObjDict, keyKind)));
            emitConst64(e, JIT_SCRATCH_A, (int64_t)(packed & 0xFu));
            emit(e, jaiA64StrByte(JIT_SCRATCH_A, dr,
                                  (unsigned)offsetof(ObjDict, valKind)));
            e->wroteHeap = true;
            off += 2;
            break;
        }
        unsigned r = valueXReg(e, e->valueDepth - 1);
        e->stackElemDecl[e->depth - 1] = (uint8_t)((packed & 0xFu) + 1u);
        emitConst64(e, JIT_SCRATCH_A, (int64_t)(packed & 0xFu));
        emit(e, jaiA64StrByte(JIT_SCRATCH_A, r,
                              (unsigned)offsetof(ObjList, elemKind)));
        uint8_t kStg = listAltFor(
            (packed & 0xFu) == FIELD_KIND_INT   ? SLOT_INT
          : (packed & 0xFu) == FIELD_KIND_FLOAT ? SLOT_FLOAT
          : (packed & 0xFu) == FIELD_KIND_BOOL  ? SLOT_BOOL
                                                : SLOT_OPAQUE);
        if (kStg != LIST_STORE_BOXED && jaiListUnboxOn()) {
            noteStorageStamp(e);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, r,
                               (unsigned)offsetof(ObjList, count)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
            int kA = (int)e->count;
            emit(e, jaiA64BCond(JAI_A64_NE, 0));
            emit(e, jaiA64LdrX(JIT_SCRATCH_A, r,
                               (unsigned)offsetof(ObjList, items)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
            int kB = (int)e->count;
            emit(e, jaiA64BCond(JAI_A64_NE, 0));
            emitConst64(e, JIT_SCRATCH_A, (int64_t)kStg);
            emit(e, jaiA64StrByte(JIT_SCRATCH_A, r,
                                  (unsigned)offsetof(ObjList, stg)));
            e->code[kA] = jaiA64BCond(JAI_A64_NE,
                                      (int32_t)((int)e->count - kA));
            e->code[kB] = jaiA64BCond(JAI_A64_NE,
                                      (int32_t)((int)e->count - kB));
        }
        e->wroteHeap = true;
        off += 2;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

static bool jitFmtLeafOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FMT_LEAF");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool jitFormatIntLeaf(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FMT_INT_LEAF");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool jitFmtMemoOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FMT_MEMO");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

void emitFmtMemoProbe(Emit *e, unsigned rPre, unsigned rN, unsigned rPost,
                      FmtMemoFix *fix) {
    fix->hit = -1;
    fix->site = NULL;
    if (!jitFmtMemoOn()) return;
    JaiFmtSite *site = jaiFmtSiteNew();
    if (site == NULL) return;
    noteScratchClobber(e);
    emitConst64(e, 16, (int64_t)(uintptr_t)site);
    emit(e, jaiA64LdpOff(10, 17, 16, JAI_FMT_SITE_ENTRIES));
    int off = (int)e->count;
    emit(e, jaiA64CbzX(10, 0));
    unsigned rIdx = rN;
    if (rPre != 31u || rPost != 31u) {
        unsigned acc = 31u;
        if (rPre != 31u) {
            emit(e, jaiA64Crc32cX(9, acc, rPre));
            acc = 9;
        }
        if (rPost != 31u) {
            emit(e, jaiA64Crc32cX(9, acc, rPost));
        }
        emit(e, jaiA64AddXUxtw(9, rN, 9));
        rIdx = 9;
    }
    emit(e, jaiA64AndX(9, rIdx, 17));
    emit(e, jaiA64AddXLsl(9, 10, 9, 5));
    emit(e, jaiA64LdpOff(10, 11, 9, 0));
    emit(e, jaiA64LdpOff(12, 0, 9, 16));
    emit(e, jaiA64SubsXReg(31, 10, rPre));
    if (rPost != 31u) emit(e, jaiA64CcmpX(11, rPost, 0, JAI_A64_EQ));
    emit(e, jaiA64CcmpX(12, rN, 0, JAI_A64_EQ));
    int at = (int)e->count;
    emit(e, jaiA64BCond(JAI_A64_EQ, 0));
    emit(e, jaiA64LdrX(10, 16, JAI_FMT_SITE_BUDGET));
    emit(e, jaiA64SubsXImm(10, 10, 1));
    emit(e, jaiA64StrX(10, 16, JAI_FMT_SITE_BUDGET));
    emit(e, jaiA64BCond(JAI_A64_GE, 2));
    emit(e, jaiA64StrX(31, 16, JAI_FMT_SITE_ENTRIES));
    if (e->count > JIT_MAX_INSTS) return;
    e->code[off] = jaiA64CbzX(10, (int32_t)((int)e->count - off));
    fix->hit = at;
    fix->site = site;
}

void emitFmtMemoCall(Emit *e, const FmtMemoFix *fix) {
    if (fix->hit >= 0) {
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, 16, JAI_FMT_SITE_LEAF));
    } else {
        emitConst64(e, JIT_SCRATCH_A,
                    (int64_t)(uintptr_t)&jaiValueFormatIntLeaf);
    }
}

int emitFmtMemoFillTest(Emit *e, const FmtMemoFix *fix) {
    if (fix->hit < 0) return -1;
    int at = (int)e->count;
    emit(e, jaiA64Tbnz(0, 0, 0));
    return at;
}

void emitFmtMemoFillStub(Emit *e, int test, int answered,
                         const FmtMemoFix *fix, unsigned rPre, unsigned rN,
                         unsigned rPost) {
    if (test < 0 || e->count > JIT_MAX_INSTS) return;
    e->code[test] = jaiA64Tbnz(0, 0, (int32_t)((int)e->count - test));
    emit(e, jaiA64SubXImm(4, 0, 1));
    emitConst64(e, 0, (int64_t)(uintptr_t)fix->site);
    emit(e, jaiA64MovX(1, rPre));
    emit(e, jaiA64MovX(2, rN));
    emit(e, jaiA64MovX(3, rPost));
    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&jaiFmtMemoFill);
    emit(e, jaiA64Blr(JIT_SCRATCH_A));
    emit(e, jaiA64B((int32_t)(answered - (int)e->count)));
}

void fmtMemoHitHere(Emit *e, int at) {
    if (at < 0 || at >= (int)e->count || e->count > JIT_MAX_INSTS) return;
    e->code[at] = jaiA64BCond(JAI_A64_EQ, (int32_t)((int)e->count - at));
}

static void emitFormatLeaf(Emit *e, unsigned parts, LeafFix *fx) {
    fx->on = false;
    fx->slow[0] = fx->slow[1] = fx->done = -1;
    if (!jitFmtLeafOn() || !jaiValueFormatShortOn() || e->inlining) return;
    if (parts > JIT_MAX_ARGS_OUT || e->valueDepth < parts) return;
    unsigned first = e->depth - parts;
    size_t seen = 0;
    for (unsigned i = 0; i < parts; i++) {
        SlotKind k = e->stack[first + i];
        if (k != SLOT_INT && k != SLOT_BOOL && k != SLOT_OBJ &&
            k != SLOT_MAYBE_OBJ) {
            return;
        }
        Value v = e->stackSeen[first + i];
        if (IS_STRING(v)) {
            seen += AS_STRING(v)->length;
        } else if (k == SLOT_INT) {
            seen += 1;
        }
    }
    if (seen > JAI_INTERN_MAX) return;
    unsigned vfirst = e->valueDepth - parts;
    for (unsigned i = 0; i < parts; i++) {
        if (!leafRegOk(valueXReg(e, vfirst + i))) return;
    }
    unsigned argsAt = e->descOffset + (unsigned)offsetof(JitCallDesc, args);
    unsigned rat = e->descOffset + (unsigned)offsetof(JitCallDesc, result);
    if (argsAt > 4095u) return;
    fpSyncAll(e);
    settleAll(e);

    int hole = -1;
    FmtMemoFix memo = {-1, NULL};
    unsigned fmtPre = 31u, fmtN = 31u, fmtPost = 31u;
    bool oneIntHole = parts <= 3 && jitFormatIntLeaf();
    for (unsigned i = 0; i < parts && oneIntHole; i++) {
        SlotKind k = e->stack[first + i];
        if (k == SLOT_INT) {
            if (hole >= 0) oneIntHole = false;
            hole = (int)i;
        } else if (k != SLOT_OBJ) {
            oneIntHole = false;
        }
    }
    if (oneIntHole && hole >= 0 && (parts - (unsigned)hole) <= 2u &&
        hole <= 1) {
        unsigned rPre = hole == 1 ? valueXReg(e, vfirst) : 31u;
        unsigned rN = valueXReg(e, vfirst + (unsigned)hole);
        unsigned rPost = (unsigned)hole + 1 < parts
                             ? valueXReg(e, vfirst + (unsigned)hole + 1)
                             : 31u;
        emitFmtMemoProbe(e, rPre, rN, rPost, &memo);
        fmtPre = rPre;
        fmtN = rN;
        fmtPost = rPost;
        emit(e, jaiA64MovX(0, rPre));
        emit(e, jaiA64MovX(1, rN));
        emit(e, jaiA64MovX(2, rPost));
        emitFmtMemoCall(e, &memo);
    } else {
        for (unsigned i = 0; i < parts; i++) {
            unsigned reg = valueXReg(e, vfirst + i);
            unsigned at = argsAt + i * (unsigned)sizeof(Value);
            emitTagFor(e, e->stack[first + i], reg, JIT_SCRATCH_B,
                       JIT_SCRATCH_A);
            emit(e, jaiA64StrW(JIT_SCRATCH_B, 31, at));
            emit(e, jaiA64StrX(reg, 31, at + 8));
        }
        emit(e, jaiA64AddXImm(0, 31, argsAt));
        emit(e, jaiA64MovzX(1, parts, 0));
        emitConst64(e, JIT_SCRATCH_A,
                    (int64_t)(uintptr_t)&jaiValueFormatLeaf);
    }
    noteScratchClobber(e);
    emit(e, jaiA64Blr(JIT_SCRATCH_A));
    emit(e, jaiA64SubsXImm(31, 0, 0));
    fx->slow[0] = (int)e->count;
    fx->cond[0] = JAI_A64_EQ;
    emit(e, jaiA64BCond(JAI_A64_EQ, 0));
    int fillTest = emitFmtMemoFillTest(e, &memo);
    int answered = (int)e->count;
    fmtMemoHitHere(e, memo.hit);
    if (jitLeafInReg()) {
        emit(e, jaiA64MovX(valueXReg(e, vfirst), 0));
    } else {
        emit(e, jaiA64MovzX(JIT_SCRATCH_A, VAL_OBJ, 0));
        emit(e, jaiA64StrW(JIT_SCRATCH_A, 31, rat));
        emit(e, jaiA64StrX(0, 31, rat + 8));
    }
    fx->done = (int)e->count;
    emit(e, jaiA64B(0));
    emitFmtMemoFillStub(e, fillTest, answered, &memo, fmtPre, fmtN, fmtPost);
    fx->on = true;
}

bool emitFormat(Emit *e, ObjClosure *closure, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned parts = code[off + 1];
        if (parts == 0 || parts > JIT_MAX_ARGS_OUT) {
            e->whyNot = "an f-string with more parts than the descriptor holds";
            return false;
        }
        if (e->depth < parts) return false;
        {
            ObjModule *fmod = closure->fn->module;
            Value bound;
            ObjString *sname = jaiStringIntern("str", 3);
            if (fmod == NULL || sname == NULL ||
                jaiTableGetInterned(&fmod->globals, sname, &bound)) {
                e->whyNot = "the module binds its own str";
                return false;
            }
        }
        LeafFix ffx;
        emitFormatLeaf(e, parts, &ffx);
        leafSlowHere(e, &ffx);
        if (!emitDescriptor(e, NULL_VAL, e->depth - parts, parts,
                            (void *)&jitFormat)) {
            return false;
        }
        if (!jitLeafInReg()) leafDoneHere(e, &ffx);
        for (unsigned i = 0; i < parts; i++) {
            unsigned drop;
            if (!popValue(e, &drop, NULL)) return false;
        }
        if (!pushValue(e, SLOT_OBJ, 0, NULL)) return false;
        e->stackObjType[e->depth - 1] = (uint8_t)(OBJ_STRING + 1);
        emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result) + 8));
        if (jitLeafInReg()) leafDoneHere(e, &ffx);
        e->wroteHeap = true;
        off += 10;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
