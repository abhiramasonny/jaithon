// Inlines a callee's straight-line body at the call site, for global functions and one-expression methods.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool gInlineFailed;

static bool jitInlineMethodsOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_INLINE_METHODS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool jitInlineConstructOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_INLINE_CONSTRUCT");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool inlinableBody(ObjClosure *callee, unsigned argc,
                          unsigned *maxSlotOut, bool *readsUpvalueOut,
                          bool *constructsOut) {
    ObjFunction *cfn = callee->fn;
    const Chunk *c = &cfn->chunk;
    if (cfn->arity != argc || cfn->defaultCount != 0) return false;
    if (cfn->flags & (FN_VARIADIC | FN_KWREST | FN_INIT)) return false;
    if (c->count <= 0 || c->count > 128) return false;

    unsigned maxSlot = argc;
    bool sawReturn = false;
    bool readsUpvalue = false;
    ObjClass *ctor = NULL;
    bool constructs = false;
    unsigned natives = 0;
    for (int off = 0; off < c->count;) {
        uint8_t op = c->code[off];
        int len = instructionLength(c, off);
        if (len <= 0) return false;
        unsigned slot = 0, slot2 = 0;
        switch (op) {
        case OP_GET_LOCAL:
        case OP_BIND:
            slot = jaiReadU16(c->code + off + 1);
            if (slot > maxSlot) maxSlot = slot;
            break;
        case OP_GET_LOCAL2:
        case OP_ADD_LOCALS:
            slot  = jaiReadU16(c->code + off + 1);
            slot2 = jaiReadU16(c->code + off + 3);
            if (slot > maxSlot) maxSlot = slot;
            if (slot2 > maxSlot) maxSlot = slot2;
            break;
        case OP_GET_FIELD_LOCAL:
            if (!jitInlineMethodsOn()) return false;
            slot = jaiReadU16(c->code + off + 1);
            if (slot > maxSlot) maxSlot = slot;
            break;
        case OP_GET_FIELD:
            if (!jitInlineMethodsOn()) return false;
            break;
        case OP_GET_UPVALUE:
            if ((unsigned)c->code[off + 1] >= (unsigned)cfn->upvalueCount) {
                return false;
            }
            readsUpvalue = true;
            break;
        case OP_GET_GLOBAL: {
            uint32_t nameIdx = jaiReadU24(c->code + off + 1);
            Value nv;
            ObjClass *gc = NULL;
            if (globalNative(callee, nameIdx, &nv) == NULL &&
                (gc = globalClass(callee, nameIdx)) != NULL) {
                if (!jitInlineMethodsOn() || !jitInlineConstructOn()) {
                    return false;
                }
                if (ctor != NULL) return false;
                ctor = gc;
                break;
            }
            if (gc == NULL && globalNative(callee, nameIdx, &nv) == NULL) {
                return false;
            }
            ObjNative *nat = AS_NATIVE(nv);
            const char *nm = nat->name != NULL ? nat->name->chars : "";
            if (strcmp(nm, "float") != 0 && strcmp(nm, "int") != 0) return false;
            natives++;
            break;
        }
        case OP_CALL:
            if (c->code[off + 1] != 1 || ctor != NULL || natives == 0) {
                return false;
            }
            natives--;
            break;
        case OP_TAIL_CALL:
            if (ctor == NULL || constructs) return false;
            if (!jitSimpleInitClass(ctor, c->code[off + 1])) return false;
            if (off + len >= c->count || c->code[off + len] != OP_RETURN ||
                off + len + 1 != c->count) {
                return false;
            }
            constructs = true;
            break;
        case OP_MOD_INT_CONST:
            if (!jitInlineMethodsOn()) return false;
            break;
        case OP_ADD_INT_CONST:
        case OP_SUB_INT_CONST:
        case OP_MUL_INT_CONST:
            if (!jitInlineMethodsOn()) return false;
            slot = jaiReadU16(c->code + off + 1);
            if (slot > maxSlot) maxSlot = slot;
            break;
        case OP_EQ: case OP_NE: case OP_LT: case OP_LE: case OP_GT: case OP_GE:
            if (!jitInlineMethodsOn()) return false;
            break;
        case OP_CONST: case OP_INT: case OP_TRUE: case OP_FALSE:
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV:
        case OP_FLOORDIV: case OP_MOD: case OP_POW: case OP_NEG:
        case OP_BAND: case OP_BOR: case OP_BXOR:
        case OP_SHL: case OP_SHR: case OP_BNOT:
        case OP_TYPE_GUARD:
            break;
        case OP_RETURN:
            if (off + len != c->count) return false;
            sawReturn = true;
            break;
        default:
            return false;
        }
        off += len;
    }
    if (!sawReturn) return false;
    if (maxSlot > JIT_MAX_SLOTS) return false;
    if (ctor != NULL && !constructs) return false;
    *maxSlotOut = maxSlot;
    *readsUpvalueOut = readsUpvalue;
    *constructsOut = constructs;
    return true;
}

static bool inlineCallAt(Emit *e, ObjFunction *caller, ObjClosure *callee,
                         unsigned argc, uint32_t callOff, int calleeReg,
                         bool method);

static bool inlineFieldOf(const Emit *e, int idx, const ObjFunction *cfn,
                          uint32_t nameIdx) {
    if (idx < 0 || (unsigned)idx >= e->depth) return false;
    if (e->stack[idx] == SLOT_VREF) {
        unsigned j = e->stackSunk[idx] - 1u;
        if (j >= e->sinkCount) return false;
        if (nameIdx >= (uint32_t)cfn->chunk.constants.count) return false;
        Value vn = cfn->chunk.constants.data[nameIdx];
        if (!IS_STRING(vn)) return false;
        const FieldInfo *vf = jaiClassFieldInfo(e->sink[j].cls, AS_STRING(vn));
        return vf != NULL && !vf->isStatic && vf->slot < e->sink[j].nfields;
    }
    if (e->stack[idx] != SLOT_INST) return false;
    ObjClass *klass = e->stackClass[idx];
    if (klass == NULL) return false;
    if (nameIdx >= (uint32_t)cfn->chunk.constants.count) return false;
    Value nv = cfn->chunk.constants.data[nameIdx];
    if (!IS_STRING(nv)) return false;
    const FieldInfo *fi = jaiClassFieldInfo(klass, AS_STRING(nv));
    if (fi == NULL || fi->isStatic) return false;
    Value seen = e->stackSeen[idx];
    if (IS_INSTANCE(seen) && AS_INSTANCE(seen)->klass == klass) {
        if (fi->slot >= AS_INSTANCE(seen)->fieldCount) return false;
        Value fv = AS_INSTANCE(seen)->fields[fi->slot];
        return IS_INT(fv) || IS_FLOAT(fv) || IS_BOOL(fv);
    }
    SlotKind dk;
    unsigned dtag;
    return jitDeclaredFieldKindEnabled() &&
           declaredScalarFieldKind(fi->typeId, &dk, &dtag);
}

static bool inlineFieldsReadable(const Emit *e, ObjClosure *callee) {
    const ObjFunction *cfn = callee->fn;
    const Chunk *c = &cfn->chunk;
    int lastSlot = -1;
    for (int off = 0; off < c->count;) {
        uint8_t op = c->code[off];
        int len = instructionLength(c, off);
        if (len <= 0) return false;
        int top = -1;
        switch (op) {
        case OP_GET_LOCAL:
            top = (int)jaiReadU16(c->code + off + 1);
            break;
        case OP_GET_LOCAL2:
            top = (int)jaiReadU16(c->code + off + 3);
            break;
        case OP_GET_FIELD_LOCAL: {
            unsigned slot = jaiReadU16(c->code + off + 1);
            if (slot > JIT_MAX_SLOTS) return false;
            if (!inlineFieldOf(e, e->inlSlot[slot], cfn,
                               jaiReadU24(c->code + off + 3))) {
                return false;
            }
            break;
        }
        case OP_GET_FIELD:
            if (lastSlot < 0 || lastSlot > (int)JIT_MAX_SLOTS) return false;
            if (!inlineFieldOf(e, e->inlSlot[lastSlot], cfn,
                               jaiReadU24(c->code + off + 1))) {
                return false;
            }
            break;
        case OP_ADD_INT_CONST:
        case OP_SUB_INT_CONST:
        case OP_MUL_INT_CONST: {
            unsigned slot = jaiReadU16(c->code + off + 1);
            if (slot > JIT_MAX_SLOTS) return false;
            int idx = e->inlSlot[slot];
            if (idx >= 0 && ((unsigned)idx >= e->depth ||
                             e->stack[idx] != SLOT_INT)) {
                return false;
            }
            break;
        }
        default:
            break;
        }
        lastSlot = top;
        off += len;
    }
    return true;
}

bool inlineGlobalCall(Emit *e, ObjFunction *caller, ObjClosure *callee,
                             unsigned argc, uint32_t callOff, int calleeReg) {
    return inlineCallAt(e, caller, callee, argc, callOff, calleeReg, false);
}

bool inlineMethodCall(Emit *e, ObjFunction *caller, ObjClosure *method,
                      unsigned argc, uint32_t callOff) {
    if (!jitInlineMethodsOn()) return false;
    if (e->depth < argc + 1u) return false;
    unsigned ridx = e->depth - argc - 1u;
    if ((e->stack[ridx] != SLOT_INST && e->stack[ridx] != SLOT_VREF) ||
        e->stackClass[ridx] == NULL) {
        return false;
    }
    if (method->fn->upvalueCount != 0) return false;
    return inlineCallAt(e, caller, method, argc, callOff, -1, true);
}

static bool inlineCallAt(Emit *e, ObjFunction *caller, ObjClosure *callee,
                         unsigned argc, uint32_t callOff, int calleeReg,
                         bool method) {
    if (e->noInline) return false;
    if (e->splitAt != 0) return false;
    ObjFunction *cfn = callee->fn;
    if (cfn->module != caller->module) return false;
    if (e->inlining) return false;
    if (cfn->exceptionCount > 0) return false;
    unsigned cidx = e->depth - argc - 1;
    unsigned maxSlot = 0;
    bool readsUpvalue = false;
    bool constructs = false;
    if (!inlinableBody(callee, argc, &maxSlot, &readsUpvalue, &constructs)) {
        if (calleeReg < 0) {
            return inlineLoopCall(e, caller, callee, argc, callOff, method);
        }
        return false;
    }
    unsigned sinkBind = constructs ? sinkBindAfter(e, caller, callOff) : 0;
    if (sinkBind != 0) constructs = false;
    if (constructs && e->scratchValues) return false;
    if (readsUpvalue && calleeReg < 0) return false;
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] inlining %s\n",
                cfn->name ? cfn->name->chars : "<anon>");
    }

    for (unsigned i = 0; i < argc; i++) {
        if (!holdsRegister(e->stack[cidx + 1u + i]) &&
            e->stack[cidx + 1u + i] != SLOT_VREF) {
            return false;
        }
    }
    if (method && !holdsRegister(e->stack[cidx]) &&
        e->stack[cidx] != SLOT_VREF) {
        return false;
    }

    int savedSlot[JIT_MAX_SLOTS + 1];
    memcpy(savedSlot, e->inlSlot, sizeof savedSlot);
    for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) e->inlSlot[i] = -1;
    for (unsigned i = 0; i < argc; i++) e->inlSlot[1u + i] = (int)(cidx + 1u + i);
    if (method) e->inlSlot[0] = (int)cidx;
    if (!inlineFieldsReadable(e, callee)) {
        memcpy(e->inlSlot, savedSlot, sizeof savedSlot);
        return false;
    }

    e->inlining     = true;
    e->inlShared    = constructs;
    e->inlSinkBind  = sinkBind;
    e->inlDepth     = cidx + 1u + argc;
    e->inlPinned    = 0;
    e->inlValueBase = e->valueDepth;
    e->inlIp        = callOff;
    e->inlClosureReg = calleeReg;

    int cmap[129];
    int64_t cdepths[129];
    for (int i = 0; i <= cfn->chunk.count; i++) { cmap[i] = -1; cdepths[i] = -1; }
    int *savedMap = e->offsetToInst;
    int64_t *savedDepths = e->offsetToDepth;
    unsigned savedCarry = e->fpCarryCount;
    uint32_t savedCurOffset = e->curOffset;
    unsigned savedInstDepth = e->instDepth;
    unsigned savedInstValue = e->instValueDepth;
    e->offsetToInst = cmap;
    e->offsetToDepth = cdepths;

    bool ok = compileBody(e, callee);

    e->offsetToInst = savedMap;
    e->offsetToDepth = savedDepths;
    e->fpCarryCount = savedCarry;
    e->curOffset = savedCurOffset;
    e->instDepth = savedInstDepth;
    e->instValueDepth = savedInstValue;

    if (!ok || e->failed) {
        e->inlining = false;
        e->inlShared = false;
        e->inlSinkBind = 0;
        memcpy(e->inlSlot, savedSlot, sizeof savedSlot);
        gInlineFailed = true;
        e->failed = true;
        return false;
    }

    unsigned rres;
    SlotKind kres;
    uint32_t rshape;
    ObjClass *rcls;
    if (e->depth <= cidx) { e->failed = true; return false; }
    if (e->stack[e->depth - 1] == SLOT_VREF) {
        uint8_t sunk = e->stackSunk[e->depth - 1];
        e->depth--;
        while (e->depth > cidx) {
            if (holdsRegister(e->stack[e->depth - 1])) {
                unsigned r;
                if (!popValueRaw(e, &r, NULL)) { e->failed = true; return false; }
            } else {
                e->depth--;
            }
        }
        e->inlining = false;
        e->inlShared = false;
        e->inlSinkBind = 0;
        memcpy(e->inlSlot, savedSlot, sizeof savedSlot);
        unsigned d = e->depth;
        e->stackShape[d] = 0;
        e->stackClass[d] = e->sink[sunk - 1u].cls;
        e->stackSeen[d] = NULL_VAL;
        e->stackLocal[d] = -1;
        e->stackAscii[d] = false;
        e->stackNullLit[d] = false;
        e->stackUnit[d] = false;
        e->stackPinned[d] = false;
        e->stackObjType[d] = 0;
        e->stackElemDecl[d] = 0;
        e->stackSunk[d] = sunk;
        e->stack[e->depth++] = SLOT_VREF;
        return true;
    }
    rshape = e->stackShape[e->depth - 1];
    rcls   = e->stackClass[e->depth - 1];
    bool rfp = (e->fpLive & (1u << (e->valueDepth - 1))) != 0;
    unsigned rfpReg = rfp ? fpHeldIn(e, e->valueDepth - 1) : 0;
    if (rfp) {
        if (!popValueRaw(e, &rres, &kres)) { e->failed = true; return false; }
    } else if (!popValue(e, &rres, &kres)) { e->failed = true; return false; }
    while (e->depth > cidx) {
        if (holdsRegister(e->stack[e->depth - 1])) {
            unsigned r;
            if (!popValueRaw(e, &r, NULL)) { e->failed = true; return false; }
        } else {
            e->depth--;
        }
    }
    e->inlining = false;
    e->inlShared = false;
    e->inlSinkBind = 0;
    memcpy(e->inlSlot, savedSlot, sizeof savedSlot);

    if (!pushValue(e, kres, rshape, rcls)) { e->failed = true; return false; }
    if (rfp) {
        unsigned dd = fpRegAt(e, e->valueDepth - 1);
        if (dd != rfpReg) emit(e, jaiA64FmovDD(dd, rfpReg));
        fpClaim(e, e->valueDepth - 1);
    } else {
        unsigned dst = pushReg(e) - 1;
        if (dst != rres && e->inlBorrowResult && jitInlineBorrow()) {
            xBorrowLocal(e, e->valueDepth - 1, rres);
        } else if (dst != rres) {
            emit(e, jaiA64MovX(dst, rres));
        }
    }
    e->inlined = true;
    return true;
}

static bool inlineMethodWalk(Emit *e, ObjClosure *closure, uint32_t nameIdx,
                             unsigned argc, int callOff) {
    if (e->noInline) return false;
    if (e->splitAt != 0) return false;
    unsigned ridx = e->depth - argc - 1;
    ObjClass *rcls = e->stackClass[ridx];
    if (rcls == NULL) return false;
    ObjFunction *cfn = closure->fn;
    if (nameIdx >= (uint32_t)cfn->chunk.constants.count) return false;
    Value mname = cfn->chunk.constants.data[nameIdx];
    if (!IS_STRING(mname)) return false;
    Value method;
    if (!jaiClassFindMethod(rcls, AS_STRING(mname), &method)) return false;
    if (!IS_CLOSURE(method)) return false;
    ObjFunction *mfn = AS_CLOSURE(method)->fn;
    if (mfn->exceptionCount > 0) return false;
    if (mfn->arity != argc || mfn->defaultCount != 0) return false;
    if (mfn->flags & (FN_VARIADIC | FN_KWREST | FN_INIT)) return false;
    if (mfn->upvalueCount != 0) return false;
    if (mfn->chunk.count > 96) return false;

    unsigned inReg[JIT_MAX_ARGS_OUT + 1];
    Value    inSeen[JIT_MAX_ARGS_OUT + 1];
    ObjClass *inCls[JIT_MAX_ARGS_OUT + 1];
    for (unsigned i = 0; i <= argc; i++) {
        unsigned idx = ridx + i;
        if (!holdsRegister(e->stack[idx])) return false;
        inReg[i]  = valueBankReg(e, idx - (e->depth - e->valueDepth));
        inSeen[i] = e->stackSeen[idx];
        inCls[i]  = e->stackClass[idx];
    }

    const uint8_t *c = mfn->chunk.code;
    int n = mfn->chunk.count;
    for (int pass = 0; pass < 2; pass++) {
        int depth0 = (int)e->depth;
        for (int o = 0; o < n;) {
            uint8_t op = c[o];
            if (op == OP_GET_FIELD_LOCAL) {
                unsigned slot = jaiReadU16(c + o + 1);
                uint32_t nidx = jaiReadU24(c + o + 3);
                if (slot > argc) return false;
                if (e->stack[ridx + slot] != SLOT_INST) return false;
                if (nidx >= (uint32_t)mfn->chunk.constants.count) return false;
                Value fname = mfn->chunk.constants.data[nidx];
                if (!IS_STRING(fname)) return false;
                const FieldInfo *fi =
                    jaiClassFieldInfo(inCls[slot], AS_STRING(fname));
                if (fi == NULL || fi->isStatic) return false;
                if (!IS_INSTANCE(inSeen[slot])) return false;
                ObjInstance *si = AS_INSTANCE(inSeen[slot]);
                if (fi->slot >= si->fieldCount) return false;
                Value fv = si->fields[fi->slot];
                SlotKind fk; unsigned ftag;
                if (IS_INT(fv))        { fk = SLOT_INT;   ftag = VAL_INT; }
                else if (IS_FLOAT(fv)) { fk = SLOT_FLOAT; ftag = VAL_FLOAT; }
                else return false;
                unsigned fbase = (unsigned)offsetof(ObjInstance, fields) +
                                 (unsigned)fi->slot * (unsigned)sizeof(Value);
                if (pass == 1) {
                    emit(e, jaiA64LdrW(JIT_SCRATCH_A, inReg[slot], fbase));
                    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ftag));
                    branchOnDeoptAt(e, JAI_A64_NE, (uint32_t)callOff, false);
                }
                if (!pushValue(e, fk, 0, NULL)) return false;
                if (pass == 1) {
                    emit(e, jaiA64LdrX(pushReg(e) - 1, inReg[slot], fbase + 8));
                }
                o += 8;
                continue;
            }
            if (op == OP_ADD || op == OP_SUB || op == OP_MUL) {
                unsigned rb, ra; SlotKind kb, ka;
                if (!popValue(e, &rb, &kb)) return false;
                if (!popValue(e, &ra, &ka)) return false;
                if (ka != kb) return false;
                if (ka != SLOT_INT && ka != SLOT_FLOAT) return false;
                if (!pushValue(e, ka, 0, NULL)) return false;
                unsigned rd = pushReg(e) - 1;
                if (pass == 1) {
                    if (ka == SLOT_FLOAT) {
                        emit(e, jaiA64FmovDX(JIT_FSCRATCH_A, ra));
                        emit(e, jaiA64FmovDX(JIT_FSCRATCH_B, rb));
                        emit(e, op == OP_ADD
                                 ? jaiA64FaddD(JIT_FSCRATCH_A, JIT_FSCRATCH_A, JIT_FSCRATCH_B)
                             : op == OP_SUB
                                 ? jaiA64FsubD(JIT_FSCRATCH_A, JIT_FSCRATCH_A, JIT_FSCRATCH_B)
                                 : jaiA64FmulD(JIT_FSCRATCH_A, JIT_FSCRATCH_A, JIT_FSCRATCH_B));
                        emit(e, jaiA64FmovXD(rd, JIT_FSCRATCH_A));
                    } else if (op == OP_MUL) {
                        emit(e, jaiA64SmulhX(JIT_SCRATCH_A, ra, rb));
                        emit(e, jaiA64MulX(rd, ra, rb));
                        emit(e, jaiA64SubsXAsr(31, JIT_SCRATCH_A, rd, 63));
                        branchOnOverflow(e, 2u, JAI_A64_NE);
                    } else {
                        emit(e, op == OP_ADD ? jaiA64AddsX(rd, ra, rb)
                                             : jaiA64SubsXReg(rd, ra, rb));
                        branchOnOverflow(e, op == OP_ADD ? 0u : 1u, JAI_A64_VS);
                    }
                }
                o += 1;
                continue;
            }
            if (op == OP_RETURN) {
                if ((int)e->depth != depth0 + 1) return false;
                o += 1;
                if (o != n) return false;
                break;
            }
            return false;
        }
        if (pass == 0) {
            while ((int)e->depth > depth0) {
                unsigned r; if (!popValue(e, &r, NULL)) return false;
            }
        }
    }

    unsigned rres;
    SlotKind kres;
    if (!popValue(e, &rres, &kres)) return false;
    for (unsigned i = 0; i <= argc; i++) {
        unsigned r; if (!popValue(e, &r, NULL)) return false;
    }
    if (!pushValue(e, kres, 0, NULL)) return false;
    unsigned dst = pushReg(e) - 1;
    if (dst != rres) emit(e, jaiA64MovX(dst, rres));
    e->inlined = true;
    return true;
}

bool inlineMethod(Emit *e, ObjClosure *closure, uint32_t nameIdx,
                         unsigned argc, int callOff) {
    unsigned depth0 = e->depth;
    unsigned count0 = e->count;
    if (inlineMethodWalk(e, closure, nameIdx, argc, callOff)) return true;
    if (e->failed) return false;
    if (e->count != count0) { e->failed = true; return false; }
    while (e->depth > depth0) {
        unsigned r;
        if (!popValue(e, &r, NULL)) { e->failed = true; return false; }
    }
    if (e->depth != depth0) { e->failed = true; return false; }
    return false;
}



#endif /* __aarch64__ || __arm64__ */
