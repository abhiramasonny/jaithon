// C helpers that JIT-compiled arm64 code calls back into, and the root and deopt state they share.
#ifndef JAI_VM_JIT_RUNTIME_INTERNAL_H
#define JAI_VM_JIT_RUNTIME_INTERNAL_H

#include "vm/jit/jit_emit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

extern JitCallDesc *gJitFrames;
extern JitDeoptRecord gDeopt;
extern int64_t gJitThrowIp;
extern bool gJitRawRoots;
JAI_INLINE Obj **jitRawRootArray(JitCallDesc *d) {
    return (Obj **)(void *)d->roots;
}
JAI_INLINE void jitRootsIn(JitCallDesc *d) {
    if (JAI_LIKELY(gJitRawRoots)) {
        d->link = gJitFrames;
        gJitFrames = d;
    } else {
        jaiGCPushRootRange(d->roots, (int)d->nroots);
    }
}
JAI_INLINE void jitRootsOut(JitCallDesc *d) {
    if (JAI_LIKELY(gJitRawRoots)) {
        gJitFrames = d->link;
    } else {
        jaiGCPopRootRange();
    }
}
void jitThrowOverflow(int64_t which);
int jitInvokeMethod(JitCallDesc *d);
int jitInvokeByName(JitCallDesc *d);
int jitInvokeByNameLearn(JitCallDesc *d);
int jitInvokeNative(JitCallDesc *d);
int jitBuildList(JitCallDesc *d);
int jitContains(JitCallDesc *d);
int jitNotContains(JitCallDesc *d);
int jitBuildDict(JitCallDesc *d);
int jitBuildSet(JitCallDesc *d);
int jitBuildTuple(JitCallDesc *d);
int jitValuesEqual(JitCallDesc *d);
int jitCompareOrder(JitCallDesc *d);
bool jitObjEquality(void);
int jitStringConcat(JitCallDesc *d);
int jitMakeRangeIter(JitCallDesc *d);
int jitMakeIter(JitCallDesc *d);
int jitMakeItemsIter(JitCallDesc *d);
int jitMakeEnumIter(JitCallDesc *d);
int jitFormat(JitCallDesc *d);
int jitListGrow(ObjList *list, uint64_t tag, int64_t payload,
                int64_t mayShape);
bool jitListShapeable(Value v);
ObjInstance *jitInstanceAlloc(ObjClass *cls);
ObjIter *jitIterAlloc(Obj *source);
bool jitIterAllocOn(void);
ObjInstance *jitInstanceAllocBare(ObjClass *cls);
int jitNewInstance(JitCallDesc *d);
int jitGetSlice(JitCallDesc *d);
int jitGetIndexDict(JitCallDesc *d);
int jitMakeDictKeysIter(JitCallDesc *d);
int jitSetIndexDict(JitCallDesc *d);
#define JIT_DICT_ABSENT_SLOW 0xFFFFu
bool jitDictLeaf(void);
bool jitDictProbeOn(void);
ObjDict *jitDictProbe(void);
#define JIT_SEEN_OR_PREDICTED_DICT(e, idx) \
    (IS_DICT((e)->stackSeen[idx]) ||       \
     (jitDictProbeOn() &&                  \
      (e)->stackObjType[idx] == (uint8_t)(OBJ_DICT + 1)))
int64_t jitDictGetStr(ObjDict *d, ObjString *key, Value *result,
                      uint64_t defTag, int64_t defPayload);
int64_t jitDictSetStr(ObjDict *d, ObjString *key, uint64_t tag,
                      int64_t payload);
int64_t jitDictHasStr(Obj *container, Obj *needle, Value *result,
                      int64_t negate);
int64_t jitDictAddStr(Obj *dictObj, Obj *keyObj, int64_t defPayload,
                      int64_t addend, int64_t absentSlow);
int64_t jitDictGetInt(ObjDict *d, int64_t key, Value *result, uint64_t defTag,
                      int64_t defPayload);
int64_t jitDictSetInt(ObjDict *d, int64_t key, uint64_t tag, int64_t payload);
int64_t jitDictHasInt(Obj *container, int64_t key, Value *result,
                      int64_t negate);
int64_t jitDictAddInt(Obj *dictObj, int64_t key, int64_t defPayload,
                      int64_t addend, int64_t absentSlow);
int jitCallOut(JitCallDesc *d);
int jitDynBinary(JitCallDesc *d);
int jitDynGetField(JitCallDesc *d);
int jitDynSetField(JitCallDesc *d);
int jitDynInvoke(JitCallDesc *d);
ObjDict *jitDictExemplar(void);
bool jitFieldDict(void);
bool jitIterSoft(void);
bool jitIterEmptySkip(void);
bool jitPairInstance(void);
bool jitOsrSelfGlobal(void);
bool jitIterRecycle(void);
extern ObjIter *gJitIterSpare;

#endif

#endif
