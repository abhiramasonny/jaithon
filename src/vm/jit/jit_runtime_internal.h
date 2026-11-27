/* jit_runtime_internal.h -- the C helpers compiled code calls back into, and the root and
 * deopt state they share with it. */
#ifndef JAI_VM_JIT_RUNTIME_INTERNAL_H
#define JAI_VM_JIT_RUNTIME_INTERNAL_H

#include "vm/jit/jit_emit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Defined in jit_runtime.c. */
extern JitCallDesc *gJitFrames;
extern JitDeoptRecord gDeopt;
extern int64_t gJitThrowIp;
/* JAITHON_JIT_RAW_ROOTS (default on), read once at process start. On, a
 * descriptor's roots are RAW object pointers -- `nroots` of them, packed two
 * to a Value of the `roots` array, a zero payload being a null root -- and a C
 * helper roots them by linking the descriptor onto gJitFrames for the length
 * of the call, the same chain a direct call already links onto. The root fill
 * is then one `stp` per two live objects with no tag to build, and the helper
 * pays two stores where jaiGCPushRootRange paid a bounds-checked append to a
 * growable array. Off, the roots are tagged Values pushed as a range, as
 * before. Emitter, marker and helpers all read this one flag, so a process
 * never mixes the layouts. */
extern bool gJitRawRoots;
/* The pointer roots of one descriptor in the raw layout. */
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
/* The string-keyed dict leaves and the arm that calls them; see jitDictGetStr. */
#define JIT_DICT_ABSENT_SLOW 0xFFFFu
bool jitDictLeaf(void);
bool jitDictProbeOn(void);
ObjDict *jitDictProbe(void);
/* A dict the model has a sample of, or knows by its predicted type alone. */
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
ObjDict *jitDictExemplar(void);
bool jitFieldDict(void);
bool jitIterSoft(void);
bool jitIterEmptySkip(void);
bool jitPairInstance(void);
bool jitOsrSelfGlobal(void);
bool jitIterRecycle(void);
extern ObjIter *gJitIterSpare;

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_RUNTIME_INTERNAL_H */
