// The bytecode VM: its state, call frames and the API native code uses to call back into it.
#ifndef JAI_VM_H
#define JAI_VM_H

#include "common/diag.h"
#include "vm/object/object.h"
#include "vm/bytecode/chunk.h"
#include "vm/table.h"


typedef struct {
    ObjClosure *closure;
    uint8_t    *ip;
    Value      *slots;
    Value      *base;
    int         handlerBase;
    int         deferBase;
    ObjModule  *module;
} CallFrame;

typedef struct {
    uint32_t handlerOffset;
    uint32_t start;
    uint32_t typeConst;
    int      frameIndex;
    Value   *stackTop;
} ExcHandler;

typedef struct {
    Value    exception;
    uint32_t handlerOffset;
    int      frameIndex;
    int      innerOpen;
} PendingFinally;

// A handler guards the code from its push to its handler, so one left behind by a jump out guards nothing.
static inline bool jaiHandlerGuards(const ExcHandler *h, uint32_t offset) {
    return h->handlerOffset <= h->start ||
           (offset >= h->start && offset < h->handlerOffset);
}

typedef struct VM {
    Value      *stack;
    Value      *stackTop;
    CallFrame  *frames;
    int         frameCount;
    int         frameCapacity;

    JAI_VEC(ExcHandler) handlers;
    JAI_VEC(PendingFinally) finallyPending;
    JAI_VEC(Value)      defers;

    ObjUpvalue *openUpvalues;

    JaiTable    modules;
    ObjModule  *mainModule;
    ObjModule  *builtins;
    JAI_VEC(ObjString *) modulePath;

    Value        pendingException;
    bool         hasException;

    ObjString   *strInit, *strStr, *strRepr, *strEq, *strLt, *strHash, *strLen,
                *strGetItem, *strSetItem, *strContains, *strIter, *strNext,
                *strItems,
                *strEnumerate,
                *strCall, *strAdd, *strSub, *strMul, *strDiv, *strMod,
                *strPow, *strNeg, *strMain, *strSelf, *strMessage;

    ObjClass    *cError, *cTypeError, *cValueError, *cNameError, *cIndexError,
                *cKeyError, *cAttributeError, *cArithmeticError,
                *cDivisionByZeroError, *cOverflowError, *cIOError, *cOSError,
                *cRuntimeError, *cRecursionError, *cStopIteration,
                *cAssertionError, *cImportError, *cFileNotFoundError,
                *cPermissionError, *cParseError, *cLookupError;
    ObjClass    *cIsolateError, *cChannelClosed, *cNoAllocError;

    bool         debugTrace;
    bool         countInstructions;
    bool         attributeInstructions;
    bool         debugGC;
    bool         gcStress;
    unsigned     gcStressEvery;
    bool         releaseMode;
    int          optLevel;

    uint64_t     instructionCount;
    struct ObjFunction **attributed;
    unsigned     attributedCount, attributedCap;
    uint64_t     callCount;
    uint64_t     allocCount;
    uint64_t     icHits, icMisses;
    uint64_t     jitPicAdmits, jitPicRefusals;

    struct GCState *gc;
} VM;

#define JAI_MEGA_WAYS 64u

typedef struct {
    ObjClass  *klass;
    ObjString *name;
    Value      method;
    uint32_t   tableVersion;
    bool       recheck;
} MegaEntry;

struct JaiResultSite {
    InlineCache   *ic;
    const uint8_t *resumeIp;
    int            depth;
    uint8_t        way;
};

typedef struct JaiIsolate {
    JaiIsoCore core;
    int32_t    jitTickEdges;
    int        runDepth;
    int        thunkFrame;
    int        eqRecursion;
    int        hashRecursion;
    int        renderRecursion;
    int64_t    jitThrowIp;
    uint32_t   shapeIdNext;
    struct JitCallDesc *jitFrames;
    struct ObjIter     *jitIterSpare;
    JaiTable   internTableStorage;
    VM         vm;
    MegaEntry  megaCache[JAI_MEGA_WAYS];
    struct JaiResultSite resultSite;
    ObjString *asciiChars[128];
} JaiIsolate;

#define jaiIsolate() ((JaiIsolate *)jaiIsoCore())
#define vm (jaiIsolate()->vm)
#define jaiInternTableStorage (jaiIsolate()->internTableStorage)
#define jaiJitTickEdges (jaiIsolate()->jitTickEdges)
#define sRunDepth       (jaiIsolate()->runDepth)
#define eqDepth         (jaiIsolate()->eqRecursion)
#define hashDepth       (jaiIsolate()->hashRecursion)
#define renderDepth     (jaiIsolate()->renderRecursion)
#define sMegaCache      (jaiIsolate()->megaCache)
#define sResultSite     (jaiIsolate()->resultSite)
#define jaiAsciiChars   (jaiIsolate()->asciiChars)
#define sThunkFrame     (jaiIsolate()->thunkFrame)
#define gJitThrowIp     (jaiIsolate()->jitThrowIp)
#define nextShapeId     (jaiIsolate()->shapeIdNext)
#define gJitFrames      (jaiIsolate()->jitFrames)
#define gJitIterSpare   (jaiIsolate()->jitIterSpare)

static inline ObjString **jaiAsciiCharTable(void) { return jaiAsciiChars; }

void jaiIsolateInitFields(JaiIsolate *iso);
bool jaiIsMainIsolate(void);
void jaiIsolateReleaseAll(void);
extern _Atomic int32_t jaiLiveIsolates;
void jaiInterruptRaise(void);
void jaiInterruptSync(void);
bool jaiInterruptTake(void);

typedef enum {
    JAI_RUN_OK,
    JAI_RUN_COMPILE_ERROR,
    JAI_RUN_RUNTIME_ERROR,
} JaiRunResult;

void jaiVMInit(void);
void jaiVMFree(void);
void jaiVMResetStack(void);

JAI_INLINE void jaiPush(Value v) { *vm.stackTop++ = v; }
JAI_INLINE Value jaiPop(void)    { return *(--vm.stackTop); }
JAI_INLINE Value jaiPeek(int d)  { return vm.stackTop[-1 - d]; }

JaiRunResult jaiVMRunModule(ObjModule *module, ObjFunction *body);

void jaiClassRememberShape(ObjClass *c);
bool jaiClassForShape(uint32_t shape, ObjClass **out);
void jaiShapeCacheRemoveWhite(void);
void jaiShapeCacheRelease(void);
bool jaiClassFindMethod(ObjClass *klass, ObjString *name, Value *out);
bool jaiTypeNameBinding(ObjModule *module, ObjString *name, Value *out);
bool jaiCallMethodWithReceiver(Value method, Value *argsWithReceiver,
                               int count, Value *out);
bool jaiInvokeNativeWithReceiver(Value native, Value *argsWithReceiver,
                                 int count, Value *out);
bool jaiValueFormatShortOn(void);
ObjString *jaiValueFormatLeaf(const Value *parts, int64_t count);
ObjString *jaiValueFormatIntLeaf(Obj *pre, int64_t n, Obj *post);
ObjString *jaiValueFormatIntLeafMemo(Obj *pre, int64_t n, Obj *post);
typedef struct {
    Obj       *pre;
    Obj       *post;
    int64_t    n;
    ObjString *s;
} JaiFmtMemoEntry;
typedef struct JaiFmtSite {
    JaiFmtMemoEntry   *entries;
    uint64_t           mask;
    int64_t            budget;
    void              *leaf;
    JaiFmtMemoEntry   *table;
    uint64_t           fills;
    struct JaiFmtSite *nextOwner;
    bool               dirty;
    struct JaiFmtSite *nextSite;
} JaiFmtSite;
#define JAI_FMT_SITE_ENTRIES 0
#define JAI_FMT_SITE_BUDGET  16
#define JAI_FMT_SITE_LEAF    24
#define JAI_FMT_MEMO_EMPTY ((Obj *)(uintptr_t)1)
static inline uint64_t jaiFmtMemoIndex(const Obj *pre, int64_t n,
                                       const Obj *post, uint64_t mask) {
    uint32_t c = 0;
#if defined(__ARM_FEATURE_CRC32)
    if (pre != NULL) c = __builtin_arm_crc32cd(c, (uint64_t)(uintptr_t)pre);
    if (post != NULL) c = __builtin_arm_crc32cd(c, (uint64_t)(uintptr_t)post);
#else
    if (pre != NULL) c = (uint32_t)(((uintptr_t)pre * 0x9e3779b97f4a7c15ull) >> 32);
    if (post != NULL) c ^= (uint32_t)(((uintptr_t)post * 0xbf58476d1ce4e5b9ull) >> 32);
#endif
    return ((uint64_t)n + c) & mask;
}
JaiFmtSite *jaiFmtSiteNew(void);
void jaiFmtMemoClear(void);
void jaiFmtSitesRelease(void);
ObjString *jaiFmtMemoFill(JaiFmtSite *site, Obj *pre, int64_t n, Obj *post,
                          ObjString *s);
ObjString *jaiStringSliceLeaf(ObjString *s, int64_t start, int64_t stop,
                              int64_t flags);
ObjList *jaiListSliceLeaf(ObjList *list, int64_t start, int64_t stop,
                          int64_t flags);
uint8_t jaiInvokeResultFeedback(const Chunk *chunk, uint16_t cacheIdx,
                                Value receiver);

void jaiMethodCacheRemoveWhite(void);
void jaiMethodCacheInit(void);

bool jaiIndexGet(Value container, Value index, Value *out);

bool jaiContainsOp(Value container, Value element, bool *out);

bool jaiSliceGet(Value container, Value startValue, Value stopValue,
                 Value stepValue, bool hasStart, bool hasStop, bool hasStep,
                 Value *out);

bool jaiCallValue(Value callee, int argc, Value *args, Value *out);

bool jaiCallValue1(Value callee, Value arg, Value *out);

bool jaiCallFn1(Value callee, Value arg, Value *out);

typedef struct {
    ObjClosure  *closure;
    ObjFunction *fn;
    void        *entry;
    Value        callee;
    Value       *limit;
    uint32_t     moduleVersion;
    uint8_t      nargs;
    uint8_t      returnKind;
    bool         intArg;
    bool         flat;
} JaiPreparedFn1;

void jaiPrepareFn1(Value callee, JaiPreparedFn1 *prepared);

bool jaiCallPreparedFn1(JaiPreparedFn1 *prepared, Value arg, Value *out);

void jaiJitForgetFunction(const ObjFunction *fn);

#define JAI_LIST_SHAPE_AT 8
bool jaiListShapeOnGrow(ObjList *list, Value v);
bool jaiListShapeGrownOn(void);
bool jaiListShapeFor(ObjList *list, uint8_t stg);

int  jaiMapPreparedFn1Run(JaiPreparedFn1 *prepared, ObjList *src, int from,
                          ObjList *dst, bool *ok);
bool jaiMapRunOn(void);
int  jaiReduceIntRun(Value combine, ObjList *src, int from, Value *acc,
                     bool *ok);
int  jaiFilterPreparedFn1(JaiPreparedFn1 *prepared, ObjList *src, int from,
                          ObjList *dst, bool *ok);

bool jaiFinishJitDeopt1(ObjClosure *closure, Value *base, int frameBase,
                        Value *out);

bool jaiInvokeMethod(Value receiver, ObjString *name, int argc, Value *args,
                     Value *out);

bool jaiInvokeMethodByName(ObjString *name, Value *argsWithReceiver, int count,
                           Value *out);
void jaiInvokeCacheLearn(InlineCache *ic, Value receiver, ObjString *name);

typedef struct { ObjClass *self; int frames; bool on; } JaiAccessScope;
JaiAccessScope jaiAccessEnter(ObjClass *self);
void jaiAccessLeave(JaiAccessScope prev);
bool jaiBinaryOp(OpCode op, Value a, Value b, Value *out);
bool jaiGetProperty(Value receiver, ObjString *name, Value *out);
bool jaiSetProperty(Value receiver, ObjString *name, Value value);

bool jaiThrow(ObjClass *klass, const char *fmt, ...) JAI_PRINTF(2, 3);
bool jaiThrowValue(Value exception);
void jaiClearException(void);
JaiFrameInfo *jaiBuildTraceback(int *outCount);
void jaiReportUncaught(Value exception);
void jaiDescribeUncaught(Value exception, char **type, char **message,
                         char **traceback);

void jaiPushRoot(Value v);
void jaiPopRoot(void);
void jaiPopRoots(int n);

void jaiVMPrintStack(FILE *out);
void jaiVMPrintStats(FILE *out);

bool jaiLazyEnumerateOn(void);

#endif
