// Emit, the state one JIT compile carries through both passes, and the registers
// the operand stack and loop heads reserve.
#ifndef JAI_VM_JIT_EMIT_INTERNAL_H
#define JAI_VM_JIT_EMIT_INTERNAL_H

#include "vm/jit/jit_layout_internal.h"

#include <stdlib.h>

#if (defined(__aarch64__) || defined(__arm64__))

typedef struct {
    uint32_t  code[JIT_MAX_INSTS];
    unsigned  count;

    SlotKind  stack[JIT_MAX_STACK];
    uint32_t  stackShape[JIT_MAX_STACK];
    ObjClass *stackClass[JIT_MAX_STACK];
    Value     stackSeen[JIT_MAX_STACK];
    SlotKind  clashKind;
    bool      pendingRetry;
    uint8_t   unarmedOp;
    uint32_t  firstUnarmedAt;
    bool      haveFirstUnarmed;
    uint32_t  unarmedAt;
    uint32_t  popSkip[JIT_MAX_POPSKIP];
    unsigned  popSkipCount;
    uint8_t   stackObjType[JIT_MAX_STACK];
    Value     stackElem[JIT_MAX_STACK];
    uint8_t   stackElemDecl[JIT_MAX_STACK];
    int       stackLocal[JIT_MAX_STACK];
    uint32_t  stackLocalEpoch[JIT_MAX_STACK];
    bool      stackAscii[JIT_MAX_STACK];
    bool      stackUnit[JIT_MAX_STACK];
    bool      stackPinned[JIT_MAX_STACK];
    bool      stackMixed[JIT_MAX_STACK];
    bool      stackNullLit[JIT_MAX_STACK];
    struct { int local; uint16_t field; SlotKind kind; } known[16];
    unsigned  knownCount;
    SlotKind  localKind[JIT_MAX_SLOTS + 1];
    uint32_t  localShape[JIT_MAX_SLOTS + 1];
    ObjClass *localClass[JIT_MAX_SLOTS + 1];
    bool      localTyped[JIT_MAX_SLOTS + 1];
    Value     localSeen[JIT_MAX_SLOTS + 1];
    uint8_t   localElemDecl[JIT_MAX_SLOTS + 1];
    uint8_t   localObjType[JIT_MAX_SLOTS + 1];
    Value    *observed;
    bool      assumedIntReturn;
    unsigned  depth;
    unsigned  valueDepth;
    unsigned  maxValue;
    unsigned  maxValueAll;

    Fixup     fixups[JIT_MAX_FIXUPS];
    unsigned  fixupCount;

    int      *offsetToInst;
    int64_t  *offsetToDepth;
    const int *chunkDepth;
    int        chunkDepthCount;

    unsigned  arity;
    unsigned  base;
    int       accSlot;
    bool      accWanted;
    bool      usesSlot0;
    unsigned  maxSlotUsed;
    bool      measuring;
    bool      spilled;
    unsigned  localsFrameOffset;
    bool      osr;
    uint32_t  osrTop;
    uint32_t  osrEnd;
    bool      hasIter;
    uint8_t   iterKind;
    Value     elemSample;
    bool      elemMixed;
    uint8_t   elemStg;
    bool      localStgPin[JIT_MAX_SLOTS + 1];
    bool      elemStgPin;
    uint8_t   slotXReg[JIT_MAX_SLOTS + 1];
    uint8_t   slotFpReg[JIT_MAX_SLOTS + 1];
    unsigned  xLocals;
    unsigned  fpLocals;
    uint32_t  slotUse[JIT_MAX_SLOTS + 1];
    uint32_t  slotSaveX[JIT_MAX_SLOTS + 1];
    uint32_t  slotSaveFp[JIT_MAX_SLOTS + 1];
    const uint8_t *loopDepth;
    unsigned  loopDepthCount;
    unsigned  fpSaveOffset;
    unsigned  iterFrameOffset;
    bool      noInline;
    bool      inlined;
    bool      mapKernel;
    uint8_t   mapKernelKind;
    int       mapKernelHead;
    int       mapKernelExit;
    unsigned  mapKernelReg;
    bool      inlining;
    unsigned  inlDepth;
    unsigned  inlPinned;
    unsigned  inlValueBase;
    uint32_t  inlIp;
    int       inlClosureReg;
    int       inlSlot[JIT_MAX_SLOTS + 1];
    bool      dynamicLocal[JIT_MAX_SLOTS + 1];
    bool      needDynamic[JIT_MAX_SLOTS + 1];
    bool      nullableLocal[JIT_MAX_SLOTS + 1];
    bool      needNullable[JIT_MAX_SLOTS + 1];
    bool      pendingRange;
    bool      rangeInclusive;
    bool      rangeStartKnown;
    int64_t   rangeStartVal;
    uint32_t  rangeBuildIp;
    unsigned  iterSlot;
    uint32_t  iterExit;
    int       exitStub[JIT_MAX_EXIT];
    uint32_t  exitOffset[8];
    unsigned  exitCount;
    bool      usesUpvalues;
    bool      wroteHeap;
    bool      mayCollect;
    bool      callExempt;
    bool      inProtected;
    bool      instClean;
    JaiTable *globalsTable;
    uint32_t  globalsKeyVersion;
    JaiTable *staticsTable;
    uint32_t  staticsKeyVersion;
    JaiTable *modTable;
    uint32_t  modKeyVersion;
    bool      callsOut;
    bool      clobbersScratch;
    uint32_t  clobberOff[JIT_MAX_CLOBBER];
    bool      clobberAlloc[JIT_MAX_CLOBBER];
    bool      allocOnlyCall;
    unsigned  clobberCount;
    bool      clobberSpill;
    uint32_t  globalOff[JIT_MAX_GLOBAL_SITES];
    unsigned  globalSiteCount;
    bool      globalSiteSpill;
    struct { uint32_t top, end; } guardHoist[JIT_MAX_GUARD_HOIST];
    unsigned  guardHoistCount;
    struct {
        uint32_t  off;
        JaiEntry *slot;
        uint8_t   kind;
        bool      write;
    } globalAcc[JIT_MAX_GLOBAL_ACC];
    unsigned  globalAccCount;
    bool      globalAccSpill;
    struct {
        uint32_t  top, end;
        JaiEntry *slot;
        uint8_t   kind;
        uint8_t   reg;
        bool      allocs;
    } tagProof[JIT_MAX_TAG_PROOF];
    unsigned  tagProofCount;
    uint32_t  pushOff[JIT_MAX_PUSHREC];
    int16_t   pushSlot[JIT_MAX_PUSHREC];
    unsigned  pushCount;
    bool      pushSpill;
    uint32_t  stampOff[JIT_MAX_PUSHREC];
    unsigned  stampCount;
    bool      stampSpill;
    unsigned  clobberDepth;
    bool      scratchValues;
    unsigned  splitAt;
    bool      bodyCalls;
    uint32_t  slotWriteLo[JIT_MAX_SLOTS + 1];
    uint32_t  slotWriteHi[JIT_MAX_SLOTS + 1];
    uint32_t  slotIndexLo[JIT_MAX_SLOTS + 1];
    uint32_t  slotIndexHi[JIT_MAX_SLOTS + 1];
    uint32_t  slotStoreLo[JIT_MAX_SLOTS + 1];
    uint32_t  slotStoreHi[JIT_MAX_SLOTS + 1];
    unsigned  slotIndexUse[JIT_MAX_SLOTS + 1];
    uint32_t  slotEqLo[JIT_MAX_SLOTS + 1];
    uint32_t  slotEqHi[JIT_MAX_SLOTS + 1];
    unsigned  slotEqUse[JIT_MAX_SLOTS + 1];
    struct {
        uint32_t top, end;
        uint8_t  slot, itemsReg, countReg;
        bool     rangeOk;
        uint16_t rVar, rCur, rEnd;
        bool     str;
        bool     inside;
        uint8_t  aliasCount;
        uint8_t  aliasSlot[JIT_MAX_HOIST_ALIAS];
        bool     stgPin;
        uint8_t  stg;
        bool     hasCount;
        bool     hasVer;
        uint8_t  verReg;
    } hoist[JIT_MAX_HOIST];
    unsigned  hoistCount;
    struct {
        uint32_t top, end;
        uint8_t  slot;
        bool     ascii, interned;
    } strFact[JIT_MAX_STR_FACTS];
    unsigned  strFactCount;
    bool      iterUnarmed;
    struct {
        uint32_t top, end;
        uint8_t  slot, countReg, verReg;
    } pushHoist[2];
    unsigned  pushHoistCount;
    struct {
        uint32_t top, end;
        uint8_t  reg;
        bool     live;
    } iterHoist[2];
    unsigned  iterHoistCount;
    struct {
        uint32_t off;
        uint8_t  slot;
        ObjClosure *sample;
    } closSite[JIT_MAX_CLOS_SITES];
    unsigned  closSiteCount;
    struct {
        uint32_t top, end;
        uint8_t  slot;
        ObjFunction *fn;
        uint8_t  upCount;
        uint8_t  upIdx[JIT_MAX_CLOS_UP];
        uint8_t  upReg[JIT_MAX_CLOS_UP];
        uint8_t  upKind[JIT_MAX_CLOS_UP];
    } closHoist[JIT_MAX_CLOS_HOIST];
    unsigned  closHoistCount;
    unsigned  inlClosHoist;
    bool      inlBorrowResult;
    uint32_t  walkFrom;
    bool      inlShared;
    bool      inlHomes;
    unsigned  inlHomeLo;
    unsigned  inlHomeNext;
    unsigned  inlLoopCount;
    unsigned  inlBranchCount;
    bool      homeStgPin[JIT_MAX_SLOTS + 1];
    uint8_t   homeStg[JIT_MAX_SLOTS + 1];
    uint32_t  inlExitOff;
    unsigned  inlRetVi;
    bool      inlRetSet;
    SlotKind  inlRetKind;
    uint32_t  inlRetShape;
    ObjClass *inlRetClass;
    uint8_t   sinkOf[JIT_MAX_SLOTS + 1];
    unsigned  sinkCount;
    struct {
        ObjClass *cls;
        unsigned  local;
        unsigned  nfields;
        SlotKind  kind[JIT_SINK_FIELDS];
        uint16_t  argSlot[JIT_SINK_FIELDS];
        unsigned  homeOff;
        bool      entryLive;
        uint8_t   fpHome[JIT_SINK_FIELDS];
    } sink[JIT_MAX_SINK];
    unsigned  inlSinkBind;
    uint8_t   stackSunk[JIT_MAX_STACK];
    uint8_t   hoistPool[JIT_FREE_COUNT + JIT_SCRATCH_BANK_COUNT];
    unsigned  hoistPoolCount;
    unsigned  hoistTaken;
    unsigned  scratchRoom;
    const char *whyNot;
    char        whyBuf[96];
    char        whySub[80];
    uint8_t     lastOp;
    unsigned  descOffset;
    unsigned  dynOffset;
    bool      usesDyn;
    uint64_t  dynWritten;
    bool      tailCalls;
    int       exceptionExit;
    bool      overflowUsed[3];
    int       overflowStub[3];

    struct {
        uint32_t ip;
        unsigned depth;
        unsigned valueDepth;
        SlotKind kinds[JIT_MAX_STACK + 1];
        ObjClass *classes[JIT_MAX_STACK + 1];
        uint8_t  sunk[JIT_MAX_STACK + 1];
        bool     lastFromDesc;
        uint32_t fpLive;
        uint32_t fpBorrow;
        uint8_t  fpBorrowReg[32];
        int      stub;
        unsigned bindLocal;
    } deopt[JIT_MAX_DEOPT];
    unsigned  deoptCount;
    unsigned  bindAfterSlot;
    uint32_t  bindAfterIp;
    struct {
        int      returnTo;
        int      stub;
        unsigned roots;
        unsigned deoptBail;
        unsigned deoptKind;
        unsigned tag;
        unsigned resultReg;
        ObjClosure *callee;
        bool     calleeFromReg;
        unsigned calleeReg;
        int      retType;
        uint32_t retShape;
    } selfSlow[JIT_MAX_SELF_SLOW];
    unsigned  selfSlowCount;
    struct {
        int      returnTo;
        int      stub;
        unsigned listReg;
        unsigned valReg;
        unsigned tag;
        unsigned countReg;
        bool     keeps;
        bool     shape;
        int16_t  target;
    } grow[JIT_MAX_GROW];
    unsigned  growCount;
    struct {
        int      stub;
        int      returnTo;
        uint32_t insn;
        uint8_t  kind;
        uint8_t  rOut, rCount;
        bool     countW;
        int      deoptK;
        uint8_t  rItems;
        uint32_t tag;
    } cold[JIT_MAX_COLD];
    unsigned  coldCount;
    uint32_t  curOffset;
    uint32_t  chainSkip[JIT_MAX_CHAIN];
    unsigned  chainSkipCount;
    unsigned  instDepth;
    unsigned  instValueDepth;
    bool      hasSelfCall;
    unsigned  locals;
    unsigned  frameBytes;
    unsigned  savedCount;

    int       limitLiteral;
    int       bailBlock;

    bool      litPool;
    unsigned  litCount;
    uint64_t  litVal[JIT_MAX_LITS];
    unsigned  litUseCount;
    int       litUseInst[JIT_MAX_LIT_USES];
    uint8_t   litUseIdx[JIT_MAX_LIT_USES];

    SlotKind  returnKind;
    uint32_t  returnShape;
    bool      returnShapeOpen;
    bool      sawReturn;
    bool      dynamicReturn;
    bool      coldCallee;

    bool      failed;

    uint32_t  fpLive;
    bool      fpOff;
    uint32_t  fpCarry[JIT_MAX_CARRY];
    unsigned  fpCarryCount;
    uint32_t  homeEarly[JIT_MAX_HOME_EARLY];
    unsigned  homeEarlyCount;
    uint32_t  fpBorrow;
    uint8_t   fpBorrowReg[32];

    uint32_t  kPend;
    int64_t   kPendVal[32];
    uint32_t  kKnown;
    int64_t   kKnownVal[32];
    uint32_t  fTwo;
    uint32_t  xBorrow;
    uint8_t   xBorrowReg[32];
    uint64_t  dynGuarded;
    uint32_t  fpSrc;
    uint8_t   fpSrcSlot[32];
    uint32_t  fpSrcEpoch[32];
    uint32_t  localEpoch;
    int       picExits[JAI_IC_WAYS];
    unsigned  picExitCount;

    uint32_t  idxKnown;
    uint8_t   idxBase[32];
    int32_t   idxOff[32];
    int32_t   spanLo[JIT_MAX_SLOTS + 1];
    int32_t   spanHi[JIT_MAX_SLOTS + 1];
    bool      spanOk[JIT_MAX_SLOTS + 1];
    uint8_t   spanBase[JIT_MAX_SLOTS + 1];
    bool      spanSeen[JIT_MAX_SLOTS + 1];
    bool      rangeHead;
    uint16_t  rangeVar, rangeCur, rangeEnd;
    uint32_t  deferCarry[JIT_MAX_CARRY];
    unsigned  deferCarryCount;
} Emit;

static inline Emit *jitEmitScratch(Emit **slot) {
    if (*slot == NULL) *slot = calloc(1, sizeof(Emit));
    if (*slot == NULL) JAI_PANIC("out of memory for a JIT compile buffer");
    return *slot;
}

#define JIT_SLOTS_REG (JIT_FIRST_SAVED)
#define JIT_IDX_REG   (JIT_FIRST_SAVED + 1u)
#define JIT_LIM_REG   (JIT_FIRST_SAVED + 2u)
#define JIT_START_REG (JIT_FIRST_SAVED + 3u)
#define JIT_ITER_REG  (JIT_FIRST_SAVED + 4u)
#define JIT_PAIR_ITER_REG (JIT_FIRST_SAVED + 1u)

#define JIT_INL_BANK   0u
#define JIT_INL_COUNT  JIT_SCRATCH_BANK_COUNT

#define JIT_INL_FP_BANK 2u

typedef struct {
    uint8_t stg;
    uint8_t alt;
    bool    dynamic;
} ListAccess;

typedef enum { DISCARD_NO, DISCARD_POP, DISCARD_POP_RETURN } DiscardKind;

#endif

#endif
