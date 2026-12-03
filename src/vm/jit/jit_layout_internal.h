// Register plan, fixed limits, slot kinds, and the call descriptor, deopt record and fixup layouts for the arm64 JIT.

#ifndef JAI_VM_JIT_LAYOUT_INTERNAL_H
#define JAI_VM_JIT_LAYOUT_INTERNAL_H

#include "vm/jit/jit.h"
#include "vm/vm.h"
#include "vm/gc.h"

#include <stdbool.h>
#include <stdint.h>

#if (defined(__aarch64__) || defined(__arm64__))

typedef struct { int64_t value; int64_t bailed; } JitResult;

#define JIT_FIRST_SAVED 19u
#define JIT_MAX_SAVED   10u
#define JIT_MAX_ROOTS   24u
#define JIT_MAX_STACK   20u
#define JIT_MAX_SLOTS   64u
#define JIT_MAX_ARITY    8u
#define JIT_MAX_PARAMS  16u
#define JIT_MAX_INSTS 80000u
#define JIT_MAX_LITS     64u
#define JIT_MAX_LIT_USES 256u
#define JIT_MAX_FIXUPS 12000u
#define JIT_JOIN_FACTS 4u
#define JIT_MAX_GUARD_CLASSES 4u
#define JIT_MAX_CHAIN 8u
#define JIT_SCRATCH_A    9u
#define JIT_SCRATCH_B   10u
#define JIT_SCRATCH_C   11u
#define JIT_SCRATCH_D   12u
#define JIT_FREE_FIRST  13u
#define JIT_FREE_COUNT   5u
#define JIT_MAX_PIC_EXITS JAI_IC_WAYS
#define JIT_MAX_HOIST    4u
#define JIT_MAX_STR_FACTS 8u
#define JIT_MAX_CARRY      1024u
#define JIT_MAX_HOME_EARLY  256u
#define JIT_MAX_CLOBBER 24u
#define JIT_MAX_PUSHREC 24u
#define JIT_MAX_HOIST_ALIAS 4u
#define JIT_MAX_CLOS_SITES 8u
#define JIT_MAX_CLOS_HOIST 2u
#define JIT_MAX_CLOS_UP    2u
#define JIT_MAX_GLOBAL_SITES 64u
#define JIT_MAX_GUARD_HOIST   4u
#define JIT_MAX_GLOBAL_ACC   64u
#define JIT_MAX_TAG_PROOF     8u
#define JIT_PUSH_UNKNOWN (-1)
#define JIT_PUSH_FRESH   (-2)
#define JIT_MAX_POPSKIP 128u
#define JIT_SCRATCH_BANK_COUNT 9u
#define JIT_MAX_ARGS_OUT 12
#define JIT_MAX_SINK    2u
#define JIT_SINK_FIELDS 4u
#define JIT_OSR_SUNK_RET ((int64_t)1 << 40)

typedef struct JitCallDesc {
    struct JitCallDesc *link;
    int64_t nroots;
    Value   roots[JIT_MAX_ROOTS];
    Value   callee;
    Value   args[JIT_MAX_ARGS_OUT];
    Value   result;
    int64_t argc;
    int64_t aux;
} JitCallDesc;

typedef struct {
    int64_t ip;
    int64_t base;
    int64_t nlocals;
    int64_t nstack;
    int64_t skipLocals;
    Value   locals[JIT_MAX_SLOTS + 1];
    Value   stack[JIT_MAX_STACK + 1];
    int64_t sinkCount;
    int64_t sinkStackMask;
    struct {
        int64_t   local;
        int64_t   live;
        ObjClass *cls;
        int64_t   nfields;
        Value     fields[JIT_SINK_FIELDS];
    } sinks[JIT_MAX_SINK];
} JitDeoptRecord;

_Static_assert(JIT_MAX_SLOTS <= 64,
               "skipLocals is one bit per local slot");
_Static_assert(JIT_MAX_STACK + 1 <= 32 && JIT_MAX_SINK <= 2,
               "sinkStackMask is 32 bits of stack entries per sink");

typedef enum {
    SLOT_INT,
    SLOT_FLOAT,
    SLOT_INST,
    SLOT_MAYBE_INST,
    SLOT_SELF,
    SLOT_OPAQUE,
    SLOT_CLOSURE,
    SLOT_CLASS,
    SLOT_FUNC,
    SLOT_NATIVE,
    SLOT_ITER,
    SLOT_BOOL,
    SLOT_NULL,
    SLOT_OBJ,
    SLOT_LIST,
    SLOT_MAYBE_OBJ,
    SLOT_DYNAMIC,
    SLOT_VREF
} SlotKind;

#define JIT_RET_TAG_SHIFT 8u

_Static_assert(SLOT_VREF <= 31,
               "a SlotKind must fit the five bits stackSignatureAt packs it into");
_Static_assert(SLOT_DYNAMIC == 16 && SLOT_MAYBE_OBJ <= 15,
               "an OSR form packs a local's kind into four bits and stores a "
               "dynamic local as opaque, so only SLOT_DYNAMIC and later may "
               "sit past the four-bit limit");


#define JIT_FSCRATCH_A 0u
#define JIT_FSCRATCH_B 1u

#define JIT_FP_BANK 16u

#define JIT_FP_FIRST_SAVED 8u
#define JIT_FP_MAX_SAVED   8u

#define JIT_MAX_DEOPT     640u
#define JIT_MAX_EXIT      8u
#define JIT_MAX_SELF_SLOW 32u
#define JIT_MAX_GROW      16u

#define FIXUP_BAIL   UINT32_MAX
#define FIXUP_ENTRY  (UINT32_MAX - 1u)
#define FIXUP_THREW  (UINT32_MAX - 2u)
#define FIXUP_OVF    (UINT32_MAX - 3u)
#define FIXUP_DEOPT    (UINT32_MAX - 7u)
#define FIXUP_EXIT     (FIXUP_DEOPT - JIT_MAX_DEOPT)
#define FIXUP_SELFSLOW (FIXUP_EXIT - JIT_MAX_EXIT)
#define FIXUP_GROW     (FIXUP_SELFSLOW - JIT_MAX_SELF_SLOW)
#define JIT_MAX_COLD      48u
#define FIXUP_COLD     (FIXUP_GROW - JIT_MAX_GROW)

_Static_assert(FIXUP_COLD - JIT_MAX_COLD > UINT32_MAX / 2u,
               "jit fixup sentinels have grown down into bytecode offsets");
_Static_assert(FIXUP_COLD < FIXUP_GROW - (JIT_MAX_GROW - 1u),
               "jit growth and cold fixup ranges overlap");
_Static_assert(FIXUP_EXIT < FIXUP_DEOPT - (JIT_MAX_DEOPT - 1u),
               "jit deopt and exit fixup ranges overlap");
_Static_assert(FIXUP_SELFSLOW < FIXUP_EXIT - (JIT_MAX_EXIT - 1u),
               "jit exit and self-call fixup ranges overlap");
_Static_assert(FIXUP_GROW < FIXUP_SELFSLOW - (JIT_MAX_SELF_SLOW - 1u),
               "jit self-call and growth fixup ranges overlap");

typedef struct {
    int      instIndex;
    uint32_t targetOffset;
    bool     conditional;
    bool     joinDeep;
    int16_t  joinLocal[JIT_JOIN_FACTS];
    uint32_t joinShape[JIT_JOIN_FACTS];
    int64_t  depth;
} Fixup;

#endif

#endif
