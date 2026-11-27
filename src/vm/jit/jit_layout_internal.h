/* jit_layout_internal.h -- the register plan, the tier's fixed limits, slot kinds, and the
 * layouts of call descriptors, deopt records and branch fixups. */
#ifndef JAI_VM_JIT_LAYOUT_INTERNAL_H
#define JAI_VM_JIT_LAYOUT_INTERNAL_H

#include "vm/jit/jit.h"
#include "vm/vm.h"
#include "vm/gc.h"

#include <stdbool.h>
#include <stdint.h>

#if (defined(__aarch64__) || defined(__arm64__))

/* Two words in x0/x1 per AAPCS64 struct return (no store/load like the old global flag). A bailed
 * callee sends its caller straight to its own bail block, so recursion unwinds in one shot. */
typedef struct { int64_t value; int64_t bailed; } JitResult;

/* ------------------------------------------------------------------ */
/* Register plan                                                        */
/* ------------------------------------------------------------------ */

#define JIT_FIRST_SAVED 19u   /* x19..x28 are callee-saved and ours */
#define JIT_MAX_SAVED   10u
#define JIT_MAX_ROOTS   24u
/* Model entries, not register count -- an inlined body's operand-stack entries live in their own bank, wider than x19..x28. */
#define JIT_MAX_STACK   20u
/* Slots the compile-time model can describe, not the register budget: a declared frame can be wider
 * than what it touches; only the second (measuring) pass is held to JIT_MAX_SAVED. */
#define JIT_MAX_SLOTS   64u
#define JIT_MAX_ARITY    8u   /* arguments arrive in x0..x7 */
/* Deopt stubs dominate this size: each writes out every local and live stack entry. `merge` silently needed 512 -- hence the diagnostics. */
#define JIT_MAX_INSTS 20000u
/* Distinct pooled constants, and loads of them, one body may carry. Past
 * either a constant is simply materialised in registers instead. */
#define JIT_MAX_LITS     64u
#define JIT_MAX_LIT_USES 256u
#define JIT_MAX_FIXUPS 6000u
/* How many links of a refusal chain JAI_JIT_CHAIN will walk out. Each costs one
 * extra compile of the body, and a chain longer than this is not a backlog item
 * anybody is going to clear in one go. */
#define JIT_MAX_CHAIN 8u
#define JIT_SCRATCH_A    9u
#define JIT_SCRATCH_B   10u
#define JIT_SCRATCH_C   11u
#define JIT_SCRATCH_D   12u
/* x13..x17 are caller-saved and the tier names none of them, so a body that
 * calls nothing owns them outright. x18 is Darwin's platform register and is
 * NOT in the range. They are the only registers a loop-invariant hoist can
 * spend without taking one from the locals -- see planHoists. */
#define JIT_FREE_FIRST  13u
#define JIT_FREE_COUNT   5u
/* Two registers each; four list headers is every stencil seen so far. */
#define JIT_MAX_PIC_EXITS JAI_IC_WAYS
#define JIT_MAX_HOIST    4u
/* Register-free string facts (see Emit::strFact). Each costs a guard or two
 * at its loop head and nothing inside the loop. */
#define JIT_MAX_STR_FACTS 8u
/* How many offsets one walk may carry an FP-resident or deferred value into,
 * and how many float operators may write a local's home early. Past the
 * limit every instruction settles instead, so a large float body ran its
 * first sixty-four expressions in the FP bank and the rest through X. See
 * jitCarryLimit and JAITHON_JIT_WIDE_CARRY. */
#define JIT_MAX_CARRY      1024u
#define JIT_MAX_HOME_EARLY  256u
/* How many distinct clobber SITES the measuring pass will remember, so that
 * "does x0..x8 survive across this bytecode range" can be asked of a range
 * rather than of the whole body. Past this the body answers yes everywhere,
 * which is the same answer it gave before the range existed. */
#define JIT_MAX_CLOBBER 24u
/* Appends and storage stamps the measuring pass records per body; see
 * Emit::pushOff. Running out answers "unknown", which only costs a hoist. */
#define JIT_MAX_PUSHREC 24u
/* A hoisted header is proved distinct from at most this many append targets
 * at the hoist; a loop appending to more lists hoists nothing. */
#define JIT_MAX_HOIST_ALIAS 4u
/* Indirect call sites whose closure the measuring pass inlined, and the
 * closure hoists planned from them (see planClosureHoists). Each hoist keeps
 * at most JIT_MAX_CLOS_UP of the callee's upvalues in registers. */
#define JIT_MAX_CLOS_SITES 8u
#define JIT_MAX_CLOS_HOIST 2u
#define JIT_MAX_CLOS_UP    2u
/* Module-global accesses the measuring pass records, and the loops whose
 * keyVersion guard is proved once at the head (see planGuardHoists). */
#define JIT_MAX_GLOBAL_SITES 64u
#define JIT_MAX_GUARD_HOIST   4u
#define JIT_MAX_GLOBAL_ACC   64u
#define JIT_MAX_TAG_PROOF     8u
#define JIT_PUSH_UNKNOWN (-1)
#define JIT_PUSH_FRESH   (-2)
/* Distinct offsets the `match` arms may branch to across a discarded OP_POP
 * (see matchMissResume). One per alternative of one `match`, and `_is_operator`
 * in the lexer -- the largest in the tree -- has 40. Past this the arm refuses,
 * which costs coverage and never an unrecorded join. */
#define JIT_MAX_POPSKIP 128u
/* Repeated from the register plan below, which cannot be declared this early:
 * x0..x8, the bank a call-free body's operand stack uses. */
#define JIT_SCRATCH_BANK_COUNT 9u
#define JIT_MAX_ARGS_OUT 12
/* Locals an OSR form may keep as fields only, and the fields each may have
 * (see jit_sink.c). */
#define JIT_MAX_SINK    2u
#define JIT_SINK_FIELDS 4u
/* Added to everything an OSR form that sank a local returns (a resume offset,
 * -1 or -2), so jaiJitEnterOsr learns from x0 alone whether there are objects
 * to build: a resume offset is a uint32_t, and every other form's x0 stays
 * where it was. */
#define JIT_OSR_SUNK_RET ((int64_t)1 << 40)

/* Values first in JitCallDesc so every field is 8-aligned and the emitted stores can use scaled forms. */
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
    /* Sunk instances (jit_sink.c): an OSR form that keeps a local's object
     * as its fields alone writes them here on every way out, and
     * jaiJitEnterOsr allocates the object once the frame and stack are back
     * in the interpreter's hands. `sinkStackMask` names the stack entries
     * that are such an object; their payload is the sink's index. */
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

/* A `self` entry (the callee of a recursive call) occupies no register; register numbers are
 * derived from the count of value entries below an entry, not from its depth. */
typedef enum {
    SLOT_INT,
    SLOT_FLOAT,
    SLOT_INST,
    /* Fixed class or null, held as the pointer or zero (`x == null` is then a compare against zero);
 * refusing this stopped six hundred stdlib bodies. Cost: materialising picks VAL_NULL/VAL_OBJ off the register at run time -- the tag isn't a static property of the kind. */
    SLOT_MAYBE_INST,
    SLOT_SELF,
    SLOT_OPAQUE,  /* present in a register, but nothing may be done with it */
    SLOT_CLOSURE,
    SLOT_CLASS,
    SLOT_FUNC,
    SLOT_NATIVE,
    SLOT_ITER,    /* ObjIter this body built, held raw; its index stays in memory (not a register) -- costs a load/store
                   * per iteration but means a deopt needs no write-back, since the stack's iterator is always current. */
    SLOT_BOOL,    /* 0 or 1 in a register -- a Value's boolean member is its low byte, so the same word serves both. */
    SLOT_NULL,    /* What `-> void` returns: a defined zero in a register (droppable, or written out by a deopt) whose
                   * tag is VAL_NULL rather than the VAL_OBJ every other kind chain in this file falls through to. */
    SLOT_OBJ,     /* Heap object of a type this tier doesn't model, held raw: may only be read, passed, stored and rooted. */
    SLOT_LIST,    /* ObjList *, raw -- safe for the same reason an instance is: nothing moves, and a call spills it as a root first. */
    SLOT_MAYBE_OBJ,
    SLOT_DYNAMIC,
    /* A reference to a sunk instance (jit_sink.c): no register, no object --
     * its fields are in the frame. Only ever on the operand stack between a
     * local read and the inlined call that consumes it; never a local's kind,
     * never at a join, never in a stack signature. */
    SLOT_VREF
} SlotKind;

#define JIT_RET_TAG_SHIFT 8u

_Static_assert(SLOT_MAYBE_OBJ <= 15,
               "a SlotKind must fit the four bits stackSignatureAt packs it into");
_Static_assert(SLOT_DYNAMIC == SLOT_MAYBE_OBJ + 1 && SLOT_DYNAMIC == 16,
               "SLOT_DYNAMIC is a return kind only: it is never packed into a "
               "stack signature, so it alone may sit past the four-bit limit");


/* Floats live in X registers, visiting d0/d1 only for the arithmetic itself -- simpler-but-correct beats
 * a second register bank (own allocator/save-set/spill rules) for a tier this young. Nothing calls between the fmovs, so the scratch pair is safe. */
#define JIT_FSCRATCH_A 0u
#define JIT_FSCRATCH_B 1u

/* A SLOT_FLOAT entry may live in an FP register between the instruction that computes it and the one
 * that consumes it: entry i's canonical home is x(19+regBase+i), but `fpLive` bit i means that copy is stale and v(16+i) holds the value instead. Bank v16..v25 is caller-saved on purpose (nothing here survives a call); the index is shared with the X bank so two live entries can never collide. */
#define JIT_FP_BANK 16u

/* Same argument for a float LOCAL: v8..v15 is ABI-preserved across a call, nothing else here names it,
 * and only fmov/ldr d/str d ever touch a local's home -- never arithmetic -- so a slot parked here is a bit-exact 64-bit home (a kind the allocator guessed wrong costs an fmov, never wrong bits). */
#define JIT_FP_FIRST_SAVED 8u
#define JIT_FP_MAX_SAVED   8u

#define JIT_MAX_DEOPT     160u
#define JIT_MAX_EXIT      8u
/* Self-calls and direct calls to a callee that writes share this table, so it
 * is sized for a body with several of each rather than for recursion alone. */
#define JIT_MAX_SELF_SLOW 32u
#define JIT_MAX_GROW      16u

#define FIXUP_BAIL   UINT32_MAX
#define FIXUP_ENTRY  (UINT32_MAX - 1u)
#define FIXUP_THREW  (UINT32_MAX - 2u)
#define FIXUP_OVF    (UINT32_MAX - 3u)   /* minus 0,1,2 for the three operators */
#define FIXUP_DEOPT    (UINT32_MAX - 7u)                     /* minus a deopt index */
#define FIXUP_EXIT     (FIXUP_DEOPT - JIT_MAX_DEOPT)         /* minus an exit index */
#define FIXUP_SELFSLOW (FIXUP_EXIT - JIT_MAX_EXIT)           /* minus a self-call index */
#define FIXUP_GROW     (FIXUP_SELFSLOW - JIT_MAX_SELF_SLOW)  /* minus a growth index */
#define JIT_MAX_COLD      48u
#define FIXUP_COLD     (FIXUP_GROW - JIT_MAX_GROW)           /* minus a cold index */

/* Every sentinel range must stay above any offset a real chunk can have. A
 * chunk that large is not representable long before this matters, so half the
 * u32 range is an enormous margin -- the point is that the build fails if the
 * tables ever grow enough to reach down into bytecode-offset territory. */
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
    uint32_t targetOffset; /* bytecode offset, or FIXUP_BAIL / FIXUP_ENTRY */
    bool     conditional;
    int64_t  depth;
} Fixup;

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_LAYOUT_INTERNAL_H */
