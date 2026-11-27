/* jit_emit_internal.h -- Emit, the state one compile carries through both passes, and the
 * registers the operand stack and the loop heads reserve. */
#ifndef JAI_VM_JIT_EMIT_INTERNAL_H
#define JAI_VM_JIT_EMIT_INTERNAL_H

#include "vm/jit/jit_layout_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

typedef struct {
    uint32_t  code[JIT_MAX_INSTS];
    unsigned  count;

    SlotKind  stack[JIT_MAX_STACK];
    uint32_t  stackShape[JIT_MAX_STACK];
    ObjClass *stackClass[JIT_MAX_STACK];
    Value     stackSeen[JIT_MAX_STACK];
    /* The object type this SLOT_OBJ entry is expected to have, as ObjType + 1,
     * or 0 for "no expectation". For results the tier produces itself and so
     * has no Value to sample -- an f-string's, a builtin method's predicted
     * from its site's feedback, a `str()` call's -- where the type is known
     * even though the object does not exist until run time.
     *
     * A PREDICTION, not a proof: every consumer already re-checks Obj.type and
     * deoptimises on a miss, so this only chooses which guard to emit. That is
     * why it survives a branch merge and is not listed in clearStackProofs --
     * see the contrast drawn at stackAscii below. */
    /* The kind that could not be adopted into a local already typed otherwise;
     * read only by kindClash, to say WHICH two kinds disagreed. */
    SlotKind  clashKind;
    /* A slot asked to be widened or made dynamic, with the walk carrying on
     * anyway so the REST of them are found in the same pass. The attempt is
     * already lost when this is set; it exists so ONE retry fixes every
     * clashing slot instead of one per attempt.
     *
     * The budget is five attempts and each clash used to cost one, so a body
     * with four clashing locals spent four of them before it could even try:
     * `lead_with_extremes` in jaicv has exactly that, and `thick_contours`
     * carries 13% of the jaicv benchmark's interpreted work behind the same
     * thing.
     *
     * MEASURING PASS ONLY. Carrying on after a clash leaves the model and the
     * emitted code disagreeing, which is fine when the output is discarded and
     * segfaults when it is not -- that was measured, not guessed. */
    bool      pendingRetry;
    /* See emitUnarmedDeopt: the opcode and offset the walk stopped at, so the
     * fixup pass can name the cause and not just the symptom. */
    uint8_t   unarmedOp;
    /* The FIRST unarmed stop of the walk (unarmedAt is the last), and
     * whether there was one. See earlyUnarmedDecline. */
    uint32_t  firstUnarmedAt;
    bool      haveFirstUnarmed;
    uint32_t  unarmedAt;
    /* Offsets this walk branched to across an OP_POP it never emitted; see
     * matchMissResume. Nothing in the BYTECODE branches there, so every test in
     * the walk that asks "can something else reach this offset" by scanning the
     * chunk has to be told about them separately -- the ones that scan the
     * fixup list instead already see them. */
    uint32_t  popSkip[JIT_MAX_POPSKIP];
    unsigned  popSkipCount;
    uint8_t   stackObjType[JIT_MAX_STACK];
    /* An exemplar of what THIS list entry's elements are, for a list the body
     * built itself and so has no live sample of. `OP_BUILD_LIST` knows the kind
     * of everything it just popped; nothing downstream does, because the list
     * does not exist until run time.
     *
     * A prediction of the same standing as stackSeen: whatever reads it emits
     * the guard it would have emitted anyway. For an int, float or bool the
     * exemplar is a synthesised immediate and so has no lifetime at all; for an
     * object it is the element's own live sample, which was already being held
     * here and is reachable for the same reasons it was. */
    Value     stackElem[JIT_MAX_STACK];
    uint8_t   stackElemDecl[JIT_MAX_STACK];
    int       stackLocal[JIT_MAX_STACK];
    /* localEpoch when the entry was pushed from its local. stackLocal says
     * which local an entry was READ from; this says whether that local still
     * holds it, which is what a memo keyed on the local needs (see
     * stackLocalCurrent). */
    uint32_t  stackLocalEpoch[JIT_MAX_STACK];
    bool      stackAscii[JIT_MAX_STACK];
    bool      stackUnit[JIT_MAX_STACK];
    /* This entry is a compile-time constant resolved out of the module, not a
     * value loaded at run time -- so its type is a FACT and the arms that
     * consume it owe no guard. Only OP_GET_GLOBAL's by-value arms set it, and
     * ObjModule::version retires the whole form if the binding could change
     * (jaiValueIsInertGlobal decides which kinds qualify). Rides alongside
     * SLOT_OBJ rather than taking a SlotKind of its own: the kind is 4 bits
     * and full. */
    bool      stackPinned[JIT_MAX_STACK];
    /* On a list iterator (SLOT_ITER shape 1) only, written by OP_GET_ITER's
     * list arm and read by OP_FOR_ITER_BIND's: the live list holds instances
     * of more than one class, so the loop variable is bound unpinned and its
     * calls dispatch through the site's cache. Meaningless on any other
     * entry, and nothing else reads it. */
    bool      stackMixed[JIT_MAX_STACK];
    bool      stackNullLit[JIT_MAX_STACK];
    struct { int local; uint16_t field; SlotKind kind; } known[16];
    unsigned  knownCount;
    SlotKind  localKind[JIT_MAX_SLOTS + 1];
    uint32_t  localShape[JIT_MAX_SLOTS + 1];
    ObjClass *localClass[JIT_MAX_SLOTS + 1];
    bool      localTyped[JIT_MAX_SLOTS + 1];
    /* Kept only so a field read on this local has something to read the field's type off; a local bound
     * from a list element has no argument to look at (why nbody's `advance`'s `bi` couldn't have its fields read). */
    Value     localSeen[JIT_MAX_SLOTS + 1];
    /* stackElemDecl carried across the bind that named this local. */
    uint8_t   localElemDecl[JIT_MAX_SLOTS + 1];
    /* And stackObjType, for the same reason and by the same route. Without it
     * a callee's observed return type survives exactly as long as the value
     * stays on the operand stack: `let w = window_of(...)` then `w.len()`
     * loses it at the bind, which is every use that matters. */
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
    /* What the BYTECODE says the operand stack is at each offset, from
     * jaiChunkStackDepths -- an oracle this file did not write, checked against
     * every deopt record. NULL only when the chunk would not verify, which is
     * already impossible by the time anything is compiled. See modelAgreesWithChunk. */
    const int *chunkDepth;
    int        chunkDepthCount;

    unsigned  arity;
    /* Slot 0 is the callee for a plain call, the RECEIVER for a method (so `self.x` reads it). Touching
     * it turns it into an ordinary local plus an extra incoming argument; untouched (every plain function), it costs nothing. */
    unsigned  base;
    /* A list comprehension's accumulator. `OP_BUILD_LIST` pushes it BEFORE the
     * loop head, so it sits below the window the OSR model tracks and
     * `OP_LIST_APPEND` used to refuse outright -- which left every comprehension
     * in the language running interpreted. It lives at a fixed FRAME SLOT for
     * the whole loop, so the append arm reloads it from there through
     * JIT_SLOTS_REG rather than trusting a hoist, and guards that what it found
     * is really a list. `accWanted` costs one reserved callee-saved register
     * (see osrReserved), because emitListStore needs the container in a
     * register that survives its four loads and the grow stub's call. */
    int       accSlot;
    bool      accWanted;
    bool      usesSlot0;
    /* Highest slot the body actually names -- not maxSlots, the (routinely larger) frame window the
     * interpreter reserves. Every slot here costs one of the ten callee-saved registers. */
    unsigned  maxSlotUsed;
    /* The first pass exists to find maxValue and maxSlotUsed, so it must not
     * stop at a budget computed from a slot count it is still discovering. */
    bool      measuring;
    /* Locals spill to the frame instead of registers when the body has more live values than callee-saved
     * registers (nbody's `advance` wants nineteen); the operand stack always stays in registers. Flags that the PER-SLOT plan (slotXReg/slotFpReg) is in force: busiest slots keep a register, the rest live in the frame, as the OSR tier does. */
    bool      spilled;
    unsigned  localsFrameOffset;
    /* OSR: locals ARE the interpreter's frame slots via a pointer handed to the entry -- nothing is copied
     * either way, which is also what makes a deopt cheap here: only the operand stack needs rebuilding. */
    bool      osr;
    uint32_t  osrTop;
    uint32_t  osrEnd;
    /* `for i in a..b` compiled as a counted loop: the iterator object stays on the interpreter's stack
     * untouched, only its index rides in a register, and every exit writes it back. */
    bool      hasIter;
    /* 1 a unit-step range, 2 a list, 3 a dict-items view, 4 a list of 2-tuples
     * at a pair head, 5 an enumerate snapshot (ITER_LIST_ENUM) at a pair head.
     * 3 and 4 share a prologue and reserve the same single register, because
     * both read the index out of the ObjIter every iteration and write it
     * straight back -- they differ only in where emitForIterPair finds the
     * pair, and so in what elemSample holds: the DICT itself for 3, the
     * sampled TUPLE ELEMENT for 4. 5 shares neither of those: it is a LIST
     * head that happens to bind two slots, so it takes 2's prologue, 2's
     * reserved registers and 2's index write-back, and elemSample holds the
     * sampled list ELEMENT. Nothing to do with the function tier's separate
     * SLOT_ITER shape numbering, where 4 is the dict view and 5 is this
     * snapshot only by coincidence of the next free digit. */
    uint8_t   iterKind;
    Value     elemSample;
    /* The sampled element's class is one of several the list holds, so the
     * loop variable is an instance of no particular class. Set by the driver,
     * which is the only place the whole list is in hand. */
    bool      elemMixed;
    /* The ListStore each list local is backed by, pinned at compile time and
     * re-checked by the entry guard -- the element loads are emitted at one
     * width, so this is as much a commitment as an instance slot's class. The
     * function tier samples nothing and leaves every entry BOXED, which is the
     * storage a list built by compiled code always has. */
    /* Storage of the list an iterKind 2 head walks, from the same sample. */
    uint8_t   elemStg;
    /* Which of those pins the emission is allowed to BELIEVE. Decided once,
     * between the measuring pass and the real one, because the measuring pass
     * is what says where a slot is written and where the body calls out --
     * planHoists settles its own question in the same place for the same
     * reason. False everywhere in the probe, which therefore emits the boxed
     * form; the two passes already differ over hoisting. */
    bool      localStgPin[JIT_MAX_SLOTS + 1];
    bool      elemStgPin;
    /* Per-slot register assignment. Historically one flag gated the whole loop on a budget check that
     * almost nothing passed, so most loops ran fully in memory. Three things fixed it: only NAMED slots take a register; a float slot takes v8..v15 instead of an X register; overflow slots stay in the frame (busiest slots win, weighted by loop nesting) rather than all-or-nothing. */
    uint8_t   slotXReg[JIT_MAX_SLOTS + 1];   /* x19..x28, or 0 for none */
    uint8_t   slotFpReg[JIT_MAX_SLOTS + 1];  /* d8..d15, or 0 for none */
    unsigned  xLocals;
    unsigned  fpLocals;
    uint32_t  slotUse[JIT_MAX_SLOTS + 1];
    /* Same idea for the function tier, but counted in INSTRUCTIONS SAVED, not sites (see noteSlotCost):
     * a float read through the FP bank costs one `ldr d` plus one `fmov d,x` from an X register, so a flat per-use count would wrongly credit an X register for such a slot. Two banks, two ledgers. */
    uint32_t  slotSaveX[JIT_MAX_SLOTS + 1];
    uint32_t  slotSaveFp[JIT_MAX_SLOTS + 1];
    const uint8_t *loopDepth;
    unsigned  loopDepthCount;
    unsigned  fpSaveOffset;
    /* Where a range loop parks the ObjIter, since it holds no register for it -- written once in the prologue, read once per exit stub. */
    unsigned  iterFrameOffset;
    /* Inlining widens the live range of everything the callee reads, so a loop that fit the registers as
     * a call may not fit as an expression; the compile retries with this set when that's what went wrong. */
    bool      noInline;
    bool      inlined;
    /* A map kernel (jaiJitCompileMapKernel): the body wrapped in a loop over
     * gJitMapRun, each return storing its value and taking the next element
     * instead of leaving. `mapKernelHead` is the loop's first instruction and
     * `mapKernelExit` the `b.ge` out of it, patched once the exit exists. */
    bool      mapKernel;
    uint8_t   mapKernelKind;
    int       mapKernelHead;
    int       mapKernelExit;
    /* x(reg) the index, x(reg+1) the bound, x(reg+2) &gJitMapRun, and for
     * a filter kernel (mapKernelKind SLOT_BOOL) x(reg+3) the count kept. */
    unsigned  mapKernelReg;
    /* Inlined callee: its locals are operand-stack entries of the CALLER's frame (slots 1..n are the
     * already-present argument entries); nothing is copied, no frame appears -- but the interpreter has no idea, so every guard inside deoptimises to `inlIp` (the caller's OP_CALL) with the model as of `inlDepth`. */
    bool      inlining;
    unsigned  inlDepth;
    unsigned  inlPinned;
    unsigned  inlValueBase;
    uint32_t  inlIp;
    /* Register holding the ObjClosure being inlined (-1 if none) -- the CALLEE's closure, not the caller's;
     * only meaningful while `inlining`, the only thing that writes it, so a zeroed Emit never reads stale state. */
    int       inlClosureReg;
    int       inlSlot[JIT_MAX_SLOTS + 1];
    /* A local whose kind differs across paths into some point: lives in the frame with its tag, and every
     * read guards. Not exotic -- the compiler reuses one slot for non-overlapping loop induction variables (nbody's advance). */
    bool      dynamicLocal[JIT_MAX_SLOTS + 1];
    bool      needDynamic[JIT_MAX_SLOTS + 1];
    /* A slot holding an instance on one path, null on another: unlike a dynamic local it stays in a register
     * (pointer or zero), tag built at materialisation. Per-slot, since widening every nullable-mentioning parameter cost object_dispatch 2x. */
    bool      nullableLocal[JIT_MAX_SLOTS + 1];
    bool      needNullable[JIT_MAX_SLOTS + 1];
    bool      pendingRange;
    bool      rangeInclusive;
    /* Whether the pending range's low end was an integer literal, and which
     * one. A range this body builds always steps by 1 (jitMakeRangeIter takes
     * no step), so with the start known too the value a nested FOR_ITER_BIND
     * yields is `index + K` -- no ObjRange to reach through at all. */
    bool      rangeStartKnown;
    int64_t   rangeStartVal;
    /* Where the deferred OP_BUILD_RANGE was, so a guard inside the header it
     * folded into can resume at an offset the model still describes. */
    uint32_t  rangeBuildIp;
    unsigned  iterSlot;
    uint32_t  iterExit;
    int       exitStub[JIT_MAX_EXIT];
    uint32_t  exitOffset[8];
    unsigned  exitCount;
    /* A body that reads an upvalue needs the closure itself -- not any slot (a method's slot 0 is the
     * receiver, not the callee) -- so it arrives as one extra argument, in the register just past the locals. */
    bool      usesUpvalues;
    /* Set once the body has written to the heap. A deopt after that is still
     * fine -- it resumes AT an instruction, so the writes before it are not
     * re-run -- which is what makes the retired bail path unnecessary. */
    bool      wroteHeap;
    /* Set by emit() at every `bl`/`blr` the body emits except one announced
     * by `callExempt` just before it, so a body that ends with it false can
     * reach the collector only on its way to raising. See jitLeafCallRoots. */
    bool      mayCollect;
    bool      callExempt;
    /* The instruction being compiled is inside a protected region of the
     * function's static exception table (spec §3.8) -- i.e. inside a `try`.
     *
     * A raise from compiled code unwinds from a frame the interpreter never
     * pushed (function tier) or from the loop head rather than the faulting
     * instruction (OSR tier), so vmThrow consults the wrong offset and the
     * function's OWN handler is skipped. Nothing used to check this because no
     * function containing a `try` could compile at all -- every catch block
     * holds OP_GET_EXC, which had no arm and declined the whole function. The
     * unarmed-opcode deopt below removes that accident, so the rule is now
     * explicit: inside a protected region an overflow resumes at its
     * instruction (branchOnDeoptInstStart) and lets the interpreter raise it,
     * and anything else that can raise -- a call, a list growth -- declines. */
    bool      inProtected;
    /* Every operand-stack entry was in its own register at the top of the
     * instruction being compiled -- nothing deferred, nothing borrowed. See
     * branchOnDeoptInstStart, whose record describes entries the arm may
     * already have popped. */
    bool      instClean;
    /* Baked globals share the defining module's table, so one `keyVersion` guard covers all of them --
     * it changes only when a live entry's address or key could move (new key, rehash, delete, clear). ObjModule::version (used by the function-tier entry check) is neither necessary nor sufficient here. */
    JaiTable *globalsTable;
    uint32_t  globalsKeyVersion;
    /* Same plan, one class's `statics` table (OP_GET_FIELD's SLOT_CLASS arm):
     * a body that reads static fields off two different classes declines the
     * second rather than pretend one table's keyVersion stands for both. */
    JaiTable *staticsTable;
    uint32_t  staticsKeyVersion;
    /* And one imported module's globals, for `module.MEMBER`. Same plan again:
     * one table per body, and a second module declines rather than pretend one
     * keyVersion stands for both.
     *
     * `math.PI` was the single largest refusal left on the jaicv benchmark
     * once the loop tier stopped throwing bodies away -- 4.6% of interpreted
     * work in `min_area_rect` alone, which reads it once. Before this the
     * receiver was a module, OP_GET_FIELD wanted an instance, and the whole
     * function declined at a constant. */
    JaiTable *modTable;
    uint32_t  modKeyVersion;
    bool      callsOut;
    /* Set the moment anything is emitted that can destroy x0..x8 while the
     * body is still running: a call out, or one of the two stubs that call and
     * then branch BACK into the body (list grow, self-call slow path). It is
     * what `scratchValues` below is decided from, and the measuring pass is
     * what observes it. */
    bool      clobbersScratch;
    /* WHERE each of those sites was, in bytecode offsets, so the same question
     * can be asked of one loop instead of the whole body: a nest whose inner
     * loop calls nothing still owns x0..x8 and x13..x17 *inside* that loop,
     * however many times the outer one calls. Recorded by the measuring pass
     * and copied into the real one. Overflowing the array sets `clobberSpill`,
     * which answers "yes, everywhere" -- the whole-body answer, so running out
     * of room costs a hoist and never a wrong one. */
    uint32_t  clobberOff[JIT_MAX_CLOBBER];
    /* The site is an instance allocation of a class with a simple init
     * (emitCallOut's whole path): it may collect, but runs no Jaithon code
     * and so cannot add, remove or rehash a module global. */
    bool      clobberAlloc[JIT_MAX_CLOBBER];
    bool      allocOnlyCall;
    unsigned  clobberCount;
    bool      clobberSpill;
    /* Where the measuring pass emitted a module-globals keyVersion guard. */
    uint32_t  globalOff[JIT_MAX_GLOBAL_SITES];
    unsigned  globalSiteCount;
    bool      globalSiteSpill;
    /* JAITHON_JIT_GLOBAL_GUARD_HOIST: loops whose every globals guard is
     * proved once at the head instead. See planGuardHoists. */
    struct { uint32_t top, end; } guardHoist[JIT_MAX_GUARD_HOIST];
    unsigned  guardHoistCount;
    /* Every scalar module-global read and write the measuring pass emitted:
     * where, which entry, of what kind. Overflow only costs proofs. */
    struct {
        uint32_t  off;
        JaiEntry *slot;
        uint8_t   kind;
        bool      write;
    } globalAcc[JIT_MAX_GLOBAL_ACC];
    unsigned  globalAccCount;
    bool      globalAccSpill;
    /* JAITHON_JIT_GLOBAL_TAG_PROOF: a global whose every access inside a
     * guard-hoisted loop is of one scalar kind has that tag checked once at
     * the head; reads skip their tag check, writes their old-tag check and
     * tag store. See planTagProofs. */
    struct {
        uint32_t  top, end;
        JaiEntry *slot;
        uint8_t   kind;
        /* JAITHON_JIT_GLOBAL_PROMOTE: over a loop that calls nothing, the
         * global's value also lives in this hoist register (0: it does not).
         * Loaded at the head, read as a borrow, and written THROUGH: every
         * store still goes to the entry, so a deopt or an exit finds memory
         * current and nothing is ever written back. */
        uint8_t   reg;
        /* The loop allocates (an allocation-only call, Emit::clobberAlloc):
         * `reg` is one of x13..x17, which the inline allocation never names,
         * and each allocation's slow path reloads it from the entry after
         * its call (emitPromotedReload). */
        bool      allocs;
    } tagProof[JIT_MAX_TAG_PROOF];
    unsigned  tagProofCount;
    /* Every list append the body makes, when the grow stub keeps the
     * registers (jitGrowKeeps): such an append is no longer a clobber, so
     * regionCalls stops seeing it -- but it still moves ONE list's `items`
     * and `count`, and a header hoisted over it must not be that list. So the
     * measuring pass records, per append, the local the target was read out
     * of: a slot, JIT_PUSH_UNKNOWN for a target with no local behind it (a
     * field, a subscript, a call's result), or JIT_PUSH_FRESH for a
     * comprehension's accumulator, which no local can name while its loop
     * runs. planHoists asks this before hoisting anything over an append.
     * Overflow sets `pushSpill`, which reads as an unknown target everywhere. */
    uint32_t  pushOff[JIT_MAX_PUSHREC];
    int16_t   pushSlot[JIT_MAX_PUSHREC];
    unsigned  pushCount;
    bool      pushSpill;
    /* Every OP_ELEM_KIND that may stamp an unboxed storage onto an empty list.
     * It is the one thing compiled code does that changes a list's `stg`
     * without calling out, and with appends no longer counting as calls a
     * loop could otherwise pin a slot's storage over one -- `var b: list[int]
     * = a` re-stamping the empty list `a` pinned BOXED, and the append that
     * follows storing at the wrong width. A region holding one pins nothing. */
    uint32_t  stampOff[JIT_MAX_PUSHREC];
    unsigned  stampCount;
    bool      stampSpill;
    /* The deepest the operand stack ever was at one of those sites. Every entry
     * live when a helper runs is below it, so every entry AT or ABOVE it is
     * provably never live across a call -- which is the whole condition for
     * putting one in a caller-saved register. Unlike a region, this is an
     * index, so where an entry lives stays a function of its index alone and
     * every join, deopt record and stub keeps agreeing about it for free. */
    unsigned  clobberDepth;
    /* The operand stack lives in x0..x8 rather than above the locals in the
     * callee-saved bank. Sound exactly when nothing can clobber a caller-saved
     * register between a push and its use, i.e. `!clobbersScratch` and the
     * whole stack -- an inlined body's entries included, which is what
     * maxValueAll counts -- fits the nine. Worth having because
     * the two banks were competing for the same ten registers: a stencil whose
     * expression is seven deep left NOTHING for its four row pointers and its
     * index, and reloaded all five from the frame every iteration. */
    bool      scratchValues;
    /* The same idea one granularity down, for a body that DOES call. Entries
     * below `splitAt` stay in the callee-saved bank; entries at or above it
     * live in x0..x8. `splitAt` is the deepest the operand stack ever is at a
     * clobber site (Emit::clobberDepth), so an entry at or above it is one no
     * helper can ever be running underneath -- which is the whole soundness
     * condition, stated about an entry's live range rather than about the
     * body. Zero means no split.
     *
     * A split INDEX rather than a region is what keeps this cheap: where an
     * entry lives stays a function of its index alone, so joins, deopt records
     * and stubs all keep agreeing about it without being told anything. The
     * price is that the operand stack is no longer one run of registers, and
     * every site that used to add an index to a base has to say `valueBankReg`
     * instead. */
    unsigned  splitAt;
    /* probe.clobbersScratch, carried into the real pass. `no call anywhere in
     * this body` is a stronger statement than `the values may live in x0..x8`
     * -- scratchValues also wants the stack to fit nine -- and the hoist below
     * needs the stronger one. */
    bool      bodyCalls;
    /* Where the measuring pass saw each slot written, and where it saw each one
     * used as the base of a subscript. Bounds rather than a set: a loop is a
     * contiguous range of offsets, so "written inside this loop" is a range
     * overlap, and widening a range can only lose a hoist, never make a wrong
     * one. lo > hi means "never". */
    uint32_t  slotWriteLo[JIT_MAX_SLOTS + 1];
    uint32_t  slotWriteHi[JIT_MAX_SLOTS + 1];
    uint32_t  slotIndexLo[JIT_MAX_SLOTS + 1];
    uint32_t  slotIndexHi[JIT_MAX_SLOTS + 1];
    /* The same bounds for the subscripts that STORE into the slot's list --
     * the ones a hoist could give a version register. */
    uint32_t  slotStoreLo[JIT_MAX_SLOTS + 1];
    uint32_t  slotStoreHi[JIT_MAX_SLOTS + 1];
    unsigned  slotIndexUse[JIT_MAX_SLOTS + 1];
    /* Where the measuring pass saw each slot read as one side of a string
     * identity compare -- the arm that guards "a string, and interned" on
     * each side. Same bounds-not-a-set form as slotIndexLo/Hi. */
    uint32_t  slotEqLo[JIT_MAX_SLOTS + 1];
    uint32_t  slotEqHi[JIT_MAX_SLOTS + 1];
    unsigned  slotEqUse[JIT_MAX_SLOTS + 1];
    /* Loop-invariant list headers. See planHoists. */
    struct {
        uint32_t top, end;
        uint8_t  slot, itemsReg, countReg;
        /* The counted-range head of the loop this hoist covers, when it has
         * one. Per hoist rather than per form because the loop that matters is
         * often INNER: a stencil's outer `for i` assigns the row locals, so
         * nothing hoists there, while the inner `for j` hoists all four and is
         * where every subscript actually happens. */
        bool     rangeOk;
        uint16_t rVar, rCur, rEnd;
        /* A STRING's header rather than a list's: itemsReg holds `chars` and
         * countReg `length`, and the head has already proved the local is a
         * string whose every scalar is one byte. See planHoists. */
        bool     str;
        /* Every subscript of the slot lies inside this loop, so the slot's
         * span is this loop's and the head may prove its bounds. */
        bool     inside;
        /* The locals the loop appends to. Not this slot (planHoists refused
         * that), but possibly the same LIST under another name, so the hoist
         * proves the pointers differ before the loop runs. */
        uint8_t  aliasCount;
        uint8_t  aliasSlot[JIT_MAX_HOIST_ALIAS];
        /* The storage this hoist proves at the head, so every access inside
         * the loop is emitted at it with no test (see jitHoistPinOn). */
        bool     stgPin;
        uint8_t  stg;
        /* Whether countReg holds the count. A lean hoist (JAITHON_JIT_HOIST_LEAN)
         * keeps only `items`: every subscript the head's guard covers needs no
         * count, and one it does not cover loads its own header. */
        bool     hasCount;
        /* The version the list's stores in [top, end) write, already bumped:
         * loaded once where the header is, so a store is one `str` instead of
         * a load-add-store whose load waits on the previous iteration's store.
         * Sound because the region is call-free -- no iterator can be made in
         * it, so every snapshot was taken before the load, and any store moves
         * the version past all of them, which is all an iterator asks. */
        bool     hasVer;
        uint8_t  verReg;
    } hoist[JIT_MAX_HOIST];
    unsigned  hoistCount;
    /* Loop-invariant FACTS about a string local, proved once at a loop head
     * and spending no register: that it is a string whose scalars are all one
     * byte (`ascii`, for `s[i]`), or an interned string (`interned`, for the
     * identity compare). Unlike a header these survive a call -- a string
     * never changes, the collector never moves it, interning is never undone,
     * and the local is one the loop does not write and nothing else can. See
     * planStrFacts. */
    struct {
        uint32_t top, end;
        uint8_t  slot;
        bool     ascii, interned;
    } strFact[JIT_MAX_STR_FACTS];
    unsigned  strFactCount;
    /* Set by an iterate arm that found no element to sample and emitted
     * nothing, asking the walk to interpret from that instruction rather
     * than decline the body. Function tier only; see jitIterSoft. */
    bool      iterUnarmed;
    /* The push whose list's count and version live in registers for a loop
     * (JAITHON_JIT_PUSH_REG): loaded where the headers are, written back to
     * the list after every push -- the stores stay, the loads that chained
     * each push to the previous one through memory go. Planned only over a
     * loop whose one push is a keeping grow site (jitGrowKeeps), so the stub
     * puts the two registers back. */
    struct {
        uint32_t top, end;
        uint8_t  slot, countReg, verReg;
    } pushHoist[2];
    unsigned  pushHoistCount;
    /* A for-in over a list whose iterator this body built keeps the
     * iterator's index in a register for the loop (JAITHON_JIT_ITER_IDX_REG):
     * loaded where the headers are, stored back after every step, never
     * loaded again -- the store keeps the iterator current for a deopt, and
     * the load it replaces was the step's dependency on the step before.
     * `live` says the load was emitted: only over a list iterator. */
    struct {
        uint32_t top, end;
        uint8_t  reg;
        bool     live;
    } iterHoist[2];
    unsigned  iterHoistCount;
    /* Indirect call sites where the measuring pass inlined a closure read
     * straight out of a local: the call's offset, the local, and the sample
     * closure the inline was made against. Overflow only costs hoists. */
    struct {
        uint32_t off;
        uint8_t  slot;
        ObjClosure *sample;
    } closSite[JIT_MAX_CLOS_SITES];
    unsigned  closSiteCount;
    /* JAITHON_JIT_CLOSURE_HOIST: over a loop that calls nothing and never
     * writes the local, an inlined closure's function guard is proved once
     * at the loop head, and the scalar upvalues its body reads are loaded
     * there into registers. A closure's `fn` never changes, and with no call
     * and no OP_SET_UPVALUE in compiled code nothing can write the cell while
     * the loop runs. See planClosureHoists. */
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
    /* 1 + the closure hoist covering the call being inlined, 0 for none;
     * read by emitGetUpvalue while `inlining`. */
    unsigned  inlClosHoist;
    /* The caller stores an inlined call's result straight into a local (the
     * next instruction is OP_SET_LOCAL or OP_BIND, and nothing branches to
     * it), so the result may stay a borrow of the inlined bank's register
     * for that one instruction instead of being copied into the caller's. */
    bool      inlBorrowResult;
    /* The function tier's walk starts here instead of at offset 0: the code
     * before it is an early-return arm already compiled ahead of the frame
     * (emitEarlyReturnArm), whose test the entry has therefore passed. */
    uint32_t  walkFrom;
    /* The body being inlined ends by constructing an instance, which calls
     * out to allocate: its entries continue the caller's callee-saved bank
     * (and count towards its save set) instead of taking x0..x8, which the
     * allocator's slow path destroys. See inlinableBody. */
    bool      inlShared;
    /* The body being inlined has branches and loops (inlineLoopCall): its
     * locals are renumbered into slots of the caller's own frame above
     * fn->maxSlots ("homes", from inlHomeLo up), walked by the ordinary local
     * arms, and every `return` moves its result to one entry and branches to
     * the inline's exit. A guard still resumes at the caller's OP_CALL with
     * the callee and its arguments on the stack, so the homes are dead there:
     * the deopt stubs skip them and no root fill names them. */
    bool      inlHomes;
    unsigned  inlHomeLo;      /* first home slot, the caller's maxSlots */
    unsigned  inlHomeNext;    /* next free home slot in this pass, 0 = lo */
    unsigned  inlLoopCount;   /* loop-bearing inlines in this pass */
    unsigned  inlBranchCount; /* branch-only inlines in this pass */
    /* A list parameter of a loop-bearing inline whose storage was checked
     * once at the inline's entry (JAITHON_JIT_INLINE_STG_PIN): the body
     * stores nothing and calls nothing, so no element access inside it can
     * meet another storage, and each one skips its own dispatch. */
    bool      homeStgPin[JIT_MAX_SLOTS + 1];
    uint8_t   homeStg[JIT_MAX_SLOTS + 1];
    uint32_t  inlExitOff;     /* the callee's chunk count: the exit target */
    unsigned  inlRetVi;       /* value index every return leaves its result at */
    bool      inlRetSet;
    SlotKind  inlRetKind;
    uint32_t  inlRetShape;
    ObjClass *inlRetClass;
    /* Sunk locals (jit_sink.c): sinkOf[slot] is a sink's index + 1. Each
     * sink keeps its fields at frame offset homeOff + 8 * field slot, and
     * whether the local holds one of them yet at homeOff + 8 * nfields. */
    uint8_t   sinkOf[JIT_MAX_SLOTS + 1];
    unsigned  sinkCount;
    struct {
        ObjClass *cls;
        unsigned  local;
        unsigned  nfields;
        SlotKind  kind[JIT_SINK_FIELDS];
        uint16_t  argSlot[JIT_SINK_FIELDS];
        unsigned  homeOff;
        /* Read in the loop before it is bound: the object the loop is
         * entered with is unpacked into the homes at entry, and stays the
         * local's value until the first bind. */
        bool      entryLive;
        /* A float field's home in v8..v15 (beside the float locals, saved
         * and restored with them), or 0 for its frame slot. */
        uint8_t   fpHome[JIT_SINK_FIELDS];
    } sink[JIT_MAX_SINK];
    /* Inside an inlined body: the caller binds its result straight into this
     * sunk local (+ 1), so the construction it ends with is sunk too. */
    unsigned  inlSinkBind;
    /* Per operand-stack entry: the sink an SLOT_VREF entry names, + 1. */
    uint8_t   stackSunk[JIT_MAX_STACK];
    uint8_t   hoistPool[JIT_FREE_COUNT + JIT_SCRATCH_BANK_COUNT];
    unsigned  hoistPoolCount;
    unsigned  hoistTaken;
    /* How many entries the scratch bank may still hold once the hoists have
     * taken theirs off the top. The probe said the body never goes deeper, but
     * "said" is not "cannot": lowering the room here is what turns a walk that
     * disagreed with the probe into a decline instead of a value read out of a
     * register a hoisted header owns. */
    unsigned  scratchRoom;
    const char *whyNot;
    /* Somewhere to build a reason that names a number. `whyNot` is otherwise
     * always a literal, and "a local was given two different kinds" without
     * saying which one left the reader to guess -- a poor trade for ninety
     * bytes that live exactly as long as the emitter does. */
    char        whyBuf[96];
    /* WHICH of an arm's unnamed refusals fired, and on what value.
     *
     * `whyNot` is a decision: an arm that names one has told the reader
     * something durable. Several arms instead return false from a dozen places
     * without naming any of them, and `JAI_JIT_WHY` then prints the bare
     * opcode -- so one census row like "OP_GET_FIELD_LOCAL 129" is a merge of
     * eleven unrelated causes wearing one label, and the fixes they want are
     * nothing alike. This is that missing half: printed only when `whyNot` is
     * NULL, never read by control flow, and cleared at the top of every
     * instruction so a note cannot outlive the arm that wrote it.
     *
     * Inert by construction and checked as such: with it set at every site
     * below, the decline TOTAL is unchanged run for run. */
    char        whySub[80];
    uint8_t     lastOp;
    unsigned  descOffset;
    int       exceptionExit;
    bool      overflowUsed[3];
    int       overflowStub[3];

    /* One per guard: the bytecode offset to resume at, and a snapshot of the
     * compile-time model there. The stub that writes them is emitted after the
     * body, so the hot path keeps a single not-taken branch. */
    struct {
        uint32_t ip;
        unsigned depth;
        unsigned valueDepth;
        SlotKind kinds[JIT_MAX_STACK + 1];
        ObjClass *classes[JIT_MAX_STACK + 1];
        uint8_t  sunk[JIT_MAX_STACK + 1];
        /* The topmost entry is the result of a call that already happened, so
         * it lives in the descriptor rather than a register. */
        bool     lastFromDesc;
        uint32_t fpLive;
        /* Live entries that are still a borrow of a local's d home, and
         * which home: the stub writes those out of the home, since nothing
         * was ever written to their own bank register (jitBorrowGuardsOn). */
        uint32_t fpBorrow;
        uint8_t  fpBorrowReg[32];
        int      stub;
    } deopt[JIT_MAX_DEOPT];
    unsigned  deoptCount;
    /* Self-call cold path, emitted with the stubs, not inline: the fast path is three instructions plus a
     * not-taken branch; interleaving thirty instructions of cold code between recursive call sites cost fib_recursive 25% (measured, same code, two layouts). */
    struct {
        int      returnTo;
        int      stub;
        unsigned roots;      /* the descriptor is on the frame chain when >0 */
        unsigned deoptBail;  /* record for verdict 1: re-execute the call */
        unsigned deoptKind;  /* record for a result of an unexpected kind */
        unsigned tag;
        unsigned resultReg;
        /* Closure to finish on verdict 4: NULL means this one (a self-call knows its own); a direct call to
         * another compiled function that writes names it here instead. */
        ObjClosure *callee;
        /* An indirect call (`f(x)` on a local) knows its callee's ObjFunction
         * but not which closure over it, so the closure to finish is read
         * from the register the call took it from -- callee-saved, so the
         * `blr` left it there. False (zeroed) for every other site. */
        bool     calleeFromReg;
        unsigned calleeReg;
        /* Continuation's required object type/shape, when the fast path's kind says more than "a heap object":
         * VAL_OBJ covers every heap object, and reading `klass` off an ObjString answers wrongly rather than faulting (the list-element-head bug) -- so the type is checked first. */
        int      retType;
        uint32_t retShape;
    } selfSlow[JIT_MAX_SELF_SLOW];
    unsigned  selfSlowCount;
    /* Out-of-line list-grow path (like the self-call cold half, to keep the store's 9 instructions and a
     * realloc call from sitting in the loop). Before this existed, list-full was a full deopt -- handing the WHOLE rest of the function to the interpreter -- which made compiled list-building bodies nearly worthless (merge in sort_merge deopted on every single push, 62434 times for 62500 items). */
    struct {
        int      returnTo;
        int      stub;
        unsigned listReg;
        unsigned valReg;
        unsigned tag;
        unsigned countReg;
        /* The stub saves and restores every caller-saved register the body
         * can hold a value in, so the append is not a clobber (see
         * jitGrowKeeps). Decided per site, at the site, so the stub can never
         * disagree with what the walk assumed. */
        bool     keeps;
        /* The site dispatches on storage after the grow, so jitListGrow may
         * unbox an untyped list it grows past JAI_LIST_SHAPE_AT. Cleared by
         * emitGrowStubs when the body also appends an object to the same
         * local (see jitShapeSiblingsOn). */
        bool     shape;
        /* The local appended to, or JIT_PUSH_UNKNOWN (also for an inlined
         * body, whose slots are the callee's). */
        int16_t  target;
    } grow[JIT_MAX_GROW];
    unsigned  growCount;
    /* One instruction a rare branch takes out of line and comes straight
     * back from (see emitColdFixup), so the common path falls through. */
    struct {
        int      stub;
        int      returnTo;
        uint32_t insn;
        /* 0: `insn` and back. 1: a bounds check's negative-index arm (see
         * emitBoundsNormalise): add the count, re-check, deopt to record
         * `deoptK` or come back. */
        uint8_t  kind;
        uint8_t  rOut, rCount;
        bool     countW;
        int      deoptK;
        /* kind 2: an element read's BOXED arm (see OP_GET_INDEX): the items
         * register and the tag the element must carry. */
        uint8_t  rItems;
        uint32_t tag;
    } cold[JIT_MAX_COLD];
    unsigned  coldCount;
    uint32_t  curOffset;
    uint32_t  chainSkip[JIT_MAX_CHAIN];
    unsigned  chainSkipCount;
    /* Model as it stood at the start of `curOffset`, before that instruction's own pushes -- a guard fires
     * mid-instruction and the interpreter resumes at its start, so this is what's live there (see deoptSite). */
    unsigned  instDepth;
    unsigned  instValueDepth;
    bool      hasSelfCall;
    unsigned  locals;
    unsigned  frameBytes;
    unsigned  savedCount;

    int       limitLiteral;
    int       bailBlock;

    /* 64-bit constants loaded from a pool after the code (emitConst64), and
     * every `ldr` that names one. Only a tier that lays the pool out
     * (emitLiteralPool) sets `litPool`; without it every constant is
     * materialised with movz/movk as before. */
    bool      litPool;
    unsigned  litCount;
    uint64_t  litVal[JIT_MAX_LITS];
    unsigned  litUseCount;
    int       litUseInst[JIT_MAX_LIT_USES];
    uint8_t   litUseIdx[JIT_MAX_LIT_USES];

    SlotKind  returnKind;
    uint32_t  returnShape;
    bool      sawReturn;
    /* Set for the real pass when the measuring pass merged the return kinds
     * to SLOT_DYNAMIC: every return site then leaves its own Value tag in
     * x1 (emitReturnLeave) instead of the bare zero verdict. Decided before
     * the first return is emitted, because a site cannot be re-tagged after
     * the fact and the x1 convention must be one thing for the whole body. */
    bool      dynamicReturn;
    /* The walk declined on a callee that has never returned while the
     * interpreter watched -- `obsReturnKind == JAI_FB_NONE` and no compiled
     * form. jaiJitEnter does not charge such a decline to the attempt budget;
     * see JAI_JIT_COLD_RETRIES. */
    bool      coldCallee;

    bool      failed;

    /* Value entries whose payload is in v(16 + index) rather than in their X
     * register. See JIT_FP_BANK. */
    uint32_t  fpLive;
    bool      fpOff;
    /* Offsets this walk carried an FP-resident value INTO: a branch landing on one would arrive with the
     * value only in X, so the compile declines and retries with fpOff. Safety net, not a real path -- straight-line float expressions are never branch targets; JAI_JIT_WHY reports it when it fires. */
    uint32_t  fpCarry[JIT_MAX_CARRY];
    unsigned  fpCarryCount;
    /* Offsets of an OP_BIND whose local's d register was written EARLY by the float operator just above it,
     * so the bind itself emits nothing -- nothing may branch here, since an arriving path skipped the operator. Checked against fixups at the end of the walk, since a back-edge isn't in the list yet mid-walk (same reason as fpCarry). */
    uint32_t  homeEarly[JIT_MAX_HOME_EARLY];
    unsigned  homeEarlyCount;
    /* Value entries that are a plain read of a float local, held in that LOCAL's own d register instead of
     * copied into the bank (`x * x` becomes one multiply instead of two fmovs + a multiply). Read-only borrow: only localOut/localOutFp ever write a local's d home, and both release the borrow first. Cleared on push/pop/claim/before any deopt record. */
    uint32_t  fpBorrow;
    uint8_t   fpBorrowReg[32];

    /* Two deferred-materialisation flavors, one mechanism: kPend is an int literal (OP_INT/OP_CONST) left
     * unmaterialised so a consumer can fold it as an imm12 (`n - 1` becomes just `subs`); xBorrow is a plain read of a register-resident local held in THAT register (X-twin of fpBorrow, `fib(n-1)` loses its `mov`). Both settle at the TOP of the next instruction (the one point unconditionally on the executed path -- a guard is not) unless whitelisted by deferSurvives. Nothing deferred may reach a deopt record: deoptRecordAt/branchOnDeopt assert it, so a wrong whitelist entry costs a decline, not a wrong answer. */
    uint32_t  kPend;
    int64_t   kPendVal[32];
    /* Which entries are known to BE a given integer literal, whether or not
     * they were materialised. kPend answers "may I fold this into the next
     * instruction" and is gone the moment the literal reaches a register;
     * this answers "what is this value", which stays true afterwards. Set
     * where a literal is pushed, cleared with every other per-entry mask on
     * push and pop, so it cannot outlive the entry it describes. */
    uint32_t  kKnown;
    int64_t   kKnownVal[32];
    /* Entries that are the float literal 2.0, pushed by OP_CONST. `2.0 * x`
     * is then `x + x` -- bit for bit the same double for every x, NaN, the
     * infinities and -0.0 included, and an add is a cycle shorter than a
     * multiply on a dependency chain. See JAITHON_JIT_FTWO. */
    uint32_t  fTwo;
    uint32_t  xBorrow;
    uint8_t   xBorrowReg[32];
    /* Dynamic locals (slots 0..63) whose tag -- and class, for an instance --
     * this edge has already guarded since the slot was last written: a second
     * read of the same value along the same straight line needs no second
     * guard. Retired exactly where a field-kind memo is (a join, a call out, a
     * write of the slot). See JAITHON_JIT_DYN_MEMO. */
    uint64_t  dynGuarded;
    /* Entries that are an X-side copy of a float LOCAL, taken by OP_GET_LOCAL when no float consumer was
     * in reach (`sum += f(i) * v[j]` pushes `sum` before the call). While no local has been written and no
     * join crossed since the read (localEpoch unchanged), the local's own d home still holds exactly those
     * bits, so the float operator that finally consumes the entry reads the home instead of moving the copy
     * back across register files -- which is what took the loop-carried `fmov d,x; fadd; fmov x,d` off the
     * accumulator's chain. See fpOperandReread and JAITHON_JIT_FP_REREAD. Cleared with every other
     * per-entry mask on push and pop, and by fpClaim and the in-place rewrites. */
    uint32_t  fpSrc;
    uint8_t   fpSrcSlot[32];
    uint32_t  fpSrcEpoch[32];
    uint32_t  localEpoch;
    /* Which entries are known to be a LOCAL plus a constant, and which local
     * and what constant. Not a value like kKnown -- a shape. It exists so a
     * subscript can say "this index is the loop counter, minus one" and have
     * its bounds check hoisted to the loop head, where one compare covers
     * every iteration instead of two instructions per element.
     *
     * Only int-kinded entries carry it, and only while the arithmetic stays
     * exact: an add or subtract that could overflow drops the shape rather
     * than describing a value the loop head's guard would not cover. Cleared
     * with every other per-entry mask on push and pop. */
    /* Where each admitted PIC arm jumps to reach the merge. One per way, and
     * the caller patches them all once the descriptor path it emits after the
     * chain is behind it. */
    int       picExits[JAI_IC_WAYS];
    unsigned  picExitCount;

    uint32_t  idxKnown;
    uint8_t   idxBase[32];
    int32_t   idxOff[32];
    /* The span of offsets each list slot is subscripted at, over the sites
     * whose index turned out to be the loop counter plus a constant. The
     * measuring pass fills it; the real pass turns it into ONE compare at the
     * loop head and lets those sites skip their own. A slot with no shaped
     * site keeps `spanLo > spanHi`, which is how "nothing to hoist" reads. */
    int32_t   spanLo[JIT_MAX_SLOTS + 1];
    int32_t   spanHi[JIT_MAX_SLOTS + 1];
    bool      spanOk[JIT_MAX_SLOTS + 1];
    /* Which loop variable the span is measured against. Two loops subscripting
     * the same list off different variables cannot share one span, so the
     * second one seen turns the slot off rather than widening it. */
    uint8_t   spanBase[JIT_MAX_SLOTS + 1];
    bool      spanSeen[JIT_MAX_SLOTS + 1];
    /* The OSR loop is a counted range whose head is OP_FOR_RANGE_BIND, and
     * these are its three slots: the variable the body reads, the counter, and
     * the end. The last two are fresh temporaries the emitter hands out per
     * loop and nothing else writes -- see the arm for OP_FOR_RANGE_BIND --
     * which is what makes the end a loop invariant a single compare can use.
     * Decoded once at setup because the guard is emitted ABOVE the head, before
     * the walk reaches the instruction that would otherwise name them. */
    bool      rangeHead;
    uint16_t  rangeVar, rangeCur, rangeEnd;
    /* Offsets this walk carried a deferred entry into (same reason as fpCarry): a BACKWARD branch there
     * would arrive with the value in-register while the instruction reads the borrow. Forward branches are caught during the walk; this catches the rest. */
    uint32_t  deferCarry[JIT_MAX_CARRY];
    unsigned  deferCarryCount;
} Emit;

/* Registers the operand stack starts after: none of them, once locals live in
 * the frame. */
/* x19 carries the slots pointer in OSR mode, so the operand stack starts one
 * register later. */
#define JIT_SLOTS_REG (JIT_FIRST_SAVED)
#define JIT_IDX_REG   (JIT_FIRST_SAVED + 1u)
#define JIT_LIM_REG   (JIT_FIRST_SAVED + 2u)
/* The ObjList a list head is walking. A range head has no use for a third register (see osrReserved),
 * so this is numbered after the two a range keeps, and a range's locals begin where it would have been. */
#define JIT_START_REG (JIT_FIRST_SAVED + 3u)
#define JIT_ITER_REG  (JIT_FIRST_SAVED + 4u)
/* The ObjIter a dict-items head is walking, and the ONLY register that head
 * reserves: it keeps no index and no limit, because the step reads both out of
 * the iterator and writes the index straight back, so nothing has to be
 * unwound at an exit. Numbered second so a dict head's locals start where a
 * range head's index would have been -- see osrReserved. */
#define JIT_PAIR_ITER_REG (JIT_FIRST_SAVED + 1u)

/* Counts from the bottom of the operand stack, not the top (unlike pushReg). An inlined body gets its
 * own bank (x0..x8, minus the emitter's x9..x12 scratches) whenever the caller's stack is NOT already
 * there: it can't call anything, so every caller-saved register is free and costs the caller nothing -- `evalA` inlined into spectral's inner loop needs eight live values where the OSR form had only six left, so without this it wouldn't fit. When the caller IS on that bank the two share one numbering instead; see inlineOwnBank. */
#define JIT_INL_BANK   0u    /* x0..x8, all caller-saved */
#define JIT_INL_COUNT  JIT_SCRATCH_BANK_COUNT

/* v16.. for the ordinary bank, v2..v7 for an inlined body -- caller-saved, and
 * far enough from v16+JIT_MAX_SAVED, which the local-add path uses as a temp. */
#define JIT_INL_FP_BANK 2u

/* How an element access should be emitted.
 *
 * `stg` is the storage the first arm is emitted at. When `dynamic` is set a
 * second arm at `alt` follows it, with a runtime test on ObjList::stg picking
 * between the two -- see listDispatchBegin. */
typedef struct {
    uint8_t stg;
    uint8_t alt;
    bool    dynamic;
} ListAccess;

typedef enum { DISCARD_NO, DISCARD_POP, DISCARD_POP_RETURN } DiscardKind;

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_EMIT_INTERNAL_H */
