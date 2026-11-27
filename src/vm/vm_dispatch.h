#ifndef JAI_VM_DISPATCH_H
#define JAI_VM_DISPATCH_H

#if JAI_COMPUTED_GOTO
#  define VM_CASE(name)  L_##name
#  ifdef JAI_OPCODE_STATS
#    define VM_NEXT()      do { DISPATCH_TRACE(); instStart = ip;                \
                                jaiOpCounts[*ip]++;                              \
                                jaiOpPairs[jaiPrevOp][*ip]++;                    \
                                jaiPrevOp = *ip;                                 \
                                goto *jaiDispatchTable[*ip++]; } while (0)
#  else
#    define VM_NEXT()      do { DISPATCH_TRACE(); instStart = ip;                \
                              goto *jaiDispatchTable[*ip++]; } while (0)
#  endif
/* Clang emits exactly ONE indirect branch per function for computed goto --
 * CodeGenFunction caches a single indirect-goto block and every `goto *p`
 * branches to it -- so all 132 opcodes share one entry in the branch-target
 * predictor no matter how this is written. VM_NEXT_HINT names the successor
 * the census says is overwhelmingly likely and reaches it by a direct branch,
 * which the predictor keys on its own address. A wrong guess costs one
 * compare and falls through to the shared branch, so the only hints worth
 * taking are the lopsided ones: a 50/50 hint replaces a predictable indirect
 * branch with an unpredictable direct one. */
#  ifdef JAI_OPCODE_STATS
/* Counted on both arms, and before the compare, so a hinted dispatch is not
 * invisible to the census. It used to be: the five hint sites cover OP_LOOP,
 * OP_INC_LOCAL and OP_BIND, and loop_sum's OP_LOOP -- 14.28% of that run --
 * reported as zero. sum(jaiOpCounts) == vm.instructionCount is the invariant
 * that says no dispatch path is missing, and scripts/opstats_check.sh is what
 * asserts it. */
#    define VM_NEXT_HINT(nextOp)                                               \
        do { DISPATCH_TRACE(); instStart = ip;                                 \
             jaiOpCounts[*ip]++;                                               \
             jaiOpPairs[jaiPrevOp][*ip]++;                                     \
             jaiPrevOp = *ip;                                                  \
             if (JAI_LIKELY(*ip == (nextOp))) { ip++; goto L_##nextOp; }       \
             goto *jaiDispatchTable[*ip++]; } while (0)
#  else
#    define VM_NEXT_HINT(nextOp)                                               \
        do { DISPATCH_TRACE(); instStart = ip;                                 \
             if (JAI_LIKELY(*ip == (nextOp))) { ip++; goto L_##nextOp; }       \
             goto *jaiDispatchTable[*ip++]; } while (0)
#  endif
/* The trailing `;` lets the case labels that follow live in a plain block;
 * labels have function scope, so the nesting costs nothing. */
#  define VM_DISPATCH()  VM_NEXT();
#else
#  define VM_CASE(name)  case name
#  define VM_NEXT()      goto vmDispatch
#  define VM_NEXT_HINT(nextOp)  ((void)(nextOp), VM_NEXT())
#  define VM_DISPATCH()  vmDispatch:                                           \
                         DISPATCH_TRACE();                                     \
                         instStart = ip;                                       \
                         switch ((OpCode)*ip++)
#endif

/* Hot state lives in locals; these two macros are the only bridge back to the
 * VM struct. Anything that can allocate, call, or throw must be bracketed by
 * them — the collector reads vm.stackTop, and a stale one frees live values. */
#define SAVE_STATE()                                                           \
    do {                                                                       \
        frame->ip = ip;                                                        \
        vm.stackTop = stackTop;                                                \
    } while (0)

/* After a call that completed without pushing a frame, the frame, its ip, its
 * slots and its constants are all exactly as they were -- the frame array and
 * the value stack are both fixed-capacity, so neither can have moved. Only the
 * stack top changed. LOAD_STATE's six loads, one of them a three-deep chase to
 * the constant pool, buy nothing there, and every native call was paying
 * them. instStart needs no restoring because VM_NEXT sets it. */
#define LOAD_STACK_ONLY()  (stackTop = vm.stackTop)

#define LOAD_STATE()                                                           \
    do {                                                                       \
        frame = &vm.frames[vm.frameCount - 1];                                 \
        ip = frame->ip;                                                        \
        instStart = ip;                                                        \
        stackTop = vm.stackTop;                                                \
        slots = frame->slots;                                                  \
        constants = frame->closure->fn->chunk.constants.data;                  \
    } while (0)

#define READ_BYTE()  (*ip++)
#define READ_I8()    ((int8_t)*ip++)
#define READ_U16()   (ip += 2, jaiReadU16(ip - 2))
#define READ_U24()   (ip += 3, jaiReadU24(ip - 3))
#define READ_I16()   (ip += 2, jaiReadI16(ip - 2))
#define READ_CONST() (constants[READ_U24()])

#define PUSH(v)  (*stackTop++ = (v))
#define POP()    (*(--stackTop))
#define PEEK(d)  (stackTop[-1 - (d)])
#define DROP(n)  (stackTop -= (n))

/* Raise and unwind. The state must be current: the unwinder inspects the
 * frame's ip to find the protected region the fault occurred in. */
#define THROW(...)                                                             \
    do {                                                                       \
        SAVE_STATE();                                                          \
        (void)jaiThrow(__VA_ARGS__);                                           \
        goto vmThrow;                                                          \
    } while (0)

#define DISPATCH_TRACE()                                                       \
    do {                                                                       \
        if (JAI_UNLIKELY(countInsts)) {                                        \
            vm.instructionCount++;                                             \
            if (JAI_UNLIKELY(vm.attributeInstructions)) {                      \
                attributeInstruction(frame);                                   \
            }                                                                  \
            if (vm.debugTrace) {                                               \
                vm.stackTop = stackTop;                                        \
                traceInstruction(frame, ip);                                   \
            }                                                                  \
        }                                                                      \
    } while (0)

/* Both binary helpers share this shape: pop two, push one, with the slow path
 * free to re-enter the VM through a dunder method. */
#define BINARY(fn, opcode)                                                     \
    do {                                                                       \
        SAVE_STATE();                                                          \
        Value _result;                                                         \
        if (!fn((opcode), stackTop[-2], stackTop[-1], &_result)) goto vmThrow;  \
        LOAD_STATE();                                                          \
        stackTop -= 2;                                                         \
        PUSH(_result);                                                         \
        VM_NEXT();                                                             \
    } while (0)

/* Ordered comparison of two same-typed numbers, decided in the dispatch arm.
 * The generic path calls jaiValueCompare, which was 7.2% of loop_sum's whole
 * run just to answer `int < int`. Falls through to BINARY on anything else.
 * NaN is deliberately excluded: an unordered pair is a TypeError here (spec
 * §3.3), not a false, and compareDoubles is the one that reports it. */
#define CMP_FAST(cop)                                                          \
    do {                                                                       \
        Value _b = stackTop[-1], _a = stackTop[-2];                            \
        if (JAI_LIKELY(IS_INT(_a) && IS_INT(_b))) {                            \
            bool _r = AS_INT(_a) cop AS_INT(_b);                               \
            DROP(1);                                                           \
            stackTop[-1] = BOOL_VAL(_r);                                       \
            VM_NEXT();                                                         \
        }                                                                      \
        if (IS_FLOAT(_a) && IS_FLOAT(_b)) {                                    \
            double _x = AS_FLOAT(_a), _y = AS_FLOAT(_b);                       \
            if (JAI_LIKELY(!isnan(_x) && !isnan(_y))) {                        \
                bool _r = _x cop _y;                                           \
                DROP(1);                                                       \
                stackTop[-1] = BOOL_VAL(_r);                                   \
                VM_NEXT();                                                     \
            }                                                                  \
        }                                                                      \
        if (IS_NUMBER(_a) && IS_NUMBER(_b)) {                                  \
            double _x = IS_INT(_a) ? (double)AS_INT(_a) : AS_FLOAT(_a);        \
            double _y = IS_INT(_b) ? (double)AS_INT(_b) : AS_FLOAT(_b);        \
            if (!isnan(_x) && !isnan(_y) &&                                    \
                (!IS_INT(_a) || (AS_INT(_a) >= -9007199254740992LL &&          \
                                 AS_INT(_a) <= 9007199254740992LL)) &&         \
                (!IS_INT(_b) || (AS_INT(_b) >= -9007199254740992LL &&          \
                                 AS_INT(_b) <= 9007199254740992LL))) {         \
                bool _r = _x cop _y;                                           \
                DROP(1);                                                       \
                stackTop[-1] = BOOL_VAL(_r);                                   \
                VM_NEXT();                                                     \
            }                                                                  \
        }                                                                      \
    } while (0)

/* A jump condition must be a bool. There is no truthiness in Jaithon (spec
 * §5.1) and `any` values reach here unchecked, so the VM is the last line of
 * defence for the rule. */
#define REQUIRE_BOOL(v, what)                                                  \
    do {                                                                       \
        if (JAI_UNLIKELY(!IS_BOOL(v))) {                                       \
            THROW(vm.cTypeError,                                               \
                  "%s must be bool, not '%s'; there is no truthiness in "      \
                  "Jaithon", (what), jaiTypeNameStatic(v));                    \
        }                                                                      \
    } while (0)

#endif
