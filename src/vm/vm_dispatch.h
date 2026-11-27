// Interpreter loop macros: opcode dispatch (computed goto or switch), VM state sync, stack access and raising errors.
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
#  ifdef JAI_OPCODE_STATS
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

#define SAVE_STATE()                                                           \
    do {                                                                       \
        frame->ip = ip;                                                        \
        vm.stackTop = stackTop;                                                \
    } while (0)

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

#define REQUIRE_BOOL(v, what)                                                  \
    do {                                                                       \
        if (JAI_UNLIKELY(!IS_BOOL(v))) {                                       \
            THROW(vm.cTypeError,                                               \
                  "%s must be bool, not '%s'; there is no truthiness in "      \
                  "Jaithon", (what), jaiTypeNameStatic(v));                    \
        }                                                                      \
    } while (0)

#endif
