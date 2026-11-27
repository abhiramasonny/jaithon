// Bytecode chunks and the opcode enumeration. Normative reference: spec/BYTECODE.md.
#ifndef JAI_CHUNK_H
#define JAI_CHUNK_H

#include "common/common.h"
#include "vm/table.h"
#include "vm/value.h"

// Opcode order is the on-disk format: append new opcodes at the end and bump JAI_COMPILER_VERSION.
typedef enum {
    OP_NOP,
    OP_CONST,
    OP_NULL,
    OP_TRUE,
    OP_FALSE,
    OP_INT,
    OP_POP,
    OP_POPN,
    OP_DUP,
    OP_DUP2,
    OP_SWAP,
    OP_ROT3,

    OP_GET_LOCAL,
    OP_SET_LOCAL,
    OP_GET_UPVALUE,
    OP_SET_UPVALUE,
    OP_CLOSE_UPVALUE,
    OP_GET_GLOBAL,
    OP_SET_GLOBAL,
    OP_DEF_GLOBAL,
    OP_GET_MODULE,

    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_FLOORDIV, OP_MOD, OP_POW,
    OP_ADD_WRAP, OP_SUB_WRAP, OP_MUL_WRAP,
    OP_NEG, OP_POS,
    OP_BAND, OP_BOR, OP_BXOR, OP_SHL, OP_SHR, OP_BNOT,
    OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE,
    OP_IS, OP_IS_NOT, OP_IN, OP_NOT_IN,
    OP_NOT,
    OP_CONCAT,

    OP_ADD_INT_CONST,
    OP_INC_LOCAL,
    OP_CMP_LOCAL_CONST_LT,
    OP_GET_LOCAL2,
    OP_ADD_LOCALS,

    OP_JUMP,
    OP_JUMP_IF_FALSE,
    OP_JUMP_IF_TRUE,
    OP_JUMP_IF_FALSE_KEEP,
    OP_JUMP_IF_TRUE_KEEP,
    OP_JUMP_IF_NULL,
    OP_LOOP,
    OP_GET_ITER,
    OP_FOR_ITER,

    OP_CALL,
    OP_CALL_KW,
    OP_CALL_SPREAD,
    OP_INVOKE,
    OP_SUPER_INVOKE,
    OP_TAIL_CALL,
    OP_RETURN,
    OP_RETURN_NULL,
    OP_CLOSURE,

    OP_BUILD_LIST,
    OP_BUILD_DICT,
    OP_BUILD_SET,
    OP_BUILD_TUPLE,
    OP_BUILD_RANGE,
    OP_LIST_APPEND,
    OP_DICT_INSERT,
    OP_SET_ADD,
    OP_GET_INDEX,
    OP_SET_INDEX,
    OP_GET_SLICE,
    OP_SET_SLICE,
    OP_UNPACK,

    OP_CLASS,
    OP_INHERIT,
    OP_IMPL_TRAIT,
    OP_METHOD,
    OP_FIELD_DEF,
    OP_GET_FIELD,
    OP_SET_FIELD,
    OP_GET_SUPER,
    OP_NEW,
    OP_ENUM_NEW,
    OP_ENUM_TAG,
    OP_ENUM_FIELD,
    OP_IS_INSTANCE,

    OP_THROW,
    OP_RERAISE,
    OP_PUSH_HANDLER,
    OP_POP_HANDLER,
    OP_PUSH_FINALLY,
    OP_END_FINALLY,
    OP_PUSH_DEFER,
    OP_RUN_DEFERS,
    OP_MATCH_EXC,
    OP_GET_EXC,

    OP_MATCH_CONST,
    OP_MATCH_RANGE,
    OP_MATCH_TYPE,
    OP_MATCH_SEQ,
    OP_MATCH_FIELDS,
    OP_BIND,

    OP_IMPORT,
    OP_IMPORT_FROM,
    OP_EXPORT,
    OP_ASSERT_FAIL,
    OP_TYPE_GUARD,
    OP_HALT,

    OP_GET_FIELD_LOCAL,
    OP_FOR_ITER_BIND,
    OP_JUMP_IF_CMP_FALSE,

    OP_FORMAT,

    OP_JUMP_IF_CMP_LOCAL_K,

    OP_TO_FLOAT,

    OP_MOD_INT_CONST,

    OP_ADD_BIND,
    OP_SUB_BIND,
    OP_MUL_BIND,

    OP_ELEM_KIND,

    OP_GET_ITER_ITEMS,

    OP_FOR_ITER_PAIR,

    OP_ITER_RANGE,
    OP_FOR_RANGE_BIND,

    OP_SUB_INT_CONST,

    OP_POP_RETURN_NULL,

    OP_MATCH_CONST_POP,

    OP_SWAP_POP,

    OP_MATCH_TYPE_POP,
    OP_MATCH_RANGE_POP,
    OP_MATCH_SEQ_POP,

    OP_MUL_INT_CONST,

    OP_COUNT
} OpCode;

int  jaiOpOperandSize(OpCode op);
const char *jaiOpName(OpCode op);
int  jaiOpStackEffect(OpCode op);
int  jaiOpCacheOperand(OpCode op);

typedef struct {
    uint32_t offset;
    uint32_t span;
    uint32_t spanEnd;
} LineEntry;

size_t jaiLtv1EncodeEntry(uint8_t *out, size_t cap, const LineEntry *prev,
                          const LineEntry *e);
bool   jaiLtv1Lookup(const uint8_t *stream, size_t len, uint32_t codeOffset,
                     uint32_t *span, uint32_t *spanEnd);
int    jaiLtv1Count(const uint8_t *stream, size_t len);

typedef enum { IC_EMPTY = 0, IC_MONO, IC_POLY, IC_MEGA } ICState;

#define JAI_IC_WAYS 8

#define JAI_FB_NONE   0u
#define JAI_FB_OBJ    32u
#define JAI_FB_NULLABLE 128u
#define JAI_FB_MIXED  255u

#define JAI_IC_OBS_BUDGET 64u
#define JAI_IC_OBS_BUDGET_TRACE 8u

JAI_INLINE uint8_t jaiFeedbackKind(Value v) {
    return IS_OBJ(v) ? (uint8_t)(JAI_FB_OBJ + (unsigned)OBJ_TYPE(v))
                     : (uint8_t)(1u + (unsigned)jaiValueType(v));
}

#define JAI_FB_NULL   (1u + (unsigned)VAL_NULL)

JAI_INLINE bool jaiFeedbackIsObj(uint8_t fb) {
    return fb >= JAI_FB_OBJ && fb < JAI_FB_OBJ + (unsigned)OBJ_TYPE_COUNT;
}

JAI_INLINE bool jaiFeedbackIsNullable(uint8_t fb) {
    return fb >= JAI_FB_NULLABLE &&
           fb < JAI_FB_NULLABLE + (unsigned)OBJ_TYPE_COUNT;
}

JAI_INLINE uint8_t jaiFeedbackMerge(uint8_t prev, uint8_t seen) {
    if (prev == JAI_FB_NONE) return seen;
    if (prev == seen) return prev;
    if (prev == JAI_FB_NULL && jaiFeedbackIsObj(seen)) {
        return (uint8_t)(JAI_FB_NULLABLE + (seen - JAI_FB_OBJ));
    }
    if (seen == JAI_FB_NULL && jaiFeedbackIsObj(prev)) {
        return (uint8_t)(JAI_FB_NULLABLE + (prev - JAI_FB_OBJ));
    }
    if (jaiFeedbackIsNullable(prev) &&
        (seen == JAI_FB_NULL ||
         seen == (uint8_t)(JAI_FB_OBJ + (prev - JAI_FB_NULLABLE)))) {
        return prev;
    }
    return (uint8_t)JAI_FB_MIXED;
}

_Static_assert(JAI_FB_NULLABLE >= JAI_FB_OBJ + (unsigned)OBJ_TYPE_COUNT &&
               JAI_FB_NULLABLE + (unsigned)OBJ_TYPE_COUNT <= JAI_FB_MIXED,
               "the nullable feedback band must not overlap the object band or MIXED");

typedef struct {
    uint8_t  state;
    uint8_t  count;
    uint8_t  resultKind[JAI_IC_WAYS];
    uint8_t  obsBudget;
    uint8_t  obsPad;
    uint32_t shapeId[JAI_IC_WAYS];
    uint32_t payload[JAI_IC_WAYS];
    Value    cached[JAI_IC_WAYS];
} InlineCache;

_Static_assert(offsetof(InlineCache, shapeId) == 4 + JAI_IC_WAYS,
               "InlineCache observation bytes must fit shapeId's padding");

typedef struct {
    uint8_t   *code;
    int        count;
    int        capacity;

    ValueArray constants;

    uint8_t   *lineStream;
    int        lineStreamLen;
    int        lineStreamCap;
    LineEntry  lineLast;
    bool       lineHasLast;

    InlineCache *caches;
    int          cacheCount;
    int          cacheCapacity;

    JaiTable  *constIndex;

    int        sourceFileId;
} Chunk;

void jaiChunkInit(Chunk *chunk, int sourceFileId);
uint16_t jaiChunkAddCache(Chunk *chunk);
void jaiChunkFree(Chunk *chunk);

bool jaiChunkReserveCaches(Chunk *chunk, int count);

void jaiChunkPatchU16(Chunk *chunk, int offset, uint16_t v);
void jaiChunkPatchI16(Chunk *chunk, int offset, int16_t v);

void     jaiChunkSpanAt(const Chunk *chunk, int codeOffset, uint32_t *start,
                        uint32_t *end);

#if defined(__LITTLE_ENDIAN__) ||                                              \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#  define JAI_OPERANDS_ARE_NATIVE 1
#else
#  define JAI_OPERANDS_ARE_NATIVE 0
#endif

JAI_INLINE uint16_t jaiReadU16(const uint8_t *p) {
#if JAI_OPERANDS_ARE_NATIVE
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof v);
    return v;
#else
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
#endif
}
JAI_INLINE uint32_t jaiReadU24(const uint8_t *p) {
    return (uint32_t)jaiReadU16(p) | ((uint32_t)p[2] << 16);
}
JAI_INLINE int16_t jaiReadI16(const uint8_t *p) {
    return (int16_t)jaiReadU16(p);
}

void jaiDisassembleChunk(FILE *out, const Chunk *chunk, const char *name);
int  jaiDisassembleInstruction(FILE *out, const Chunk *chunk, int offset);

#endif
