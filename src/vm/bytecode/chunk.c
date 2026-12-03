// Bytecode chunks: opcode metadata, inline caches, the line table and the disassembler.
#include "vm/bytecode/chunk.h"

#include "common/diag.h"
#include "vm/object/object.h"
#include "vm/table.h"

#include <stdlib.h>

#define SE_VAR INT32_MIN

#define OPERANDS_VARIABLE (-1)

#define JAI_OPCODES(X)                                                         \
    \
    X(OP_NOP,                  0,  0)                                          \
    X(OP_CONST,                3, +1)                                          \
    X(OP_NULL,                 0, +1)                                          \
    X(OP_TRUE,                 0, +1)                                          \
    X(OP_FALSE,                0, +1)                                          \
    X(OP_INT,                  2, +1)                                          \
    X(OP_POP,                  0, -1)                                          \
    X(OP_POPN,                 1, SE_VAR)                                      \
    X(OP_DUP,                  0, +1)                                          \
    X(OP_DUP2,                 0, +2)                                          \
    X(OP_SWAP,                 0,  0)                                          \
    X(OP_ROT3,                 0,  0)                                          \
    \
    X(OP_GET_LOCAL,            2, +1)                                          \
    X(OP_SET_LOCAL,            2,  0)                                          \
    X(OP_GET_UPVALUE,          1, +1)                                          \
    X(OP_SET_UPVALUE,          1,  0)                                          \
    X(OP_CLOSE_UPVALUE,        2,  0)                                          \
    X(OP_GET_GLOBAL,           5, +1)                                          \
    X(OP_SET_GLOBAL,           5,  0)                                          \
    X(OP_DEF_GLOBAL,           3, -1)                                          \
    X(OP_GET_MODULE,           6, +1)                                          \
    \
    X(OP_ADD,                  0, -1)                                          \
    X(OP_SUB,                  0, -1)                                          \
    X(OP_MUL,                  0, -1)                                          \
    X(OP_DIV,                  0, -1)                                          \
    X(OP_FLOORDIV,             0, -1)                                          \
    X(OP_MOD,                  0, -1)                                          \
    X(OP_POW,                  0, -1)                                          \
    X(OP_ADD_WRAP,             0, -1)                                          \
    X(OP_SUB_WRAP,             0, -1)                                          \
    X(OP_MUL_WRAP,             0, -1)                                          \
    X(OP_NEG,                  0,  0)                                          \
    X(OP_POS,                  0,  0)                                          \
    X(OP_BAND,                 0, -1)                                          \
    X(OP_BOR,                  0, -1)                                          \
    X(OP_BXOR,                 0, -1)                                          \
    X(OP_SHL,                  0, -1)                                          \
    X(OP_SHR,                  0, -1)                                          \
    X(OP_BNOT,                 0,  0)                                          \
    X(OP_EQ,                   0, -1)                                          \
    X(OP_NE,                   0, -1)                                          \
    X(OP_LT,                   0, -1)                                          \
    X(OP_LE,                   0, -1)                                          \
    X(OP_GT,                   0, -1)                                          \
    X(OP_GE,                   0, -1)                                          \
    X(OP_IS,                   0, -1)                                          \
    X(OP_IS_NOT,               0, -1)                                          \
    X(OP_IN,                   0, -1)                                          \
    X(OP_NOT_IN,               0, -1)                                          \
    X(OP_NOT,                  0,  0)                                          \
    X(OP_CONCAT,               0, -1)                                          \
    \
    X(OP_ADD_INT_CONST,        4, +1)                                          \
    X(OP_INC_LOCAL,            3,  0)                                          \
    X(OP_CMP_LOCAL_CONST_LT,   4, +1)                                          \
    X(OP_GET_LOCAL2,           4, +2)                                          \
    X(OP_ADD_LOCALS,           4, +1)                                          \
    \
    X(OP_JUMP,                 2,  0)                                          \
    X(OP_JUMP_IF_FALSE,        2, -1)                                          \
    X(OP_JUMP_IF_TRUE,         2, -1)                                          \
    X(OP_JUMP_IF_FALSE_KEEP,   2,  0)                                          \
    X(OP_JUMP_IF_TRUE_KEEP,    2,  0)                                          \
    X(OP_JUMP_IF_NULL,         2,  0)                                          \
    X(OP_LOOP,                 2,  0)                                          \
    X(OP_GET_ITER,             0,  0)                                          \
    X(OP_FOR_ITER,             2, SE_VAR)                                      \
    \
    X(OP_CALL,                 1, SE_VAR)                                      \
    X(OP_CALL_KW,              4, SE_VAR)                                      \
    X(OP_CALL_SPREAD,          1, SE_VAR)                                      \
    X(OP_INVOKE,               6, SE_VAR)                                      \
    X(OP_SUPER_INVOKE,         4, SE_VAR)                                      \
    X(OP_TAIL_CALL,            1, SE_VAR)                                      \
    X(OP_RETURN,               0, -1)                                          \
    X(OP_RETURN_NULL,          0,  0)                                          \
    X(OP_CLOSURE,   OPERANDS_VARIABLE, +1)                                     \
    \
    X(OP_BUILD_LIST,           2, SE_VAR)                                      \
    X(OP_BUILD_DICT,           2, SE_VAR)                                      \
    X(OP_BUILD_SET,            2, SE_VAR)                                      \
    X(OP_BUILD_TUPLE,          2, SE_VAR)                                      \
    X(OP_BUILD_RANGE,          1, -1)                                          \
    X(OP_LIST_APPEND,          2, -1)                                          \
    X(OP_DICT_INSERT,          2, -2)                                          \
    X(OP_SET_ADD,              2, -1)                                          \
    X(OP_GET_INDEX,            0, -1)                                          \
    X(OP_SET_INDEX,            0, -3)                                          \
    X(OP_GET_SLICE,            1, SE_VAR)                                      \
    X(OP_SET_SLICE,            1, SE_VAR)                                      \
    X(OP_UNPACK,               2, SE_VAR)                                      \
    \
    X(OP_CLASS,                3, +1)                                          \
    X(OP_INHERIT,              0,  0)                                          \
    X(OP_IMPL_TRAIT,           3,  0)                                          \
    X(OP_METHOD,               5, -1)                                          \
    X(OP_FIELD_DEF,            4,  0)                                          \
    X(OP_GET_FIELD,            5,  0)                                          \
    X(OP_SET_FIELD,            5, -2)                                          \
    X(OP_GET_SUPER,            3,  0)                                          \
    X(OP_NEW,                  4, SE_VAR)                                      \
    X(OP_ENUM_NEW,             5, SE_VAR)                                      \
    X(OP_ENUM_TAG,             0, +1)                                          \
    X(OP_ENUM_FIELD,           1, +1)                                          \
    X(OP_IS_INSTANCE,          3,  0)                                          \
    \
    X(OP_THROW,                0, -1)                                          \
    X(OP_RERAISE,              0,  0)                                          \
    X(OP_PUSH_HANDLER,         5,  0)                                          \
    X(OP_POP_HANDLER,          0,  0)                                          \
    X(OP_PUSH_FINALLY,         2,  0)                                          \
    X(OP_END_FINALLY,          0,  0)                                          \
    X(OP_PUSH_DEFER,           3,  0)                                          \
    X(OP_RUN_DEFERS,           0,  0)                                          \
    X(OP_MATCH_EXC,            3, +1)                                          \
    X(OP_GET_EXC,              0, +1)                                          \
    \
    X(OP_MATCH_CONST,          5,  0)                                          \
    X(OP_MATCH_RANGE,          9,  0)                                          \
    X(OP_MATCH_TYPE,           5,  0)                                          \
    X(OP_MATCH_SEQ,            4,  0)                                          \
    X(OP_MATCH_FIELDS,         5, SE_VAR)                                      \
    X(OP_BIND,                 2, -1)                                          \
    \
    X(OP_IMPORT,               3, +1)                                          \
    X(OP_IMPORT_FROM,          3, +1)                                          \
    X(OP_EXPORT,               3,  0)                                          \
    X(OP_ASSERT_FAIL,          3,  0)                                          \
    X(OP_TYPE_GUARD,           3,  0)                                          \
    X(OP_HALT,                 0,  0)                                          \
    \
    X(OP_GET_FIELD_LOCAL,      7, +1)                                          \
    X(OP_FOR_ITER_BIND,        4,  0)                                          \
    X(OP_JUMP_IF_CMP_FALSE,    3, -2)                                          \
    \
    X(OP_FORMAT,               9, SE_VAR)                                      \
    \
    X(OP_JUMP_IF_CMP_LOCAL_K,  8,  0)                                          \
    \
    X(OP_TO_FLOAT,             0,  0)                                          \
    \
    X(OP_MOD_INT_CONST,        2,  0)                                          \
    X(OP_ADD_BIND,             2, -2)                                          \
    X(OP_SUB_BIND,             2, -2)                                          \
    X(OP_MUL_BIND,             2, -2)                                          \
    \
    X(OP_ELEM_KIND,            1,  0)                                          \
    \
    X(OP_GET_ITER_ITEMS,       2,  0)                                          \
    \
    X(OP_FOR_ITER_PAIR,        6,  0)                                          \
    \
    X(OP_ITER_RANGE,           5, -2)                                          \
    X(OP_FOR_RANGE_BIND,       8,  0)                                          \
    \
    X(OP_SUB_INT_CONST,        4, +1)                                         \
    \
    X(OP_POP_RETURN_NULL,      0, -1)                                          \
    \
    X(OP_MATCH_CONST_POP,      5, -1)                                         \
    \
    X(OP_SWAP_POP,             0, -1)                                         \
    \
    X(OP_MATCH_TYPE_POP,       5, -1)                                         \
    X(OP_MATCH_RANGE_POP,      9, -1)                                         \
    X(OP_MATCH_SEQ_POP,        4, -1)                                         \
    \
    X(OP_MUL_INT_CONST,        4, +1)

#define X_NAME(op, operands, effect)     #op,
#define X_OPERANDS(op, operands, effect) (int8_t)(operands),
#define X_EFFECT(op, operands, effect)   (int32_t)(effect),

static const char *const kOpNames[]  = { JAI_OPCODES(X_NAME) };
static const int8_t      kOpOperands[] = { JAI_OPCODES(X_OPERANDS) };
static const int32_t     kOpEffects[]  = { JAI_OPCODES(X_EFFECT) };

#undef X_NAME
#undef X_OPERANDS
#undef X_EFFECT

_Static_assert(sizeof(kOpNames) / sizeof(kOpNames[0]) == OP_COUNT,
               "opcode name table is out of sync with enum OpCode");
_Static_assert(sizeof(kOpOperands) / sizeof(kOpOperands[0]) == OP_COUNT,
               "operand size table is out of sync with enum OpCode");
_Static_assert(sizeof(kOpEffects) / sizeof(kOpEffects[0]) == OP_COUNT,
               "stack effect table is out of sync with enum OpCode");

#define CLOSURE_HEADER_BYTES 3
#define CLOSURE_UPVALUE_BYTES 3

static bool opInRange(OpCode op) { return (unsigned)op < (unsigned)OP_COUNT; }

const char *jaiOpName(OpCode op) {
    return opInRange(op) ? kOpNames[op] : "OP_UNKNOWN";
}

int jaiOpOperandSize(OpCode op) {
    return opInRange(op) ? kOpOperands[op] : 0;
}

int jaiOpStackEffect(OpCode op) {
    return opInRange(op) ? kOpEffects[op] : SE_VAR;
}

int jaiOpCacheOperand(OpCode op) {
    switch (op) {
    case OP_GET_GLOBAL:
    case OP_SET_GLOBAL:
    case OP_GET_FIELD:
    case OP_SET_FIELD:
        return 3;
    case OP_INVOKE:
        return 4;
    case OP_GET_FIELD_LOCAL:
        return 5;
    case OP_FORMAT:
        return 7;
    default:
        return -1;
    }
}

void jaiChunkInit(Chunk *chunk, int sourceFileId) {
    if (chunk == NULL) return;
    // Zeroes fields only: also called on raw memory, so it must not read old values.
    chunk->code = NULL;
    chunk->count = 0;
    chunk->capacity = 0;
    jaiValueArrayInit(&chunk->constants);
    chunk->lineStream = NULL;
    chunk->lineStreamLen = 0;
    chunk->lineStreamCap = 0;
    chunk->lineLast = (LineEntry){0, 0, 0};
    chunk->lineHasLast = false;
    chunk->caches = NULL;
    chunk->cacheCount = 0;
    chunk->cacheCapacity = 0;
    chunk->constIndex = NULL;
    chunk->sourceFileId = sourceFileId;
}

void jaiChunkFree(Chunk *chunk) {
    if (chunk == NULL) return;

    JAI_FREE_ARRAY(uint8_t, chunk->code, chunk->capacity);
    jaiValueArrayFree(&chunk->constants);
    JAI_FREE_ARRAY(uint8_t, chunk->lineStream, chunk->lineStreamCap);
    JAI_FREE_ARRAY(InlineCache, chunk->caches, chunk->cacheCapacity);
    if (chunk->constIndex != NULL) {
        jaiTableFree(chunk->constIndex);
        JAI_FREE(JaiTable, chunk->constIndex);
    }

    int sourceFileId = chunk->sourceFileId;
    jaiChunkInit(chunk, sourceFileId);
}

bool jaiChunkCachesNow(Chunk *chunk);

uint16_t jaiChunkAddCache(Chunk *chunk) {
    if (chunk != NULL && chunk->caches == NULL && chunk->cacheCount > 0)
        (void)jaiChunkCachesNow(chunk);
    if (chunk == NULL) return 0;
    if (chunk->cacheCount >= UINT16_MAX + 1) {
        jaiDiagError(E0902_INTERNAL_ERROR,
                     (JaiSpan){0, 0, chunk->sourceFileId},
                     "too many inline caches in one function (limit %d)",
                     UINT16_MAX + 1);
        return 0;
    }
    if (chunk->cacheCapacity < chunk->cacheCount + 1) {
        int oldCapacity = chunk->cacheCapacity;
        chunk->cacheCapacity = JAI_GROW_CAP(oldCapacity);
        chunk->caches = JAI_GROW_ARRAY(InlineCache, chunk->caches, oldCapacity,
                                       chunk->cacheCapacity);
    }

    InlineCache *ic = &chunk->caches[chunk->cacheCount];
    memset(ic, 0, sizeof *ic);
    ic->state = IC_EMPTY;
    ic->obsBudget = JAI_IC_OBS_BUDGET;
    for (int i = 0; i < JAI_IC_WAYS; i++) ic->cached[i] = NULL_VAL;
    return (uint16_t)chunk->cacheCount++;
}

static bool lazyCachesOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_LAZY_CACHES");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static void initCacheSlots(InlineCache *caches, int count) {
    for (int i = 0; i < count; i++) {
        InlineCache *ic = &caches[i];
        memset(ic, 0, sizeof *ic);
        ic->state = IC_EMPTY;
        ic->obsBudget = JAI_IC_OBS_BUDGET;
        for (int w = 0; w < JAI_IC_WAYS; w++) ic->cached[w] = NULL_VAL;
    }
}

bool jaiChunkCachesNow(Chunk *chunk) {
    if (chunk->caches != NULL) return true;
    if (chunk->cacheCount <= 0) return false;
    int count = chunk->cacheCount;
    uint8_t noAlloc = jaiGCNoAllocSuspend();
    chunk->caches = JAI_ALLOC(InlineCache, count);
    jaiGCNoAllocResume(noAlloc);
    initCacheSlots(chunk->caches, count);
    chunk->cacheCapacity = count;
    return true;
}

bool jaiChunkReserveCaches(Chunk *chunk, int count) {
    if (chunk == NULL || count < 0 || count > UINT16_MAX + 1) return false;
    if (chunk->caches != NULL || chunk->cacheCount != 0) return false;
    if (count == 0) return true;

    chunk->cacheCount = count;
    chunk->cacheCapacity = 0;
    if (lazyCachesOn()) return true;
    return jaiChunkCachesNow(chunk);
}

static size_t putUleb(uint8_t *out, size_t cap, size_t at, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v != 0) byte |= 0x80u;
        if (at < cap) out[at] = byte;
        at++;
    } while (v != 0);
    return at;
}

static size_t putSleb(uint8_t *out, size_t cap, size_t at, int64_t v) {
    uint64_t zig = ((uint64_t)v << 1) ^ (uint64_t)(v >> 63);
    return putUleb(out, cap, at, zig);
}

static bool getUleb(const uint8_t *in, size_t len, size_t *at, uint64_t *out) {
    uint64_t v = 0;
    int shift = 0;
    while (*at < len) {
        uint8_t byte = in[(*at)++];
        if (shift < 64) v |= (uint64_t)(byte & 0x7Fu) << shift;
        shift += 7;
        if ((byte & 0x80u) == 0) { *out = v; return true; }
        if (shift > 70) return false;
    }
    return false;
}

static bool getSleb(const uint8_t *in, size_t len, size_t *at, int64_t *out) {
    uint64_t zig = 0;
    if (!getUleb(in, len, at, &zig)) return false;
    *out = (int64_t)(zig >> 1) ^ -(int64_t)(zig & 1u);
    return true;
}

size_t jaiLtv1EncodeEntry(uint8_t *out, size_t cap, const LineEntry *prev,
                          const LineEntry *e) {
    uint32_t prevOffset = prev != NULL ? prev->offset : 0;
    int64_t  prevSpan   = prev != NULL ? (int64_t)prev->span : 0;

    size_t at = 0;
    at = putUleb(out, cap, at, (uint64_t)(e->offset - prevOffset));
    at = putSleb(out, cap, at, (int64_t)e->span - prevSpan);
    at = putSleb(out, cap, at, (int64_t)e->spanEnd - (int64_t)e->span);
    return at;
}

bool jaiLtv1Lookup(const uint8_t *stream, size_t len, uint32_t codeOffset,
                   uint32_t *span, uint32_t *spanEnd) {
    if (stream == NULL || len == 0) return false;

    size_t at = 0;
    uint32_t offset = 0;
    int64_t  curSpan = 0;
    bool found = false;

    while (at < len) {
        uint64_t dOffset = 0;
        int64_t dSpan = 0, dEnd = 0;
        size_t entryStart = at;
        if (!getUleb(stream, len, &at, &dOffset)) break;
        if (!getSleb(stream, len, &at, &dSpan)) break;
        if (!getSleb(stream, len, &at, &dEnd)) break;
        (void)entryStart;

        offset += (uint32_t)dOffset;
        curSpan += dSpan;
        if (offset > codeOffset) break;

        found = true;
        if (span != NULL) *span = (uint32_t)curSpan;
        if (spanEnd != NULL) *spanEnd = (uint32_t)(curSpan + dEnd);
    }
    return found;
}

int jaiLtv1Count(const uint8_t *stream, size_t len) {
    if (stream == NULL || len == 0) return 0;
    size_t at = 0;
    int n = 0;
    while (at < len) {
        uint64_t a = 0;
        int64_t b = 0, c = 0;
        if (!getUleb(stream, len, &at, &a)) break;
        if (!getSleb(stream, len, &at, &b)) break;
        if (!getSleb(stream, len, &at, &c)) break;
        n++;
    }
    return n;
}

static void checkPatchRange(const Chunk *chunk, int offset, const char *what) {
    if (chunk == NULL || offset < 0 || offset + 1 >= chunk->count) {
        JAI_PANIC("chunk %s patch at offset %d is outside the code (%d bytes)",
                  what, offset, chunk == NULL ? 0 : chunk->count);
    }
}

void jaiChunkPatchU16(Chunk *chunk, int offset, uint16_t v) {
    checkPatchRange(chunk, offset, "u16");
    chunk->code[offset]     = (uint8_t)(v & 0xff);
    chunk->code[offset + 1] = (uint8_t)((v >> 8) & 0xff);
}

void jaiChunkPatchI16(Chunk *chunk, int offset, int16_t v) {
    checkPatchRange(chunk, offset, "i16");
    jaiChunkPatchU16(chunk, offset, (uint16_t)v);
}

void jaiChunkSpanAt(const Chunk *chunk, int codeOffset, uint32_t *start,
                    uint32_t *end) {
    uint32_t s = 0, e = 0;
    if (chunk != NULL && chunk->lineStreamLen > 0 && codeOffset >= 0) {
        (void)jaiLtv1Lookup(chunk->lineStream, (size_t)chunk->lineStreamLen,
                            (uint32_t)codeOffset, &s, &e);
    }
    if (start != NULL) *start = s;
    if (end != NULL) *end = e;
}

static int lineAt(const Chunk *chunk, int codeOffset) {
    if (chunk->sourceFileId < 0 || jaiSourceGet(chunk->sourceFileId) == NULL) {
        return -1;
    }
    uint32_t start = 0, end = 0;
    jaiChunkSpanAt(chunk, codeOffset, &start, &end);
    int line = -1, col = 0;
    jaiSourceLineCol(chunk->sourceFileId, start, &line, &col);
    return line;
}

static void printConstant(FILE *out, const Chunk *chunk, uint32_t index) {
    if (index < (uint32_t)chunk->constants.count) {
        jaiPrintValue(out, chunk->constants.data[index], true);
    } else {
        fprintf(out, "<invalid constant %u>", (unsigned)index);
    }
}

static void emitOperands(FILE *out, const char *operands, const char *note) {
    if (note != NULL && note[0] != '\0') {
        fprintf(out, "%-18s ; %s\n", operands, note);
    } else if (operands[0] != '\0') {
        fprintf(out, "%s\n", operands);
    } else {
        fputc('\n', out);
    }
}

static void emitConstOperands(FILE *out, const Chunk *chunk,
                              const char *operands, uint32_t index,
                              const char *suffix) {
    fprintf(out, "%-18s ; ", operands);
    printConstant(out, chunk, index);
    if (suffix != NULL) fputs(suffix, out);
    fputc('\n', out);
}

static void printPrefix(FILE *out, const Chunk *chunk, int offset,
                        const char *name, bool pad) {
    char line[40];
    static int showSpans = -1;
    if (showSpans < 0) {
        const char *env = getenv("JAI_DISASM_SPANS");
        showSpans = (env != NULL && env[0] == '1') ? 1 : 0;
    }

    if (showSpans) {
        uint32_t s = 0, e = 0;
        jaiChunkSpanAt(chunk, offset, &s, &e);
        snprintf(line, sizeof line, "%u..%u", (unsigned)s, (unsigned)e);
        fprintf(out, "%04d  %-16s  ", offset, line);
        fprintf(out, pad ? "%-23s" : "%s", name);
        return;
    }

    int here = lineAt(chunk, offset);
    if (offset > 0 && here == lineAt(chunk, offset - 1)) {
        snprintf(line, sizeof line, "%4s", "|");
    } else if (here < 0) {
        snprintf(line, sizeof line, "%4s", "?");
    } else {
        snprintf(line, sizeof line, "%4d", here);
    }
    fprintf(out, "%04d  %s  ", offset, line);
    fprintf(out, pad ? "%-23s" : "%s", name);
}

static int jumpTarget(int offset, int size, int16_t j) {
    return offset + 1 + size + (int)j;
}

static int disassembleClosure(FILE *out, const Chunk *chunk, int offset) {
    int next = offset + 1 + CLOSURE_HEADER_BYTES;
    if (next > chunk->count) {
        emitOperands(out, "", "<truncated>");
        return chunk->count;
    }

    uint32_t index = jaiReadU24(chunk->code + offset + 1);
    char operands[32];
    snprintf(operands, sizeof operands, "%u", (unsigned)index);

    int upvalues = 0;
    bool known = false;
    if (index < (uint32_t)chunk->constants.count) {
        Value fn = chunk->constants.data[index];
        if (IS_FUNCTION(fn)) {
            upvalues = (int)AS_FUNCTION(fn)->upvalueCount;
            known = true;
        }
    }

    fprintf(out, "%-18s ; ", operands);
    printConstant(out, chunk, index);
    if (!known) {
        fputs("  <not a function: upvalue list unknown>", out);
        fputc('\n', out);
        return next;
    }
    fprintf(out, "  %d upvalue%s\n", upvalues, upvalues == 1 ? "" : "s");

    for (int i = 0; i < upvalues; i++) {
        if (next + CLOSURE_UPVALUE_BYTES > chunk->count) {
            fprintf(out, "%04d  %4s  %-23s %s\n", next, "|", "|",
                    "; <truncated upvalue list>");
            return chunk->count;
        }
        uint8_t how = chunk->code[next];
        uint16_t slot = jaiReadU16(chunk->code + next + 1);
        fprintf(out, "%04d  %4s  %-23s %s %u%s\n", next, "|", "|",
                (how & 1u) ? "local" : "upvalue", (unsigned)slot,
                (how & 2u) ? " by value" : "");
        next += CLOSURE_UPVALUE_BYTES;
    }
    return next;
}

int jaiDisassembleInstruction(FILE *out, const Chunk *chunk, int offset) {
    if (out == NULL || chunk == NULL) return offset + 1;
    if (offset < 0 || offset >= chunk->count) return offset + 1;

    uint8_t raw = chunk->code[offset];
    OpCode op = (OpCode)raw;
    if (!opInRange(op)) {
        printPrefix(out, chunk, offset, "OP_UNKNOWN", true);
        char note[32];
        snprintf(note, sizeof note, "0x%02x", (unsigned)raw);
        emitOperands(out, "", note);
        return offset + 1;
    }

    int size = jaiOpOperandSize(op);
    printPrefix(out, chunk, offset, jaiOpName(op), size != 0);

    if (op == OP_CLOSURE) return disassembleClosure(out, chunk, offset);

    if (offset + 1 + size > chunk->count) {
        emitOperands(out, "", "<truncated>");
        return chunk->count;
    }

    const uint8_t *a = chunk->code + offset + 1;
    int next = offset + 1 + size;
    char operands[64];
    char note[128];
    operands[0] = '\0';
    note[0] = '\0';

    switch (op) {
    case OP_CONST:
    case OP_DEF_GLOBAL:
    case OP_CLASS:
    case OP_IMPL_TRAIT:
    case OP_GET_SUPER:
    case OP_IS_INSTANCE:
    case OP_PUSH_DEFER:
    case OP_MATCH_EXC:
    case OP_IMPORT:
    case OP_IMPORT_FROM:
    case OP_EXPORT:
    case OP_ASSERT_FAIL:
    case OP_TYPE_GUARD: {
        uint32_t k = jaiReadU24(a);
        snprintf(operands, sizeof operands, "%u", (unsigned)k);
        emitConstOperands(out, chunk, operands, k, NULL);
        return next;
    }

    case OP_GET_GLOBAL:
    case OP_SET_GLOBAL:
    case OP_GET_FIELD:
    case OP_SET_FIELD: {
        uint32_t k = jaiReadU24(a);
        uint16_t cache = jaiReadU16(a + 3);
        char suffix[32];
        snprintf(operands, sizeof operands, "%u c%u", (unsigned)k,
                 (unsigned)cache);
        snprintf(suffix, sizeof suffix, "  cache %u", (unsigned)cache);
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_GET_MODULE: {
        uint32_t mod = jaiReadU24(a), member = jaiReadU24(a + 3);
        snprintf(operands, sizeof operands, "%u %u", (unsigned)mod,
                 (unsigned)member);
        fprintf(out, "%-18s ; ", operands);
        printConstant(out, chunk, mod);
        fputc('.', out);
        printConstant(out, chunk, member);
        fputc('\n', out);
        return next;
    }

    case OP_METHOD: {
        uint32_t k = jaiReadU24(a);
        unsigned flags = a[3], vis = a[4];
        char suffix[64];
        snprintf(operands, sizeof operands, "%u %u %u", (unsigned)k, flags, vis);
        snprintf(suffix, sizeof suffix, "  flags 0x%02x, visibility %u", flags,
                 vis);
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_FIELD_DEF:
    case OP_SUPER_INVOKE:
    case OP_NEW: {
        uint32_t k = jaiReadU24(a);
        unsigned b = a[3];
        char suffix[48];
        snprintf(operands, sizeof operands, "%u %u", (unsigned)k, b);
        if (op == OP_FIELD_DEF) {
            static const char *const kVis[4] = { "private", "protected",
                                                 "public", "?" };
            snprintf(suffix, sizeof suffix, "  %s%s%s %s", kVis[b & 0x3],
                     (b & 0x4) ? " static" : "", (b & 0x8) ? " let" : "",
                     jaiFieldKindName((uint32_t)((b >> 4) & 0xF)));
        } else {
            snprintf(suffix, sizeof suffix, "  %u arg%s", b, b == 1 ? "" : "s");
        }
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_INVOKE: {
        uint32_t k = jaiReadU24(a);
        unsigned argc = a[3];
        uint16_t cache = jaiReadU16(a + 4);
        char suffix[64];
        snprintf(operands, sizeof operands, "%u %u c%u", (unsigned)k, argc,
                 (unsigned)cache);
        snprintf(suffix, sizeof suffix, "  %u arg%s, cache %u", argc,
                 argc == 1 ? "" : "s", (unsigned)cache);
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_CALL_KW: {
        unsigned argc = a[0];
        uint32_t k = jaiReadU24(a + 1);
        char suffix[48];
        snprintf(operands, sizeof operands, "%u %u", argc, (unsigned)k);
        snprintf(suffix, sizeof suffix, "  %u positional", argc);
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_ENUM_NEW: {
        uint32_t k = jaiReadU24(a);
        unsigned tag = a[3], argc = a[4];
        char suffix[64];
        snprintf(operands, sizeof operands, "%u %u %u", (unsigned)k, tag, argc);
        snprintf(suffix, sizeof suffix, "  tag %u, %u arg%s", tag, argc,
                 argc == 1 ? "" : "s");
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_JUMP:
    case OP_JUMP_IF_FALSE:
    case OP_JUMP_IF_TRUE:
    case OP_JUMP_IF_FALSE_KEEP:
    case OP_JUMP_IF_TRUE_KEEP:
    case OP_JUMP_IF_NULL:
    case OP_LOOP:
    case OP_FOR_ITER:
    case OP_PUSH_FINALLY: {
        int16_t j = jaiReadI16(a);
        snprintf(operands, sizeof operands, "%+d", (int)j);
        snprintf(note, sizeof note, "-> %04d", jumpTarget(offset, size, j));
        break;
    }

    case OP_PUSH_HANDLER: {
        int16_t j = jaiReadI16(a);
        uint32_t k = jaiReadU24(a + 2);
        char suffix[48];
        snprintf(operands, sizeof operands, "%+d %u", (int)j, (unsigned)k);
        snprintf(suffix, sizeof suffix, ", handler -> %04d",
                 jumpTarget(offset, size, j));
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_MATCH_CONST:
    case OP_MATCH_TYPE:
    case OP_MATCH_FIELDS: {
        uint32_t k = jaiReadU24(a);
        int16_t j = jaiReadI16(a + 3);
        char suffix[48];
        snprintf(operands, sizeof operands, "%u %+d", (unsigned)k, (int)j);
        snprintf(suffix, sizeof suffix, ", no match -> %04d",
                 jumpTarget(offset, size, j));
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_MATCH_RANGE: {
        uint32_t lo = jaiReadU24(a), hi = jaiReadU24(a + 3);
        unsigned inclusive = a[6];
        int16_t j = jaiReadI16(a + 7);
        snprintf(operands, sizeof operands, "%u %u %u %+d", (unsigned)lo,
                 (unsigned)hi, inclusive, (int)j);
        fprintf(out, "%-18s ; ", operands);
        printConstant(out, chunk, lo);
        fputs(inclusive ? " ..= " : " ..< ", out);
        printConstant(out, chunk, hi);
        fprintf(out, ", no match -> %04d\n", jumpTarget(offset, size, j));
        return next;
    }

    case OP_MATCH_SEQ: {
        unsigned count = a[0], rest = a[1];
        int16_t j = jaiReadI16(a + 2);
        snprintf(operands, sizeof operands, "%u %u %+d", count, rest, (int)j);
        snprintf(note, sizeof note, "%u element%s%s, no match -> %04d", count,
                 count == 1 ? "" : "s", rest ? " + rest" : "",
                 jumpTarget(offset, size, j));
        break;
    }

    case OP_GET_LOCAL:
    case OP_SET_LOCAL:
    case OP_BIND: {
        snprintf(operands, sizeof operands, "%u", (unsigned)jaiReadU16(a));
        snprintf(note, sizeof note, "slot %u", (unsigned)jaiReadU16(a));
        break;
    }

    case OP_CLOSE_UPVALUE: {
        unsigned slot = (unsigned)jaiReadU16(a);
        snprintf(operands, sizeof operands, "%u", slot);
        snprintf(note, sizeof note, "close slot %u and above", slot);
        break;
    }

    case OP_BUILD_LIST:
    case OP_BUILD_DICT:
    case OP_BUILD_SET:
    case OP_BUILD_TUPLE: {
        unsigned n = jaiReadU16(a);
        snprintf(operands, sizeof operands, "%u", n);
        snprintf(note, sizeof note, "%u element%s", n, n == 1 ? "" : "s");
        break;
    }

    case OP_LIST_APPEND:
    case OP_DICT_INSERT:
    case OP_SET_ADD: {
        unsigned depth = jaiReadU16(a);
        snprintf(operands, sizeof operands, "%u", depth);
        snprintf(note, sizeof note, "container at peek(%u)", depth);
        break;
    }

    case OP_GET_UPVALUE:
    case OP_SET_UPVALUE: {
        snprintf(operands, sizeof operands, "%u", (unsigned)a[0]);
        snprintf(note, sizeof note, "upvalue %u", (unsigned)a[0]);
        break;
    }

    case OP_CALL:
    case OP_CALL_SPREAD:
    case OP_TAIL_CALL: {
        unsigned argc = a[0];
        snprintf(operands, sizeof operands, "%u", argc);
        snprintf(note, sizeof note, "%u arg%s", argc, argc == 1 ? "" : "s");
        break;
    }

    case OP_POPN: {
        snprintf(operands, sizeof operands, "%u", (unsigned)a[0]);
        snprintf(note, sizeof note, "pop %u", (unsigned)a[0]);
        break;
    }

    case OP_BUILD_RANGE: {
        snprintf(operands, sizeof operands, "%u", (unsigned)a[0]);
        snprintf(note, sizeof note, "%s", a[0] ? "inclusive" : "exclusive");
        break;
    }

    case OP_GET_SLICE:
    case OP_SET_SLICE: {
        unsigned flags = a[0];
        snprintf(operands, sizeof operands, "0x%02x", flags);
        snprintf(note, sizeof note, "%s%s%s",
                 (flags & 1) ? "start " : "", (flags & 2) ? "stop " : "",
                 (flags & 4) ? "step" : "");
        break;
    }

    case OP_UNPACK: {
        unsigned count = a[0], rest = a[1];
        snprintf(operands, sizeof operands, "%u %u", count, rest);
        if (rest == 255) {
            snprintf(note, sizeof note, "%u value%s, no rest", count,
                     count == 1 ? "" : "s");
        } else {
            snprintf(note, sizeof note, "%u value%s, rest at %u", count,
                     count == 1 ? "" : "s", rest);
        }
        break;
    }

    case OP_ENUM_FIELD: {
        snprintf(operands, sizeof operands, "%u", (unsigned)a[0]);
        snprintf(note, sizeof note, "payload field %u", (unsigned)a[0]);
        break;
    }

    case OP_INT: {
        int16_t imm = jaiReadI16(a);
        snprintf(operands, sizeof operands, "%d", (int)imm);
        break;
    }

    case OP_ADD_INT_CONST:
    case OP_CMP_LOCAL_CONST_LT: {
        unsigned slot = jaiReadU16(a);
        int16_t imm = jaiReadI16(a + 2);
        snprintf(operands, sizeof operands, "%u %d", slot, (int)imm);
        snprintf(note, sizeof note, "slot %u %s %d", slot,
                 op == OP_ADD_INT_CONST ? "+" : "<", (int)imm);
        break;
    }

    case OP_INC_LOCAL: {
        unsigned slot = jaiReadU16(a);
        int imm = (int)(int8_t)a[2];
        snprintf(operands, sizeof operands, "%u %d", slot, imm);
        snprintf(note, sizeof note, "slot %u += %d", slot, imm);
        break;
    }

    case OP_GET_LOCAL2:
    case OP_ADD_LOCALS: {
        unsigned x = jaiReadU16(a), y = jaiReadU16(a + 2);
        snprintf(operands, sizeof operands, "%u %u", x, y);
        snprintf(note, sizeof note, "slot %u, slot %u", x, y);
        break;
    }

    case OP_GET_FIELD_LOCAL: {
        unsigned slot = jaiReadU16(a);
        uint32_t k = jaiReadU24(a + 2);
        unsigned cache = jaiReadU16(a + 5);
        char suffix[48];
        snprintf(operands, sizeof operands, "%u %u c%u", slot, (unsigned)k,
                 cache);
        snprintf(suffix, sizeof suffix, " of slot %u, cache %u", slot, cache);
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_FOR_ITER_BIND: {
        int16_t j = jaiReadI16(a);
        unsigned slot = jaiReadU16(a + 2);
        snprintf(operands, sizeof operands, "%+d %u", (int)j, slot);
        snprintf(note, sizeof note, "-> slot %u, exhausted -> %04d", slot,
                 jumpTarget(offset, size, j));
        break;
    }

    case OP_FOR_ITER_PAIR: {
        int16_t j = jaiReadI16(a);
        unsigned slotA = jaiReadU16(a + 2);
        unsigned slotB = jaiReadU16(a + 4);
        snprintf(operands, sizeof operands, "%+d %u %u", (int)j, slotA, slotB);
        snprintf(note, sizeof note, "-> slots %u, %u, exhausted -> %04d",
                 slotA, slotB, jumpTarget(offset, size, j));
        break;
    }

    case OP_ITER_RANGE: {
        unsigned cur = jaiReadU16(a + 1);
        unsigned end = jaiReadU16(a + 3);
        snprintf(operands, sizeof operands, "%u %u %u", (unsigned)a[0], cur,
                 end);
        snprintf(note, sizeof note, "%s, counter slot %u, end slot %u",
                 a[0] ? "inclusive" : "exclusive", cur, end);
        break;
    }

    case OP_FOR_RANGE_BIND: {
        int16_t j = jaiReadI16(a);
        unsigned slot = jaiReadU16(a + 2);
        unsigned cur = jaiReadU16(a + 4);
        unsigned end = jaiReadU16(a + 6);
        snprintf(operands, sizeof operands, "%+d %u %u %u", (int)j, slot, cur,
                 end);
        snprintf(note, sizeof note,
                 "-> slot %u from %u until %u, exhausted -> %04d", slot, cur,
                 end, jumpTarget(offset, size, j));
        break;
    }

    case OP_JUMP_IF_CMP_FALSE: {
        int16_t j = jaiReadI16(a + 1);
        snprintf(operands, sizeof operands, "%s %+d", jaiOpName((OpCode)a[0]),
                 (int)j);
        snprintf(note, sizeof note, "false -> %04d",
                 jumpTarget(offset, size, j));
        break;
    }

    case OP_JUMP_IF_CMP_LOCAL_K: {
        unsigned slot = jaiReadU16(a + 1);
        uint32_t k = jaiReadU24(a + 3);
        int16_t j = jaiReadI16(a + 6);
        snprintf(operands, sizeof operands, "%s %u %u %+d",
                 jaiOpName((OpCode)a[0]), slot, (unsigned)k, (int)j);
        char suffix[64];
        snprintf(suffix, sizeof suffix, "  slot %u, false -> %04d", slot,
                 jumpTarget(offset, size, j));
        emitConstOperands(out, chunk, operands, k, suffix);
        return next;
    }

    case OP_FORMAT: {
        unsigned n = a[0];
        snprintf(operands, sizeof operands, "%u %06x", n,
                 (unsigned)jaiReadU24(a + 1));
        snprintf(note, sizeof note, "%u part%s, literals %06x", n,
                 n == 1 ? "" : "s", (unsigned)jaiReadU24(a + 1));
        break;
    }

    default:
        if (size > 0) {
            int written = 0;
            for (int i = 0; i < size && written >= 0 &&
                            (size_t)written < sizeof operands - 4; i++) {
                written += snprintf(operands + written,
                                    sizeof operands - (size_t)written,
                                    i == 0 ? "%02x" : " %02x", (unsigned)a[i]);
            }
        }
        break;
    }

    emitOperands(out, operands, note);
    return next;
}

void jaiDisassembleChunk(FILE *out, const Chunk *chunk, const char *name) {
    if (out == NULL || chunk == NULL) return;

    fprintf(out, "== %s ==\n", name != NULL ? name : "<chunk>");
    fprintf(out, "; %d byte%s, %d constant%s, %d cache%s\n", chunk->count,
            chunk->count == 1 ? "" : "s", chunk->constants.count,
            chunk->constants.count == 1 ? "" : "s", chunk->cacheCount,
            chunk->cacheCount == 1 ? "" : "s");

    for (int offset = 0; offset < chunk->count;) {
        int next = jaiDisassembleInstruction(out, chunk, offset);
        if (next <= offset) break;
        offset = next;
    }
}
