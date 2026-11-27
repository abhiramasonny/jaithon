// Checks the basic-block graph of every function in the corpus against the verifier's own stack depths.
#include "common/common.h"
#include "common/diag.h"
#include "runtime/runtime.h"
#include "vm/bytecode/chunk.h"
#include "vm/bytecode/verify.h"
#include "vm/object/object.h"
#include "vm/vm.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static long gChecks = 0;
static long gFailures = 0;
static long gFunctions = 0;
static long gBlocks = 0;
static long gFiles = 0;
static long gUncompilable = 0;
static long gUnverifiable = 0;

#define MAX_REPORTS 12
static int gReports = 0;

static void check(bool cond, const char *where, const char *what) {
    gChecks++;
    if (cond) return;
    gFailures++;
    if (gReports++ < MAX_REPORTS) {
        printf("  FAIL %s: %s\n", where, what);
    } else if (gReports == MAX_REPORTS + 1) {
        printf("  ... further failures not printed\n");
    }
}

static char **gPaths = NULL;
static int gPathCount = 0, gPathCap = 0;

static void addPath(const char *path) {
    if (gPathCount == gPathCap) {
        gPathCap = gPathCap == 0 ? 256 : gPathCap * 2;
        gPaths = realloc(gPaths, (size_t)gPathCap * sizeof *gPaths);
        if (gPaths == NULL) { fprintf(stderr, "FATAL: out of memory\n"); exit(2); }
    }
    gPaths[gPathCount++] = strdup(path);
}

static bool skipDirectory(const char *name) {
    return name[0] == '.' || strcmp(name, "__jaicache__") == 0;
}

static void collect(const char *dir) {
    DIR *d = opendir(dir);
    if (d == NULL) return;
    struct dirent *entry;
    while ((entry = readdir(d)) != NULL) {
        char path[4096];
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;
        snprintf(path, sizeof path, "%s/%s", dir, entry->d_name);
        struct stat st;
        if (stat(path, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (!skipDirectory(entry->d_name)) collect(path);
            continue;
        }
        size_t n = strlen(entry->d_name);
        if (n > 4 && strcmp(entry->d_name + n - 4, ".jai") == 0) addPath(path);
    }
    closedir(d);
}

static int comparePaths(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int instructionWidth(const Chunk *chunk, int offset) {
    uint8_t op = chunk->code[offset];
    int operands = jaiOpOperandSize((OpCode)op);
    if (op == OP_CLOSURE) {
        uint32_t k = jaiReadU24(chunk->code + offset + 1);
        operands = 3 + 3 * (int)AS_FUNCTION(chunk->constants.data[k])->upvalueCount;
    }
    return 1 + operands;
}

static bool reaches(const JaiChunkCfg *cfg, uint32_t from, uint32_t to,
                    uint8_t *mark, uint32_t *stack) {
    memset(mark, 0, cfg->blockCount);
    uint32_t top = 0;
    stack[top++] = from;
    mark[from] = 1;
    while (top > 0) {
        uint32_t b = stack[--top];
        for (uint8_t i = 0; i < cfg->blocks[b].nsucc; i++) {
            uint32_t s = cfg->blocks[b].succ[i];
            if (s == to) return true;
            if (mark[s]) continue;
            mark[s] = 1;
            stack[top++] = s;
        }
    }
    return false;
}

static void checkFunction(const ObjFunction *fn, const char *where) {
    const Chunk *chunk = &fn->chunk;
    int n = chunk->count;
    if (chunk->code == NULL || n <= 0) return;
    gFunctions++;

    int *depths = malloc(sizeof(int) * (size_t)(n + 1));
    if (!jaiChunkStackDepths(fn, depths)) {
        gUnverifiable++;
        free(depths);
        return;
    }

    size_t heapBefore = jaiAllocatedBytes();
    JaiChunkCfg *cfg = jaiChunkCfg(fn);
    check(cfg != NULL, where, "jaiChunkCfg declined a chunk that verifies");
    if (cfg == NULL) { free(depths); return; }
    gBlocks += cfg->blockCount;

    uint32_t bc = cfg->blockCount;
    check(bc >= 1, where, "no blocks");
    check(cfg->codeCount == (uint32_t)n, where, "codeCount is not the chunk size");

    check(cfg->blocks[0].start == 0, where, "the first block does not start at 0");
    check(cfg->blocks[bc - 1].end == (uint32_t)n, where,
          "the last block does not end at the chunk size");
    for (uint32_t b = 0; b < bc; b++) {
        check(cfg->blocks[b].start < cfg->blocks[b].end, where, "an empty block");
        if (b + 1 < bc) {
            check(cfg->blocks[b].end == cfg->blocks[b + 1].start, where,
                  "a gap or an overlap between consecutive blocks");
        }
    }

    for (int offset = 0; offset < n; offset++) {
        uint32_t b = cfg->blockAt[offset];
        bool inside = b < bc && cfg->blocks[b].start <= (uint32_t)offset &&
                      (uint32_t)offset < cfg->blocks[b].end;
        check(inside, where, "blockAt names a block that does not contain the offset");
        if (!inside) break;
    }

    uint8_t *boundary = calloc((size_t)n + 1, 1);
    uint8_t *leader = calloc((size_t)n, 1);
    leader[0] = 1;
    for (int offset = 0; offset < n;) {
        boundary[offset] = 1;
        int width = instructionWidth(chunk, offset);
        int next = offset + width;
        uint8_t op = chunk->code[offset];
        int at = jaiOpBranchOperandAt(op);
        if (at >= 0) {
            int target = (int)((long)offset + width +
                               jaiReadI16(chunk->code + offset + 1 + at));
            if (target >= 0 && target < n) leader[target] = 1;
            if (next < n) leader[next] = 1;
        } else if (!jaiOpFallsThrough(op) && next < n) {
            leader[next] = 1;
        }
        offset = next;
    }
    boundary[n] = 1;
    for (int e = 0; e < (int)fn->exceptionCount; e++) {
        leader[fn->exceptions[e].handler] = 1;
    }
    if (fn->defaultOffsets != NULL) {
        for (int d = 0; d < (int)fn->defaultCount; d++) {
            leader[fn->defaultOffsets[d]] = 1;
        }
    }
    for (uint32_t b = 0; b < bc; b++) {
        check(boundary[cfg->blocks[b].start] != 0, where,
              "a block starts off an instruction boundary");
        check(boundary[cfg->blocks[b].end] != 0, where,
              "a block ends off an instruction boundary");
        check(leader[cfg->blocks[b].start] != 0, where,
              "a block starts at an offset that is not a leader");
    }
    for (int offset = 0; offset < n; offset++) {
        if (!leader[offset]) continue;
        check(cfg->blocks[cfg->blockAt[offset]].start == (uint32_t)offset, where,
              "a leader is not the start of its block");
    }
    for (int offset = 0; offset < n;) {
        int width = instructionWidth(chunk, offset);
        check(cfg->blockAt[offset] == cfg->blockAt[offset + width - 1], where,
              "an instruction straddles a block boundary");
        offset += width;
    }

    uint32_t edges = 0;
    uint32_t at = 0;
    for (uint32_t b = 0; b < bc; b++) {
        const JaiBlock *block = &cfg->blocks[b];
        check(block->nsucc <= 2, where, "more than two successors");
        check(block->nsucc != 2 || block->succ[0] != block->succ[1], where,
              "the same successor recorded twice");
        for (uint8_t i = 0; i < block->nsucc; i++) {
            check(block->succ[i] < bc, where, "a successor index out of range");
        }
        edges += block->nsucc;
        check(block->predFirst == at, where,
              "predecessor lists are not laid out in block order");
        at += block->predCount;
    }
    check(at == cfg->predCount, where,
          "the predecessor lists do not fill the flattened array");
    check(edges == cfg->predCount, where,
          "the edge count and the predecessor count disagree");
    for (uint32_t b = 0; b < bc; b++) {
        const JaiBlock *block = &cfg->blocks[b];
        for (uint8_t i = 0; i < block->nsucc; i++) {
            uint32_t s = block->succ[i];
            if (s >= bc) continue;
            int found = 0;
            for (uint32_t p = 0; p < cfg->blocks[s].predCount; p++) {
                if (cfg->preds[cfg->blocks[s].predFirst + p] == b) found++;
            }
            check(found == 1, where,
                  "b is a successor of a, but a is not exactly once a predecessor of b");
        }
        for (uint32_t p = 0; p < block->predCount; p++) {
            uint32_t a = cfg->preds[block->predFirst + p];
            check(a < bc, where, "a predecessor index out of range");
            if (a >= bc) continue;
            bool found = false;
            for (uint8_t i = 0; i < cfg->blocks[a].nsucc; i++) {
                if (cfg->blocks[a].succ[i] == b) found = true;
            }
            check(found, where, "a is a predecessor of b, but b is not a successor of a");
        }
    }

    uint32_t *expected = malloc(sizeof(uint32_t) * 2 * bc);
    uint8_t *expectedCount = calloc(bc, 1);
    for (int offset = 0; offset < n;) {
        int width = instructionWidth(chunk, offset);
        int next = offset + width;
        uint8_t op = chunk->code[offset];
        uint32_t b = cfg->blockAt[offset];
        int branchAt = jaiOpBranchOperandAt(op);
        if ((uint32_t)next < cfg->blocks[b].end) {
            check(branchAt < 0 && jaiOpFallsThrough(op), where,
                  "an instruction that ends control flow is not the end of its block");
            offset = next;
            continue;
        }
        if (jaiOpFallsThrough(op) && next < n) {
            expected[2 * b + expectedCount[b]++] = cfg->blockAt[next];
        }
        if (branchAt >= 0) {
            int target = (int)((long)offset + width +
                               jaiReadI16(chunk->code + offset + 1 + branchAt));
            uint32_t to = cfg->blockAt[target];
            if (expectedCount[b] == 0 || expected[2 * b] != to) {
                expected[2 * b + expectedCount[b]++] = to;
            }
        }
        offset = next;
    }
    for (uint32_t b = 0; b < bc; b++) {
        check(expectedCount[b] == cfg->blocks[b].nsucc, where,
              "the block has a different number of successors than its terminator names");
        if (expectedCount[b] != cfg->blocks[b].nsucc) continue;
        for (uint8_t i = 0; i < cfg->blocks[b].nsucc; i++) {
            bool found = false;
            for (uint8_t j = 0; j < expectedCount[b]; j++) {
                if (expected[2 * b + j] == cfg->blocks[b].succ[i]) found = true;
            }
            check(found, where, "a successor the terminator does not name");
        }
    }

    uint8_t *entry = calloc(bc, 1);
    entry[0] = 1;
    for (int e = 0; e < (int)fn->exceptionCount; e++) {
        entry[cfg->blockAt[fn->exceptions[e].handler]] = 1;
    }
    if (fn->defaultOffsets != NULL) {
        for (int d = 0; d < (int)fn->defaultCount; d++) {
            entry[cfg->blockAt[fn->defaultOffsets[d]]] = 1;
        }
    }

    uint8_t *reachable = calloc(bc, 1);
    uint32_t *stack = malloc(sizeof(uint32_t) * bc);
    uint32_t top = 0;
    for (uint32_t b = 0; b < bc; b++) {
        if (entry[b] && !reachable[b]) { reachable[b] = 1; stack[top++] = b; }
    }
    while (top > 0) {
        uint32_t b = stack[--top];
        for (uint8_t i = 0; i < cfg->blocks[b].nsucc; i++) {
            uint32_t s = cfg->blocks[b].succ[i];
            if (reachable[s]) continue;
            reachable[s] = 1;
            stack[top++] = s;
        }
    }

    uint8_t *inRpo = calloc(bc, 1);
    check(cfg->rpoCount <= bc, where,
          "the reverse postorder is longer than the block list");
    for (uint32_t i = 0; i < cfg->rpoCount && i < bc; i++) {
        uint32_t b = cfg->rpo[i];
        check(b < bc, where, "the reverse postorder names a block out of range");
        if (b >= bc) continue;
        check(!inRpo[b], where, "a block appears twice in the reverse postorder");
        inRpo[b] = 1;
        check(cfg->blocks[b].rpoIndex == i, where,
              "rpoIndex disagrees with the block's position in the order");
    }
    for (uint32_t b = 0; b < bc; b++) {
        check(inRpo[b] == reachable[b], where,
              "the reverse postorder and reachability disagree about a block");
        check(inRpo[b] || cfg->blocks[b].rpoIndex == JAI_BLOCK_UNREACHED, where,
              "an unreachable block carries an rpoIndex");
    }

    uint8_t *mark = malloc(bc);
    for (uint32_t b = 0; b < bc; b++) {
        if (!reachable[b]) continue;
        for (uint8_t i = 0; i < cfg->blocks[b].nsucc; i++) {
            uint32_t s = cfg->blocks[b].succ[i];
            if (cfg->blocks[b].rpoIndex < cfg->blocks[s].rpoIndex) continue;
            check(reaches(cfg, s, b, mark, stack), where,
                  "an edge runs backwards in the order without lying on a cycle");
        }
    }

    for (uint32_t b = 0; b < bc; b++) {
        bool defined = depths[cfg->blocks[b].start] >= 0;
        for (uint32_t offset = cfg->blocks[b].start; offset < cfg->blocks[b].end;) {
            check((depths[offset] >= 0) == defined, where,
                  "a block's entry depth does not hold across the block");
            offset += (uint32_t)instructionWidth(chunk, (int)offset);
        }
    }

    for (uint32_t b = 0; b < bc; b++) {
        if (depths[cfg->blocks[b].start] < 0) continue;
        check(reachable[b], where,
              "the verifier reached a block this graph calls unreachable");
        if (entry[b]) continue;
        bool fromSomewhere = false;
        for (uint32_t p = 0; p < cfg->blocks[b].predCount; p++) {
            uint32_t a = cfg->preds[cfg->blocks[b].predFirst + p];
            if (depths[cfg->blocks[a].start] >= 0) fromSomewhere = true;
        }
        check(fromSomewhere, where,
              "a block the verifier reached has no predecessor the verifier reached");
    }

    for (uint32_t b = 0; b < bc; b++) {
        if (depths[cfg->blocks[b].start] < 0) continue;
        for (uint8_t i = 0; i < cfg->blocks[b].nsucc; i++) {
            check(depths[cfg->blocks[cfg->blocks[b].succ[i]].start] >= 0, where,
                  "a successor of a block the verifier reached was never reached");
        }
    }

    free(mark);
    free(expectedCount);
    free(expected);
    free(inRpo);
    free(stack);
    free(reachable);
    free(entry);
    free(leader);
    free(boundary);
    jaiChunkCfgFree(cfg);
    check(jaiAllocatedBytes() == heapBefore, where,
          "jaiChunkCfgFree did not return every byte jaiChunkCfg took");
    free(depths);
}

static void walkFunctions(const ObjFunction *fn, const char *where, int depth) {
    if (fn == NULL || depth > 64) return;
    checkFunction(fn, where);
    for (int i = 0; i < fn->chunk.constants.count; i++) {
        Value v = fn->chunk.constants.data[i];
        if (IS_FUNCTION(v)) walkFunctions(AS_FUNCTION(v), where, depth + 1);
    }
}

static char *readFile(const char *path, size_t *outLength) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 0) { fclose(f); return NULL; }
    char *buffer = malloc((size_t)size + 1);
    if (buffer == NULL) { fclose(f); return NULL; }
    size_t got = fread(buffer, 1, (size_t)size, f);
    fclose(f);
    buffer[got] = '\0';
    *outLength = got;
    return buffer;
}

static void checkFile(const char *path) {
    size_t length = 0;
    char *source = readFile(path, &length);
    if (source == NULL) return;
    gFiles++;

    char name[64];
    snprintf(name, sizeof name, "corpus%ld", gFiles);
    ObjModule *module = jaiModuleNew(jaiStringInternC(name), jaiStringInternC(path));
    jaiPushRoot(OBJ_VAL(module));

    CodegenOptions opts = jaiCodegenDefaults();
    ObjFunction *body = jaiCompileSource(source, length, path, module, &opts);
    if (body == NULL) {
        gUncompilable++;
    } else {
        jaiPushRoot(OBJ_VAL(body));
        walkFunctions(body, path, 0);
        jaiPopRoot();
    }
    jaiPopRoot();
    jaiDiagReset(&gDiags);
    free(source);
}

int main(int argc, char **argv) {
    jaiDiagInit(&gDiags);
    gDiags.colorOutput = false;
    gDiags.quiet = true;
    vm.optLevel = 2;
    jaiVMInit();
    jaiModulePathInit(".");
    if (!jaiLoadPrelude()) {
        fprintf(stderr, "FATAL: prelude failed to load\n");
        return 2;
    }

    if (argc > 1) {
        for (int i = 1; i < argc; i++) collect(argv[i]);
    } else {
        collect("lib");
        collect("tests");
        collect("packages");
    }
    qsort(gPaths, (size_t)gPathCount, sizeof *gPaths, comparePaths);

    printf("jaiChunkCfg over %d source files\n", gPathCount);
    for (int i = 0; i < gPathCount; i++) checkFile(gPaths[i]);

    printf("%ld compiled (%ld rejected by the front end), %ld functions, "
           "%ld blocks, %ld unverifiable chunks\n",
           gFiles - gUncompilable, gUncompilable, gFunctions, gBlocks,
           gUnverifiable);
    printf("%ld checks, %ld failures\n", gChecks, gFailures);
    if (gFunctions < 1000) {
        printf("  FAIL the corpus is too small to be a gate\n");
        return 1;
    }
    return gFailures == 0 ? 0 : 1;
}
