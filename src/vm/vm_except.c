// Raising, reporting, unwinding and defer: everything between the faulting instruction and its handler.
#include <inttypes.h>

#include "vm/vm_internal.h"
#include "vm/trace/trace.h"
#include "common/diag.h"
#include "runtime/runtime.h"

void describeValue(Value v, char *buf, size_t size) {
    switch (jaiValueType(v)) {
    case VAL_NULL:  snprintf(buf, size, "null"); return;
    case VAL_BOOL:  snprintf(buf, size, "%s", AS_BOOL(v) ? "true" : "false"); return;
    case VAL_INT:   snprintf(buf, size, "%" PRId64, AS_INT(v)); return;
    case VAL_FLOAT: snprintf(buf, size, "%g", AS_FLOAT(v)); return;
    case VAL_OBJ:   break;
    }
    if (IS_STRING(v)) {
        ObjString *s = AS_STRING(v);
        int shown = (int)(s->length > 32 ? 32 : s->length);
        snprintf(buf, size, "'%.*s'%s", shown, s->chars,
                 s->length > 32 ? "..." : "");
        return;
    }
    snprintf(buf, size, "<%s>", jaiTypeNameStatic(v));
}

typedef struct {
    JaiFrameInfo *frames;
    int           count;
    char         *blob;
    size_t        blobSize;
} SavedTraceback;

static _Thread_local SavedTraceback sSavedTb;

void freeSavedTraceback(void) {
    JAI_FREE_ARRAY(JaiFrameInfo, sSavedTb.frames, sSavedTb.count);
    JAI_FREE_ARRAY(char, sSavedTb.blob, sSavedTb.blobSize);
    sSavedTb.frames = NULL;
    sSavedTb.blob = NULL;
    sSavedTb.count = 0;
    sSavedTb.blobSize = 0;
}

static JaiSpan frameSpan(const CallFrame *frame) {
    const Chunk *chunk = &frame->closure->fn->chunk;
    JaiSpan span = JAI_SPAN_NONE;
    if (chunk->code == NULL) return span;

    ptrdiff_t offset = frame->ip - chunk->code;
    if (offset > 0) offset--;
    if (offset < 0) offset = 0;
    if (offset > chunk->count) offset = chunk->count;

    uint32_t start = 0, end = 0;
    jaiChunkSpanAt(chunk, (int)offset, &start, &end);
    span.start = start;
    span.end = end;
    span.file = chunk->sourceFileId;
    return span;
}

static const char *frameFunctionName(const CallFrame *frame) {
    ObjFunction *fn = frame->closure->fn;
    if (fn == NULL) return "<script>";
    if (fn->qualifiedName != NULL) return fn->qualifiedName->chars;
    if (fn->name != NULL) return fn->name->chars;
    return "<script>";
}

static const char *frameModulePath(const CallFrame *frame) {
    if (frame->module != NULL && frame->module->path != NULL) {
        return frame->module->path->chars;
    }
    if (frame->module != NULL && frame->module->name != NULL) {
        return frame->module->name->chars;
    }
    return "<unknown>";
}

JaiFrameInfo *jaiBuildTraceback(int *outCount) {
    int n = vm.frameCount;
    if (outCount != NULL) *outCount = n;
    if (n <= 0) return NULL;

    JaiFrameInfo *frames = JAI_ALLOC(JaiFrameInfo, n);
    for (int i = 0; i < n; i++) {
        const CallFrame *frame = &vm.frames[i];
        frames[i].functionName = frameFunctionName(frame);
        frames[i].modulePath = frameModulePath(frame);
        frames[i].span = frameSpan(frame);
    }
    return frames;
}

static void captureTraceback(void) {
    freeSavedTraceback();
    int n = vm.frameCount;
    if (n <= 0) return;

    size_t bytes = 0;
    for (int i = 0; i < n; i++) {
        bytes += strlen(frameFunctionName(&vm.frames[i])) + 1;
        bytes += strlen(frameModulePath(&vm.frames[i])) + 1;
    }

    char *blob = JAI_ALLOC(char, bytes);
    JaiFrameInfo *frames = JAI_ALLOC(JaiFrameInfo, n);
    size_t at = 0;
    for (int i = 0; i < n; i++) {
        const CallFrame *frame = &vm.frames[i];
        const char *fnName = frameFunctionName(frame);
        const char *modPath = frameModulePath(frame);

        size_t fnLen = strlen(fnName) + 1;
        memcpy(blob + at, fnName, fnLen);
        frames[i].functionName = blob + at;
        at += fnLen;

        size_t modLen = strlen(modPath) + 1;
        memcpy(blob + at, modPath, modLen);
        frames[i].modulePath = blob + at;
        at += modLen;

        frames[i].span = frameSpan(frame);
    }

    sSavedTb.frames = frames;
    sSavedTb.count = n;
    sSavedTb.blob = blob;
    sSavedTb.blobSize = bytes;
}

bool jaiThrowValue(Value exception) {
    vm.pendingException = exception;
    vm.hasException = true;
    return false;
}

bool jaiThrow(ObjClass *klass, const char *fmt, ...) {
    char message[512];
    va_list ap;
    va_start(ap, fmt);
    int written = vsnprintf(message, sizeof message, fmt, ap);
    va_end(ap);
    if (written < 0) message[0] = '\0';

    ObjClass *target = klass;
    if (target == NULL) target = vm.cRuntimeError;
    if (target == NULL) target = vm.cError;

    if (target == NULL) {
        ObjString *text = jaiStringNew(message, strlen(message));
        return jaiThrowValue(text != NULL ? OBJ_VAL(text) : NULL_VAL);
    }
    return jaiThrowValue(jaiMakeException(target, message));
}

void jaiClearException(void) {
    vm.hasException = false;
    vm.pendingException = NULL_VAL;
    freeSavedTraceback();
}

static const char *exceptionMessage(Value exception) {
    if (!IS_INSTANCE(exception)) return NULL;
    ObjInstance *inst = AS_INSTANCE(exception);
    if (inst->klass == NULL || vm.strMessage == NULL) return NULL;
    int slot = jaiClassFieldSlot(inst->klass, vm.strMessage);
    if (slot < 0 || slot >= (int)inst->fieldCount) return NULL;
    Value v = inst->fields[slot];
    return IS_STRING(v) ? AS_CSTRING(v) : NULL;
}

static const char *exceptionTypeName(Value exception) {
    if (IS_INSTANCE(exception)) {
        ObjClass *k = AS_INSTANCE(exception)->klass;
        if (k != NULL && k->name != NULL) return k->name->chars;
        return "Error";
    }
    if (IS_CLASS(exception) && AS_CLASS(exception)->name != NULL) {
        return AS_CLASS(exception)->name->chars;
    }
    return jaiTypeNameStatic(exception);
}

void jaiReportUncaught(Value exception) {
    char fallback[256];
    const char *message = exceptionMessage(exception);
    if (message == NULL) {
        describeValue(exception, fallback, sizeof fallback);
        message = fallback;
    }

    bool ownFrames = false;
    JaiFrameInfo *frames = sSavedTb.frames;
    int count = sSavedTb.count;
    if (frames == NULL) {
        frames = jaiBuildTraceback(&count);
        ownFrames = true;
    }

    jaiPrintTraceback(stderr, frames, count, exceptionTypeName(exception),
                      message, gDiags.colorOutput);

    if (ownFrames) JAI_FREE_ARRAY(JaiFrameInfo, frames, count);
    freeSavedTraceback();
}

void jaiDescribeUncaught(Value exception, char **type, char **message,
                         char **traceback) {
    char fallback[256];
    const char *text = exceptionMessage(exception);
    if (text == NULL) {
        describeValue(exception, fallback, sizeof fallback);
        text = fallback;
    }
    *type = strdup(exceptionTypeName(exception));
    *message = strdup(text);

    bool ownFrames = false;
    JaiFrameInfo *frames = sSavedTb.frames;
    int count = sSavedTb.count;
    if (frames == NULL) {
        frames = jaiBuildTraceback(&count);
        ownFrames = true;
    }
    char *buf = NULL;
    size_t len = 0;
    FILE *out = open_memstream(&buf, &len);
    if (out != NULL) {
        jaiPrintTraceback(out, frames, count, *type, *message, false);
        fclose(out);
    }
    *traceback = buf != NULL ? buf : strdup("");
    if (ownFrames) JAI_FREE_ARRAY(JaiFrameInfo, frames, count);
    freeSavedTraceback();
}

// A thunk named `defer` comes from bytecode compiled before defer bodies became closures; it runs on the definer's slot window.
static bool callDeferred(CallFrame *definer, Value deferred) {
    if (!IS_CLOSURE(deferred) ||
        !jaiFunctionIsDeferThunk(AS_CLOSURE(deferred)->fn)) {
        Value ignored;
        return jaiCallValue(deferred, 0, NULL, &ignored);
    }

    ObjClosure *thunk = AS_CLOSURE(deferred);
    Value *base = vm.stackTop;
    if (!ensureRoom(base, (int)thunk->fn->maxSlots + JAI_FRAME_SLACK)) return false;

    int frameBase = vm.frameCount;
    if (!pushFrame(thunk, definer->slots)) return false;
    vm.frames[vm.frameCount - 1].base = base;

    JaiRunResult result = run(frameBase);
    vm.stackTop = base;
    return result == JAI_RUN_OK;
}

bool runFrameDefers(CallFrame *frame) {
    if (vm.defers.count <= frame->deferBase) return true;

    bool ok = true;
    bool hadException = vm.hasException;
    Value carried = vm.pendingException;
    jaiGCPushRoot(carried);

    while (vm.defers.count > frame->deferBase) {
        Value deferred = vm.defers.data[--vm.defers.count];
        if (!valueIsCallable(deferred)) continue;
        vm.hasException = false;
        if (!callDeferred(frame, deferred)) {
            hadException = true;
            jaiGCPopRoot();
            carried = vm.pendingException;
            jaiGCPushRoot(carried);
            ok = false;
        }
    }

    jaiGCPopRoot();
    vm.hasException = hadException;
    vm.pendingException = carried;
    return ok || !hadException;
}

static bool handlerMatches(ObjFunction *fn, uint32_t typeConst, Value exception) {
    if (typeConst == JAI_HANDLER_CATCH_ALL || typeConst == JAI_HANDLER_FINALLY) {
        return true;
    }
    if (typeConst >= (uint32_t)fn->chunk.constants.count) return false;
    Value expected = fn->chunk.constants.data[typeConst];

    ObjClass *actual = NULL;
    if (IS_INSTANCE(exception)) actual = AS_INSTANCE(exception)->klass;
    else if (IS_CLASS(exception)) actual = AS_CLASS(exception);

    if (IS_TUPLE(expected)) {
        ObjTuple *t = AS_TUPLE(expected);
        for (uint32_t i = 0; i < t->count; i++) {
            if (IS_CLASS(t->items[i]) &&
                jaiClassIsSubclassOf(actual, AS_CLASS(t->items[i]))) {
                return true;
            }
        }
        return false;
    }
    if (IS_CLASS(expected)) return jaiClassIsSubclassOf(actual, AS_CLASS(expected));
    if (IS_STRING(expected)) {
        Value klass;
        ObjString *name = AS_STRING(expected);
        // An untyped catch compiles to a handler on `any`, the spelling of the catch-all.
        if (name->length == 3 && memcmp(name->chars, "any", 3) == 0) return true;
        CallFrame *frame = topFrame();
        if ((frame != NULL && frame->module != NULL &&
             jaiModuleGet(frame->module, name, &klass)) ||
            (vm.builtins != NULL && jaiModuleGet(vm.builtins, name, &klass))) {
            return IS_CLASS(klass) && jaiClassIsSubclassOf(actual, AS_CLASS(klass));
        }
        return false;
    }
    return false;
}

void popFrameForUnwind(void) {
    CallFrame *frame = &vm.frames[vm.frameCount - 1];
    // The result site's chunk is kept alive only by the frame being discarded.
    sResultSite.ic = NULL;
    (void)runFrameDefers(frame);
    closeUpvalues(frame->base);
    if (vm.handlers.count > frame->handlerBase) vm.handlers.count = frame->handlerBase;
    if (vm.defers.count > frame->deferBase) vm.defers.count = frame->deferBase;
    dropFinallyFrom(vm.frameCount - 1);
    if (frame->closure->fn->flags & FN_TRACE) jaiTraceLeave(frame->closure->fn);
    vm.stackTop = frame->base;
    vm.frameCount--;
}

void dropFinallyFrom(int frameIndex) {
    while (vm.finallyPending.count > 0 &&
           vm.finallyPending.data[vm.finallyPending.count - 1].frameIndex >= frameIndex) {
        vm.finallyPending.count--;
    }
}

// A finally block that starts past `offset` cannot be the one running there.
static PendingFinally *runningFinally(int frameIndex, uint32_t offset) {
    dropFinallyFrom(frameIndex + 1);
    while (vm.finallyPending.count > 0) {
        PendingFinally *top = &vm.finallyPending.data[vm.finallyPending.count - 1];
        if (top->frameIndex != frameIndex) return NULL;
        if (top->handlerOffset <= offset) return top;
        vm.finallyPending.count--;
    }
    return NULL;
}

void enterFinallyBlock(uint32_t pushOffset) {
    PendingFinally *outer = runningFinally(vm.frameCount - 1, pushOffset);
    if (outer != NULL) outer->innerOpen++;
}

PendingFinally *finallyEndedHere(void) {
    CallFrame *frame = &vm.frames[vm.frameCount - 1];
    uint32_t at = (uint32_t)(frame->ip - frameChunk(frame)->code) - 1;
    PendingFinally *running = runningFinally(vm.frameCount - 1, at);
    if (running == NULL) return NULL;
    if (running->innerOpen > 0) {
        running->innerOpen--;
        return NULL;
    }
    vm.finallyPending.count--;
    return running;
}

static void enterHandler(int frameIndex, uint32_t handlerOffset, Value *restoreTop,
                         uint32_t finallyStart) {
    while (vm.frameCount > frameIndex + 1) popFrameForUnwind();

    CallFrame *frame = &vm.frames[frameIndex];
    vm.stackTop = restoreTop;
    frame->ip = frameChunk(frame)->code + handlerOffset;

    vm.hasException = false;
    PendingFinally *outer = runningFinally(frameIndex, handlerOffset);
    if (finallyStart == UINT32_MAX) return;
    if (outer != NULL && outer->innerOpen > 0 && finallyStart > outer->handlerOffset) outer->innerOpen--;
    PendingFinally pending = {vm.pendingException, handlerOffset, frameIndex, 0};
    JAI_VEC_PUSH(PendingFinally, &vm.finallyPending, pending);
}

// A finally also has a table entry, for the same code; the handler is the one that rethrows at its end.
static bool staticIsInside(const ExceptionEntry *e, const ExcHandler *h) {
    if (e->handler == h->handlerOffset) return false;
    if (h->handlerOffset <= h->start) return false;
    return e->start > h->start || (e->start == h->start && e->end <= h->handlerOffset);
}

bool unwindToHandler(int base, uint32_t throwOffset) {
    Value exception = vm.pendingException;
    bool haveOffset = true;

    captureTraceback();

    while (vm.frameCount > base) {
        int frameIndex = vm.frameCount - 1;
        CallFrame *frame = &vm.frames[frameIndex];
        ObjFunction *fn = frame->closure->fn;

        uint32_t offset = throwOffset;
        if (!haveOffset) {
            ptrdiff_t at = frame->ip - fn->chunk.code;
            if (at > 0) at--;
            offset = (uint32_t)(at < 0 ? 0 : at);
        }

        int dynamic = -1;
        for (int i = vm.handlers.count - 1; i >= frame->handlerBase; i--) {
            ExcHandler *h = &vm.handlers.data[i];
            if (h->frameIndex != frameIndex) continue;
            if (!jaiHandlerGuards(h, offset)) continue;
            if (!handlerMatches(fn, h->typeConst, exception)) continue;
            dynamic = i;
            break;
        }

        const ExceptionEntry *best = NULL;
        for (uint16_t i = 0; i < fn->exceptionCount; i++) {
            const ExceptionEntry *e = &fn->exceptions[i];
            if (offset < e->start || offset >= e->end) continue;
            if (!handlerMatches(fn, e->typeConst, exception)) continue;
            if (best == NULL || (e->end - e->start) < (best->end - best->start)) {
                best = e;
            }
        }
        if (best != NULL && dynamic >= 0 &&
            !staticIsInside(best, &vm.handlers.data[dynamic])) {
            best = NULL;
        }

        if (best != NULL) {
            Value *restore = frame->slots + frameWindowSize(fn);
            int keep = frame->handlerBase;
            for (int i = frame->handlerBase; i < vm.handlers.count; i++) {
                if (jaiHandlerGuards(&vm.handlers.data[i], best->handler)) keep = i + 1;
            }
            vm.handlers.count = keep;
            enterHandler(frameIndex, best->handler, restore, UINT32_MAX);
            freeSavedTraceback();
            return true;
        }
        if (dynamic >= 0) {
            ExcHandler *h = &vm.handlers.data[dynamic];
            uint32_t handlerOffset = h->handlerOffset;
            Value *restore = h->stackTop;
            uint32_t finallyStart = h->typeConst == JAI_HANDLER_FINALLY ? h->start : UINT32_MAX;
            vm.handlers.count = dynamic;
            enterHandler(frameIndex, handlerOffset, restore, finallyStart);
            freeSavedTraceback();
            return true;
        }

        popFrameForUnwind();
        haveOffset = false;
        exception = vm.pendingException;
    }

    vm.hasException = true;
    vm.pendingException = exception;
    return false;
}
