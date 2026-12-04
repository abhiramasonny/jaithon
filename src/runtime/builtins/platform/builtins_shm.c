// std.shm natives: POSIX shared memory segments with typed and atomic access, owner pids, and cross-process wait/wake on a 32-bit word.

#if !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#  include <mach-o/dyld.h>
#  if __has_include(<os/os_sync_wait_on_address.h>)
#    include <os/os_sync_wait_on_address.h>
#    define JAI_HAVE_OS_SYNC 1
#  endif
#else
#  include <linux/futex.h>
#  include <sys/syscall.h>
#endif

#include "runtime/builtins/text/builtins_str.h"
#include "runtime/runtime.h"
#include "vm/gc.h"

#define HEADER_MAGIC 0x4D485341u
#define HEADER_VERSION 1u
#define OWNER_SLOTS 13

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t size;
    uint64_t creatorPid;
    uint64_t owners[OWNER_SLOTS];
} Header;

typedef struct {
    int      fd;
    uint8_t *base;
    size_t   mapped;
    size_t   size;
    char     name[64];
} Segment;

#define HEADER_BYTES 128
_Static_assert(sizeof(Header) == HEADER_BYTES, "segment header is 128 bytes");

static pthread_mutex_t gTableLock = PTHREAD_MUTEX_INITIALIZER;
static Segment       **gTable;
static int             gTableCount;

static bool failWith(int err, Value *out) {
    *out = INT_VAL(-(int64_t)err);
    return true;
}

static bool failErrno(Value *out) { return failWith(errno, out); }

static int64_t addSegment(Segment *seg) {
    pthread_mutex_lock(&gTableLock);
    int slot = -1;
    for (int i = 0; i < gTableCount; i++)
        if (gTable[i] == NULL) { slot = i; break; }
    if (slot < 0) {
        Segment **grown = (Segment **)realloc(gTable, sizeof(Segment *) * (size_t)(gTableCount + 8));
        if (grown == NULL) {
            pthread_mutex_unlock(&gTableLock);
            return -1;
        }
        gTable = grown;
        for (int i = gTableCount; i < gTableCount + 8; i++) gTable[i] = NULL;
        slot = gTableCount;
        gTableCount += 8;
    }
    gTable[slot] = seg;
    pthread_mutex_unlock(&gTableLock);
    return slot + 1;
}

static Segment *findSegment(int64_t handle) {
    Segment *seg = NULL;
    pthread_mutex_lock(&gTableLock);
    if (handle >= 1 && handle <= gTableCount) seg = gTable[handle - 1];
    pthread_mutex_unlock(&gTableLock);
    return seg;
}

static bool segmentArg(Value v, const char *fnName, Segment **out) {
    int64_t handle;
    if (!jaiArgInt(v, 1, fnName, &handle)) return false;
    *out = findSegment(handle);
    if (*out == NULL)
        return jaiThrow(vm.cValueError, "%s(): %lld is not an open shared memory handle",
                        fnName, (long long)handle);
    return true;
}

static Header *headerOf(Segment *seg) { return (Header *)(void *)seg->base; }

static bool pidAlive(uint64_t pid) {
    if (pid == 0) return false;
    return kill((pid_t)pid, 0) == 0 || errno == EPERM;
}

static void addOwner(Segment *seg) {
    Header *h = headerOf(seg);
    uint64_t me = (uint64_t)getpid();
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < OWNER_SLOTS; i++) {
            uint64_t seen = __atomic_load_n(&h->owners[i], __ATOMIC_RELAXED);
            if (seen == me) return;
            if (seen == 0) {
                uint64_t zero = 0;
                if (__atomic_compare_exchange_n(&h->owners[i], &zero, me, false,
                                                __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                    return;
            }
        }
        for (int i = 0; i < OWNER_SLOTS; i++) {
            uint64_t seen = __atomic_load_n(&h->owners[i], __ATOMIC_RELAXED);
            if (seen != 0 && !pidAlive(seen))
                __atomic_compare_exchange_n(&h->owners[i], &seen, 0, false,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        }
    }
}

static void removeOwner(Segment *seg) {
    Header *h = headerOf(seg);
    uint64_t me = (uint64_t)getpid();
    for (int i = 0; i < OWNER_SLOTS; i++) {
        uint64_t seen = me;
        __atomic_compare_exchange_n(&h->owners[i], &seen, 0, false, __ATOMIC_ACQ_REL,
                                    __ATOMIC_RELAXED);
    }
}

static bool nShmOpen(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *nameText;
    int64_t size, mode;
    if (!jaiArgString(args[0], 1, "shm_open", &nameText)) return false;
    if (!jaiArgInt(args[1], 2, "shm_open", &size)) return false;
    if (!jaiArgInt(args[2], 3, "shm_open", &mode)) return false;
    if (nameText->length == 0 || nameText->length >= sizeof(((Segment *)0)->name) ||
        nameText->chars[0] != '/')
        return jaiThrow(vm.cValueError,
                        "shm_open(): the name must start with '/' and be under 64 bytes");
    if ((mode & 3) != 0 && (size <= 0 || size > ((int64_t)1 << 40)))
        return jaiThrow(vm.cValueError, "shm_open(): size %lld is out of range",
                        (long long)size);

    char name[64];
    memcpy(name, nameText->chars, nameText->length);
    name[nameText->length] = '\0';

    int base_mode = (int)(mode & 3);
    bool allowShared = (mode & 4) != 0;
    int fd = -1;
    bool fresh = false;
    if (base_mode >= 1) {
        fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) fresh = true;
        else if (errno != EEXIST || base_mode == 2) return failErrno(out);
    }
    if (!fresh) {
        fd = shm_open(name, O_RDWR, 0);
        if (fd < 0) return failErrno(out);
    }
    int fdFlags = fcntl(fd, F_GETFD);
    if (fdFlags >= 0) (void)fcntl(fd, F_SETFD, fdFlags | FD_CLOEXEC);

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int err = errno;
        close(fd);
        return failWith(err, out);
    }
    if (!fresh) {
        if (!allowShared && (st.st_uid != geteuid() || (st.st_mode & 077) != 0)) {
            close(fd);
            return failWith(EPERM, out);
        }
        for (int waited = 0; st.st_size == 0 && waited < 2000; waited++) {
            usleep(100);
            if (fstat(fd, &st) != 0) break;
        }
        if (st.st_size < (off_t)HEADER_BYTES) {
            close(fd);
            return failWith(EPROTO, out);
        }
    }
    size_t mapped = (size_t)st.st_size;
    if (fresh) {
        mapped = (size_t)size + HEADER_BYTES;
        if (ftruncate(fd, (off_t)mapped) != 0) {
            int err = errno;
            close(fd);
            shm_unlink(name);
            return failWith(err, out);
        }
    }

    void *mem = mmap(NULL, mapped, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        int err = errno;
        close(fd);
        if (fresh) shm_unlink(name);
        return failWith(err, out);
    }

    Header *h = (Header *)mem;
    uint64_t headerSize;
    if (fresh) {
        headerSize = (uint64_t)size;
        h->version = HEADER_VERSION;
        h->size = headerSize;
        h->creatorPid = (uint64_t)getpid();
        __atomic_store_n(&h->magic, HEADER_MAGIC, __ATOMIC_RELEASE);
    } else {
        uint32_t magic = __atomic_load_n(&h->magic, __ATOMIC_ACQUIRE);
        for (int waited = 0; magic != HEADER_MAGIC && waited < 2000; waited++) {
            usleep(100);
            magic = __atomic_load_n(&h->magic, __ATOMIC_ACQUIRE);
        }
        headerSize = __atomic_load_n(&h->size, __ATOMIC_RELAXED);
        if (magic != HEADER_MAGIC || headerSize > mapped - HEADER_BYTES) {
            munmap(mem, mapped);
            close(fd);
            return failWith(EPROTO, out);
        }
        if (base_mode != 0 && (uint64_t)size > headerSize) {
            munmap(mem, mapped);
            close(fd);
            return failWith(EINVAL, out);
        }
    }
    uint64_t limit = mapped - HEADER_BYTES;
    if (headerSize > limit) headerSize = limit;
    void *base = mem;

    Segment *seg = (Segment *)calloc(1, sizeof *seg);
    if (seg == NULL) {
        munmap(base, mapped);
        close(fd);
        return failWith(ENOMEM, out);
    }
    seg->fd = fd;
    seg->base = (uint8_t *)base;
    seg->mapped = mapped;
    seg->size = (size_t)headerSize;
    memcpy(seg->name, name, nameText->length + 1);
    addOwner(seg);

    int64_t handle = addSegment(seg);
    if (handle < 0) {
        munmap(base, mapped);
        close(fd);
        free(seg);
        return failWith(ENOMEM, out);
    }
    *out = INT_VAL(handle);
    return true;
}

static bool nShmClose(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t handle;
    if (!jaiArgInt(args[0], 1, "shm_close", &handle)) return false;
    Segment *seg = NULL;
    pthread_mutex_lock(&gTableLock);
    if (handle >= 1 && handle <= gTableCount) {
        seg = gTable[handle - 1];
        gTable[handle - 1] = NULL;
    }
    pthread_mutex_unlock(&gTableLock);
    if (seg != NULL) {
        removeOwner(seg);
        munmap(seg->base, seg->mapped);
        close(seg->fd);
        free(seg);
    }
    *out = INT_VAL(0);
    return true;
}

static bool nShmUnlink(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *nameText;
    if (!jaiArgString(args[0], 1, "shm_unlink", &nameText)) return false;
    if (nameText->length == 0 || nameText->length >= 64)
        return jaiThrow(vm.cValueError, "shm_unlink(): bad name");
    char name[64];
    memcpy(name, nameText->chars, nameText->length);
    name[nameText->length] = '\0';
    if (shm_unlink(name) != 0) return failErrno(out);
    *out = INT_VAL(0);
    return true;
}

static bool nShmSize(int argc, Value *args, Value *out) {
    (void)argc;
    Segment *seg;
    if (!segmentArg(args[0], "shm_size", &seg)) return false;
    *out = INT_VAL((int64_t)seg->size);
    return true;
}

static bool nShmCreatorPid(int argc, Value *args, Value *out) {
    (void)argc;
    Segment *seg;
    if (!segmentArg(args[0], "shm_creator_pid", &seg)) return false;
    *out = INT_VAL((int64_t)headerOf(seg)->creatorPid);
    return true;
}

static bool nShmOwners(int argc, Value *args, Value *out) {
    (void)argc;
    Segment *seg;
    if (!segmentArg(args[0], "shm_owners", &seg)) return false;
    ObjList *list = jaiListNew(OWNER_SLOTS);
    if (list == NULL) return false;
    for (int i = 0; i < OWNER_SLOTS; i++) {
        uint64_t pid = __atomic_load_n(&headerOf(seg)->owners[i], __ATOMIC_RELAXED);
        if (pid != 0) jaiListPush(list, INT_VAL((int64_t)pid));
    }
    *out = OBJ_VAL(list);
    return true;
}

static bool nShmReap(int argc, Value *args, Value *out) {
    (void)argc;
    Segment *seg;
    if (!segmentArg(args[0], "shm_reap", &seg)) return false;
    int live = 0;
    for (int i = 0; i < OWNER_SLOTS; i++) {
        uint64_t pid = __atomic_load_n(&headerOf(seg)->owners[i], __ATOMIC_RELAXED);
        if (pid == 0) continue;
        if (pidAlive(pid)) {
            live++;
            continue;
        }
        __atomic_compare_exchange_n(&headerOf(seg)->owners[i], &pid, 0, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    }
    *out = INT_VAL(live);
    return true;
}

static bool locate(const char *fnName, Value *args, size_t width, bool aligned,
                   uint8_t **ptr) {
    Segment *seg;
    int64_t offset;
    if (!segmentArg(args[0], fnName, &seg)) return false;
    if (!jaiArgInt(args[1], 2, fnName, &offset)) return false;
    if (offset < 0 || (uint64_t)offset > seg->size || width > seg->size - (uint64_t)offset)
        return jaiThrow(vm.cIndexError,
                        "%s(): offset %lld is out of range for a segment of %zu bytes",
                        fnName, (long long)offset, seg->size);
    if (aligned && (offset % (int64_t)width) != 0)
        return jaiThrow(vm.cValueError, "%s(): offset %lld is not %zu-byte aligned",
                        fnName, (long long)offset, width);
    *ptr = seg->base + HEADER_BYTES + offset;
    return true;
}

#define DEFINE_WORD_ACCESS(Suffix, Type, Wrap, Unwrap)                                      \
    static bool nShmLoad##Suffix(int argc, Value *args, Value *out) {                       \
        (void)argc;                                                                         \
        uint8_t *p;                                                                         \
        if (!locate("shm_load_" #Type, args, sizeof(Type), true, &p)) return false;         \
        Type v = __atomic_load_n((Type *)(void *)p, __ATOMIC_ACQUIRE);                              \
        *out = Wrap;                                                                        \
        return true;                                                                        \
    }                                                                                       \
    static bool nShmStore##Suffix(int argc, Value *args, Value *out) {                      \
        (void)argc;                                                                         \
        uint8_t *p;                                                                         \
        int64_t raw;                                                                        \
        if (!locate("shm_store_" #Type, args, sizeof(Type), true, &p)) return false;        \
        if (!jaiArgInt(args[2], 3, "shm_store_" #Type, &raw)) return false;                 \
        __atomic_store_n((Type *)(void *)p, (Type)raw, __ATOMIC_RELEASE);                           \
        *out = NULL_VAL;                                                                    \
        return true;                                                                        \
    }                                                                                       \
    static bool nShmAdd##Suffix(int argc, Value *args, Value *out) {                        \
        (void)argc;                                                                         \
        uint8_t *p;                                                                         \
        int64_t raw;                                                                        \
        if (!locate("shm_fetch_add_" #Type, args, sizeof(Type), true, &p)) return false;    \
        if (!jaiArgInt(args[2], 3, "shm_fetch_add_" #Type, &raw)) return false;             \
        Type v = __atomic_fetch_add((Type *)(void *)p, (Type)raw, __ATOMIC_ACQ_REL);                \
        *out = Wrap;                                                                        \
        return true;                                                                        \
    }                                                                                       \
    static bool nShmCas##Suffix(int argc, Value *args, Value *out) {                        \
        (void)argc;                                                                         \
        uint8_t *p;                                                                         \
        int64_t expected, desired;                                                          \
        if (!locate("shm_cas_" #Type, args, sizeof(Type), true, &p)) return false;          \
        if (!jaiArgInt(args[2], 3, "shm_cas_" #Type, &expected)) return false;              \
        if (!jaiArgInt(args[3], 4, "shm_cas_" #Type, &desired)) return false;               \
        Type want = (Type)expected;                                                         \
        *out = BOOL_VAL(__atomic_compare_exchange_n((Type *)(void *)p, &want, (Type)desired, false, \
                                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE));   \
        return true;                                                                        \
    }                                                                                       \
    static bool nShmRead##Suffix(int argc, Value *args, Value *out) {                       \
        (void)argc;                                                                         \
        uint8_t *p;                                                                         \
        if (!locate("shm_read_" #Type, args, sizeof(Type), true, &p)) return false;         \
        Type v;                                                                             \
        memcpy(&v, p, sizeof v);                                                            \
        *out = Wrap;                                                                        \
        return true;                                                                        \
    }                                                                                       \
    static bool nShmWrite##Suffix(int argc, Value *args, Value *out) {                      \
        (void)argc;                                                                         \
        uint8_t *p;                                                                         \
        int64_t raw;                                                                        \
        if (!locate("shm_write_" #Type, args, sizeof(Type), true, &p)) return false;        \
        if (!jaiArgInt(args[2], 3, "shm_write_" #Type, &raw)) return false;                 \
        Type v = (Type)raw;                                                                 \
        memcpy(p, &v, sizeof v);                                                            \
        *out = NULL_VAL;                                                                    \
        return true;                                                                        \
    }

typedef uint32_t u32;
typedef uint64_t u64;
DEFINE_WORD_ACCESS(U32, u32, INT_VAL((int64_t)v), 0)
DEFINE_WORD_ACCESS(U64, u64, INT_VAL((int64_t)v), 0)

static bool nShmReadF64(int argc, Value *args, Value *out) {
    (void)argc;
    uint8_t *p;
    if (!locate("shm_read_f64", args, 8, true, &p)) return false;
    double v;
    memcpy(&v, p, sizeof v);
    *out = FLOAT_VAL(v);
    return true;
}

static bool nShmWriteF64(int argc, Value *args, Value *out) {
    (void)argc;
    uint8_t *p;
    double v;
    if (!locate("shm_write_f64", args, 8, true, &p)) return false;
    if (!jaiArgNumber(args[2], 3, "shm_write_f64", &v)) return false;
    memcpy(p, &v, sizeof v);
    *out = NULL_VAL;
    return true;
}

bool jaiShmRange(Value handle, int64_t offset, int64_t count, const char *fnName, uint8_t **ptr) {
    Segment *seg;
    if (!segmentArg(handle, fnName, &seg)) return false;
    if (offset < 0 || count < 0 || (uint64_t)offset > seg->size ||
        (uint64_t)count > seg->size - (uint64_t)offset)
        return jaiThrow(vm.cIndexError, "%s(): range %lld+%lld is outside a segment of %zu bytes", fnName,
                        (long long)offset, (long long)count, seg->size);
    *ptr = seg->base + HEADER_BYTES + offset;
    return true;
}

static bool nShmReadBytes(int argc, Value *args, Value *out) {
    (void)argc;
    Segment *seg;
    int64_t offset, count;
    if (!segmentArg(args[0], "shm_read_bytes", &seg)) return false;
    if (!jaiArgInt(args[1], 2, "shm_read_bytes", &offset)) return false;
    if (!jaiArgInt(args[2], 3, "shm_read_bytes", &count)) return false;
    if (offset < 0 || count < 0 || (uint64_t)offset > seg->size ||
        (uint64_t)count > seg->size - (uint64_t)offset)
        return jaiThrow(vm.cIndexError,
                        "shm_read_bytes(): range %lld+%lld is outside a segment of %zu bytes",
                        (long long)offset, (long long)count, seg->size);
    ObjBytes *b = jaiBytesNew(seg->base + HEADER_BYTES + offset, (size_t)count);
    if (b == NULL) return false;
    *out = OBJ_VAL(b);
    return true;
}

static bool nShmWriteBytes(int argc, Value *args, Value *out) {
    (void)argc;
    Segment *seg;
    int64_t offset;
    if (!segmentArg(args[0], "shm_write_bytes", &seg)) return false;
    if (!jaiArgInt(args[1], 2, "shm_write_bytes", &offset)) return false;
    if (!IS_BYTES(args[2]))
        return jaiThrow(vm.cTypeError, "shm_write_bytes() argument 3: expected bytes, got %s",
                        jaiTypeNameStatic(args[2]));
    ObjBytes *b = AS_BYTES(args[2]);
    if (offset < 0 || (uint64_t)offset > seg->size || b->length > seg->size - (uint64_t)offset)
        return jaiThrow(vm.cIndexError,
                        "shm_write_bytes(): range %lld+%u is outside a segment of %zu bytes",
                        (long long)offset, b->length, seg->size);
    memcpy(seg->base + HEADER_BYTES + offset, b->data, b->length);
    *out = INT_VAL((int64_t)b->length);
    return true;
}

#if defined(__APPLE__)
extern int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeoutUs);
extern int __ulock_wake(uint32_t operation, void *addr, uint64_t wakeValue);

enum { ULOCK_COMPARE_AND_WAIT_SHARED = 3, ULOCK_WAKE_ALL = 0x100, ULOCK_NO_ERRNO = 0x01000000 };

static bool useUlock(void) {
    static int cached = -1;
    if (cached < 0) {
        bool forced = getenv("JAITHON_SHM_ULOCK") != NULL;
#if defined(JAI_HAVE_OS_SYNC)
        bool modern = false;
        if (__builtin_available(macOS 14.4, *)) modern = true;
        cached = (forced || !modern) ? 1 : 0;
#else
        cached = 1;
        (void)forced;
#endif
    }
    return cached == 1;
}
#endif

static int waitWord(uint32_t *addr, uint32_t expected, int64_t timeoutNs) {
    if (__atomic_load_n(addr, __ATOMIC_ACQUIRE) != expected) return 1;
    if (timeoutNs == 0) return 0;
#if defined(__APPLE__)
    if (useUlock()) {
        uint32_t us = 0;
        if (timeoutNs > 0) {
            int64_t rounded = (timeoutNs + 999) / 1000;
            us = rounded > (int64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)rounded;
        }
        int r = __ulock_wait(ULOCK_COMPARE_AND_WAIT_SHARED | ULOCK_NO_ERRNO, addr, expected, us);
        if (r >= 0) return 1;
        return r == -ETIMEDOUT ? 0 : 1;
    }
#if defined(JAI_HAVE_OS_SYNC)
    if (__builtin_available(macOS 14.4, *)) {
        int r;
        if (timeoutNs < 0)
            r = os_sync_wait_on_address(addr, expected, 4, OS_SYNC_WAIT_ON_ADDRESS_SHARED);
        else
            r = os_sync_wait_on_address_with_timeout(addr, expected, 4,
                                                     OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                                                     OS_CLOCK_MACH_ABSOLUTE_TIME,
                                                     (uint64_t)timeoutNs);
        if (r >= 0) return 1;
        return errno == ETIMEDOUT ? 0 : 1;
    }
#endif
    return 1;
#else
    struct timespec ts;
    struct timespec *tsPtr = NULL;
    if (timeoutNs > 0) {
        ts.tv_sec = (time_t)(timeoutNs / 1000000000);
        ts.tv_nsec = (long)(timeoutNs % 1000000000);
        tsPtr = &ts;
    }
    long r = syscall(SYS_futex, addr, FUTEX_WAIT, expected, tsPtr, NULL, 0);
    if (r == 0) return 1;
    return errno == ETIMEDOUT ? 0 : 1;
#endif
}

static void wakeWord(uint32_t *addr, int64_t count) {
#if defined(__APPLE__)
    bool all = count != 1;
    if (useUlock()) {
        (void)__ulock_wake(ULOCK_COMPARE_AND_WAIT_SHARED | ULOCK_NO_ERRNO |
                               (all ? ULOCK_WAKE_ALL : 0),
                           addr, 0);
        return;
    }
#if defined(JAI_HAVE_OS_SYNC)
    if (__builtin_available(macOS 14.4, *)) {
        if (all)
            (void)os_sync_wake_by_address_all(addr, 4, OS_SYNC_WAKE_BY_ADDRESS_SHARED);
        else
            (void)os_sync_wake_by_address_any(addr, 4, OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }
#endif
#else
    int n = count < 1 ? INT_MAX : (count > INT_MAX ? INT_MAX : (int)count);
    (void)syscall(SYS_futex, addr, FUTEX_WAKE, n, NULL, NULL, 0);
#endif
}

static bool nShmWaitU32(int argc, Value *args, Value *out) {
    (void)argc;
    uint8_t *p;
    int64_t expected, timeoutNs;
    if (!locate("shm_wait_u32", args, 4, true, &p)) return false;
    if (!jaiArgInt(args[2], 3, "shm_wait_u32", &expected)) return false;
    if (!jaiArgInt(args[3], 4, "shm_wait_u32", &timeoutNs)) return false;
    *out = BOOL_VAL(waitWord((uint32_t *)(void *)p, (uint32_t)expected, timeoutNs) != 0);
    return true;
}

static bool nShmWakeU32(int argc, Value *args, Value *out) {
    (void)argc;
    uint8_t *p;
    int64_t count;
    if (!locate("shm_wake_u32", args, 4, true, &p)) return false;
    if (!jaiArgInt(args[2], 3, "shm_wake_u32", &count)) return false;
    wakeWord((uint32_t *)(void *)p, count);
    *out = NULL_VAL;
    return true;
}

static bool nShmBuffer(int argc, Value *args, Value *out) {
    (void)argc;
    Segment *seg;
    if (!segmentArg(args[0], "shm_buffer", &seg)) return false;
    void *mem = mmap(NULL, seg->mapped, PROT_READ | PROT_WRITE, MAP_SHARED, seg->fd, 0);
    if (mem == MAP_FAILED)
        return jaiThrow(vm.cOSError, "shm_buffer(): cannot map %s: %s", seg->name, strerror(errno));
    JaiSharedBuffer *b = jaiSharedBufferAdopt(mem, seg->size + HEADER_BYTES, seg->mapped);
    if (b == NULL) {
        munmap(mem, seg->mapped);
        return jaiThrow(vm.cOSError, "shm_buffer(): out of memory");
    }
    *out = OBJ_VAL(jaiSharedNew(&b->base));
    return true;
}

static bool nShmPidAlive(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t pid;
    if (!jaiArgInt(args[0], 1, "shm_pid_alive", &pid)) return false;
    *out = BOOL_VAL(pid > 0 && pid <= INT_MAX && pidAlive((uint64_t)pid));
    return true;
}

static bool nSelfExe(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    char path[4096];
#if defined(__APPLE__)
    uint32_t size = sizeof path;
    if (_NSGetExecutablePath(path, &size) != 0)
        return jaiThrow(vm.cOSError, "self_exe(): the path is too long");
    char resolved[PATH_MAX];
    const char *final = realpath(path, resolved) != NULL ? resolved : path;
#else
    ssize_t n = readlink("/proc/self/exe", path, sizeof path - 1);
    if (n < 0) return jaiThrow(vm.cOSError, "self_exe(): %s", strerror(errno));
    path[n] = '\0';
    const char *final = path;
#endif
    ObjString *s = jaiStringNew(final, strlen(final));
    if (s == NULL) return false;
    *out = OBJ_VAL(s);
    return true;
}

void jaiRegisterShmPrimitives(void) {
    if (vm.builtins == NULL) return;

    jaiDefineNative("__prim__.shm_open", nShmOpen, 3, 3);
    jaiDefineNative("__prim__.shm_close", nShmClose, 1, 1);
    jaiDefineNative("__prim__.shm_unlink", nShmUnlink, 1, 1);
    jaiDefineNative("__prim__.shm_size", nShmSize, 1, 1);
    jaiDefineNative("__prim__.shm_creator_pid", nShmCreatorPid, 1, 1);
    jaiDefineNative("__prim__.shm_owners", nShmOwners, 1, 1);
    jaiDefineNative("__prim__.shm_reap", nShmReap, 1, 1);
    jaiDefineNative("__prim__.shm_read_u32", nShmReadU32, 2, 2);
    jaiDefineNative("__prim__.shm_write_u32", nShmWriteU32, 3, 3);
    jaiDefineNative("__prim__.shm_read_u64", nShmReadU64, 2, 2);
    jaiDefineNative("__prim__.shm_write_u64", nShmWriteU64, 3, 3);
    jaiDefineNative("__prim__.shm_read_f64", nShmReadF64, 2, 2);
    jaiDefineNative("__prim__.shm_write_f64", nShmWriteF64, 3, 3);
    jaiDefineNative("__prim__.shm_load_u32", nShmLoadU32, 2, 2);
    jaiDefineNative("__prim__.shm_store_u32", nShmStoreU32, 3, 3);
    jaiDefineNative("__prim__.shm_fetch_add_u32", nShmAddU32, 3, 3);
    jaiDefineNative("__prim__.shm_cas_u32", nShmCasU32, 4, 4);
    jaiDefineNative("__prim__.shm_load_u64", nShmLoadU64, 2, 2);
    jaiDefineNative("__prim__.shm_store_u64", nShmStoreU64, 3, 3);
    jaiDefineNative("__prim__.shm_fetch_add_u64", nShmAddU64, 3, 3);
    jaiDefineNative("__prim__.shm_cas_u64", nShmCasU64, 4, 4);
    jaiDefineNative("__prim__.shm_read_bytes", nShmReadBytes, 3, 3);
    jaiDefineNative("__prim__.shm_write_bytes", nShmWriteBytes, 3, 3);
    jaiDefineNative("__prim__.shm_wait_u32", nShmWaitU32, 4, 4);
    jaiDefineNative("__prim__.shm_wake_u32", nShmWakeU32, 3, 3);
    jaiDefineNative("__prim__.shm_buffer", nShmBuffer, 1, 1);
    jaiDefineNative("__prim__.shm_pid_alive", nShmPidAlive, 1, 1);
    jaiDefineNative("__prim__.self_exe", nSelfExe, 0, 0);
}
