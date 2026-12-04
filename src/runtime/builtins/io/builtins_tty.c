// Terminals: isatty, cbreak and raw mode with restore at exit, readiness polling and raw descriptor reads, and a pty pair for headless tests.

#if !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE
#endif
#ifndef _XOPEN_SOURCE
#  define _XOPEN_SOURCE 600
#endif

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdlib.h>
#include <termios.h>
#include <unistd.h>

#include "runtime/runtime.h"
#include "runtime/builtins/io/builtins_io.h"

#define TTY_SLOTS 16
#define TTY_CBREAK 1
#define TTY_RAW 2

static struct termios sSaved[TTY_SLOTS];
static bool sHaveSaved[TTY_SLOTS];
static bool sExitHooked;

static void restoreAll(void) {
    for (int fd = 0; fd < TTY_SLOTS; fd++) {
        if (sHaveSaved[fd]) {
            (void)tcsetattr(fd, TCSANOW, &sSaved[fd]);
            sHaveSaved[fd] = false;
        }
    }
}

static bool fdOf(Value v, int index, const char *fnName, int *out) {
    if (IS_FILE(v)) {
        ObjFile *f = AS_FILE(v);
        if (f->closed || f->handle == NULL) {
            return jaiThrow(vm.cIOError, "%s(): the file is closed", fnName);
        }
        *out = fileno(f->handle);
        return true;
    }
    int64_t n = 0;
    if (!jaiArgInt(v, index, fnName, &n)) return false;
    if (n < 0 || n > 1 << 20) {
        return jaiThrow(vm.cValueError, "%s(): %lld is not a descriptor", fnName, (long long)n);
    }
    *out = (int)n;
    return true;
}

static bool nIsatty(int argc, Value *args, Value *out) {
    (void)argc;
    int fd;
    if (!fdOf(args[0], 1, "isatty", &fd)) return false;
    *out = BOOL_VAL(isatty(fd) == 1);
    return true;
}

static bool nTtyMode(int argc, Value *args, Value *out) {
    (void)argc;
    int fd;
    int64_t mode;
    if (!fdOf(args[0], 1, "tty_mode", &fd)) return false;
    if (!jaiArgInt(args[1], 2, "tty_mode", &mode)) return false;
    if (fd >= TTY_SLOTS) {
        return jaiThrow(vm.cValueError, "tty_mode(): descriptor %d is above %d", fd, TTY_SLOTS - 1);
    }
    struct termios now;
    if (tcgetattr(fd, &now) != 0) {
        return jaiThrow(vm.cOSError, "tty_mode(): %s", strerror(errno));
    }
    if (!sHaveSaved[fd]) {
        sSaved[fd] = now;
        sHaveSaved[fd] = true;
    }
    if (!sExitHooked) {
        sExitHooked = true;
        (void)atexit(restoreAll);
    }
    struct termios next = sSaved[fd];
    if (mode == TTY_RAW) {
        cfmakeraw(&next);
    } else if (mode == TTY_CBREAK) {
        next.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
        next.c_cc[VMIN] = 1;
        next.c_cc[VTIME] = 0;
    }
    if (tcsetattr(fd, TCSANOW, &next) != 0) {
        return jaiThrow(vm.cOSError, "tty_mode(): %s", strerror(errno));
    }
    *out = BOOL_VAL(true);
    return true;
}

static bool nTtyRestore(int argc, Value *args, Value *out) {
    (void)argc;
    int fd;
    if (!fdOf(args[0], 1, "tty_restore", &fd)) return false;
    bool restored = false;
    if (fd < TTY_SLOTS && sHaveSaved[fd]) {
        restored = tcsetattr(fd, TCSANOW, &sSaved[fd]) == 0;
        sHaveSaved[fd] = false;
    }
    *out = BOOL_VAL(restored);
    return true;
}

static bool nFdPoll(int argc, Value *args, Value *out) {
    (void)argc;
    int fd;
    int64_t timeout;
    if (!fdOf(args[0], 1, "fd_poll", &fd)) return false;
    if (!jaiArgInt(args[1], 2, "fd_poll", &timeout)) return false;
    struct pollfd p = {.fd = fd, .events = POLLIN, .revents = 0};
    int ready;
    do {
        ready = poll(&p, 1, (int)timeout);
    } while (ready < 0 && errno == EINTR);
    if (ready < 0) return jaiThrow(vm.cOSError, "fd_poll(): %s", strerror(errno));
    *out = BOOL_VAL(ready > 0 && (p.revents & (POLLIN | POLLHUP)) != 0);
    return true;
}

static bool nFdRead(int argc, Value *args, Value *out) {
    (void)argc;
    int fd;
    int64_t count;
    if (!fdOf(args[0], 1, "fd_read", &fd)) return false;
    if (!jaiArgInt(args[1], 2, "fd_read", &count)) return false;
    if (count < 0 || count > 1 << 20) {
        return jaiThrow(vm.cValueError, "fd_read(): count must be 0 to 1048576");
    }
    uint8_t *buffer = JAI_ALLOC(uint8_t, (size_t)count + 1);
    ssize_t got;
    do {
        got = read(fd, buffer, (size_t)count);
    } while (got < 0 && errno == EINTR);
    int err = errno;
    ObjBytes *result = jaiBytesNew(buffer, got > 0 ? (size_t)got : 0);
    JAI_FREE_ARRAY(uint8_t, buffer, (size_t)count + 1);
    if (got < 0 && err != EAGAIN && err != EIO) {
        return jaiThrow(vm.cOSError, "fd_read(): %s", strerror(err));
    }
    *out = OBJ_VAL(result);
    return true;
}

static bool nFdWrite(int argc, Value *args, Value *out) {
    (void)argc;
    int fd;
    if (!fdOf(args[0], 1, "fd_write", &fd)) return false;
    const uint8_t *data;
    size_t length;
    if (IS_BYTES(args[1])) {
        data = AS_BYTES(args[1])->data;
        length = AS_BYTES(args[1])->length;
    } else if (IS_STRING(args[1])) {
        data = (const uint8_t *)AS_STRING(args[1])->chars;
        length = AS_STRING(args[1])->length;
    } else {
        return jaiThrow(vm.cTypeError, "fd_write() argument 2: expected bytes or str, got %s",
                        jaiTypeNameStatic(args[1]));
    }
    size_t done = 0;
    while (done < length) {
        ssize_t n = write(fd, data + done, length - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return jaiThrow(vm.cOSError, "fd_write(): %s", strerror(errno));
        }
        done += (size_t)n;
    }
    *out = INT_VAL((int64_t)length);
    return true;
}

static bool nFdClose(int argc, Value *args, Value *out) {
    (void)argc;
    int fd;
    if (!fdOf(args[0], 1, "fd_close", &fd)) return false;
    if (fd < TTY_SLOTS) sHaveSaved[fd] = false;
    *out = BOOL_VAL(close(fd) == 0);
    return true;
}

static bool nOpenPty(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    int master = posix_openpt(O_RDWR | O_NOCTTY);
    if (master < 0) return jaiThrow(vm.cOSError, "openpty(): %s", strerror(errno));
    if (grantpt(master) != 0 || unlockpt(master) != 0) {
        int err = errno;
        close(master);
        return jaiThrow(vm.cOSError, "openpty(): %s", strerror(err));
    }
    const char *name = ptsname(master);
    int slave = name != NULL ? open(name, O_RDWR | O_NOCTTY) : -1;
    if (slave < 0) {
        int err = errno;
        close(master);
        return jaiThrow(vm.cOSError, "openpty(): %s", strerror(err));
    }
    ObjList *pair = jaiListNew(2);
    jaiGCPushRoot(OBJ_VAL(pair));
    jaiListPush(pair, INT_VAL(master));
    jaiListPush(pair, INT_VAL(slave));
    jaiGCPopRoot();
    *out = OBJ_VAL(pair);
    return true;
}

void jaiRegisterTtyPrimitives(void) {
    jaiDefineNative("__prim__.os_isatty", nIsatty, 1, 1);
    jaiDefineNative("__prim__.os_tty_mode", nTtyMode, 2, 2);
    jaiDefineNative("__prim__.os_tty_restore", nTtyRestore, 1, 1);
    jaiDefineNative("__prim__.os_fd_poll", nFdPoll, 2, 2);
    jaiDefineNative("__prim__.os_fd_read", nFdRead, 2, 2);
    jaiDefineNative("__prim__.os_fd_write", nFdWrite, 2, 2);
    jaiDefineNative("__prim__.os_fd_close", nFdClose, 1, 1);
    jaiDefineNative("__prim__.os_openpty", nOpenPty, 0, 0);
}
