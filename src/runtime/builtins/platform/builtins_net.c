// std.net natives: BSD sockets, address resolution and a kqueue/epoll poller. Failures return -errno as an int.

#if !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE
#endif

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <limits.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#  include <sys/event.h>
#else
#  include <sys/epoll.h>
#endif

#include "runtime/runtime.h"
#include "vm/gc.h"

#if defined(MSG_NOSIGNAL)
#  define SEND_FLAGS MSG_NOSIGNAL
#else
#  define SEND_FLAGS 0
#endif

enum { EV_READABLE = 1, EV_WRITABLE = 2, EV_HUP = 4, EV_FAULT = 8 };

#define MAX_RECV (1 << 28)
#define GAI_BASE 100000

typedef struct {
    struct sockaddr_storage storage;
    socklen_t               length;
} Address;

static _Thread_local uint8_t *gScratch;
static _Thread_local size_t   gScratchSize;

static int64_t nowNs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static bool failWith(int err, Value *out) {
    *out = INT_VAL(-(int64_t)err);
    return true;
}

static bool failErrno(Value *out) { return failWith(errno, out); }

static uint8_t *scratch(size_t size) {
    if (size > gScratchSize) {
        size_t grown = gScratchSize == 0 ? 65536 : gScratchSize;
        while (grown < size) grown *= 2;
        uint8_t *fresh = (uint8_t *)realloc(gScratch, grown);
        if (fresh == NULL) return NULL;
        gScratch = fresh;
        gScratchSize = grown;
    }
    return gScratch;
}

static bool copyText(Value v, int index, const char *fnName, char *buffer,
                     size_t capacity) {
    ObjString *s;
    if (!jaiArgString(v, index, fnName, &s)) return false;
    if (s->length >= capacity)
        return jaiThrow(vm.cValueError, "%s() argument %d: text is too long",
                        fnName, index);
    memcpy(buffer, s->chars, s->length);
    buffer[s->length] = '\0';
    return true;
}

static bool dataArg(Value v, int index, const char *fnName, ObjBytes **out) {
    if (!IS_BYTES(v))
        return jaiThrow(vm.cTypeError, "%s() argument %d: expected bytes, got %s",
                        fnName, index, jaiTypeNameStatic(v));
    *out = AS_BYTES(v);
    return true;
}

static int gaiToError(int code) {
    return -(GAI_BASE + (code < 0 ? -code : code));
}

static bool nNetStrerror(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t code;
    if (!jaiArgInt(args[0], 1, "net_strerror", &code)) return false;
    if (code < 0) code = -code;
    const char *text;
    if (code >= GAI_BASE) {
        int gai = (int)(code - GAI_BASE);
#if !defined(__APPLE__)
        gai = -gai;
#endif
        text = gai_strerror(gai);
    } else {
        text = strerror((int)code);
    }
    ObjString *s = jaiStringNew(text, strlen(text));
    if (s == NULL) return false;
    *out = OBJ_VAL(s);
    return true;
}

static bool nNetErrorKind(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t code;
    if (!jaiArgInt(args[0], 1, "net_error_kind", &code)) return false;
    if (code < 0) code = -code;
    int kind = 0;
    if (code >= GAI_BASE) kind = 4;
    else if (code == EAGAIN || code == EWOULDBLOCK || code == EINPROGRESS) kind = 1;
    else if (code == ETIMEDOUT) kind = 2;
    else if (code == ECONNREFUSED || code == ECONNRESET || code == ECONNABORTED ||
             code == EPIPE || code == ENOTCONN)
        kind = 3;
    else if (code == EADDRINUSE || code == EADDRNOTAVAIL) kind = 4;
    *out = INT_VAL(kind);
    return true;
}

static int socketFamily(int fd) {
    struct sockaddr_storage ss;
    socklen_t len = sizeof ss;
    if (getsockname(fd, (struct sockaddr *)&ss, &len) != 0) return -1;
    return ss.ss_family;
}

static int fillAddress(Address *a, int family, const char *host, int port) {
    memset(a, 0, sizeof *a);
    if (port < 0 || port > 65535) return -EINVAL;
    if (host[0] == '\0') {
        if (family == AF_INET6) {
            struct sockaddr_in6 *s = (struct sockaddr_in6 *)(void *)&a->storage;
            s->sin6_family = AF_INET6;
            s->sin6_addr = in6addr_any;
            s->sin6_port = htons((uint16_t)port);
            a->length = sizeof *s;
        } else {
            struct sockaddr_in *s = (struct sockaddr_in *)(void *)&a->storage;
            s->sin_family = AF_INET;
            s->sin_addr.s_addr = htonl(INADDR_ANY);
            s->sin_port = htons((uint16_t)port);
            a->length = sizeof *s;
        }
        return 0;
    }
    if (family != AF_INET6) {
        struct sockaddr_in *s = (struct sockaddr_in *)(void *)&a->storage;
        if (inet_pton(AF_INET, host, &s->sin_addr) == 1) {
            s->sin_family = AF_INET;
            s->sin_port = htons((uint16_t)port);
            a->length = sizeof *s;
            return 0;
        }
    }
    if (family != AF_INET) {
        struct sockaddr_in6 *s = (struct sockaddr_in6 *)(void *)&a->storage;
        if (strchr(host, '%') == NULL && inet_pton(AF_INET6, host, &s->sin6_addr) == 1) {
            s->sin6_family = AF_INET6;
            s->sin6_port = htons((uint16_t)port);
            a->length = sizeof *s;
            return 0;
        }
    }
    struct addrinfo hints;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = family == 0 ? AF_UNSPEC : family;
    struct addrinfo *found = NULL;
    int rc = getaddrinfo(host, NULL, &hints, &found);
    if (rc != 0) return gaiToError(rc);
    memcpy(&a->storage, found->ai_addr, found->ai_addrlen);
    a->length = (socklen_t)found->ai_addrlen;
    freeaddrinfo(found);
    if (a->storage.ss_family == AF_INET)
        ((struct sockaddr_in *)(void *)&a->storage)->sin_port = htons((uint16_t)port);
    else
        ((struct sockaddr_in6 *)(void *)&a->storage)->sin6_port = htons((uint16_t)port);
    return 0;
}

static bool addressText(const struct sockaddr *sa, char *host, size_t capacity,
                        int *port) {
    if (sa->sa_family == AF_INET) {
        const struct sockaddr_in *s = (const struct sockaddr_in *)(const void *)sa;
        *port = ntohs(s->sin_port);
        return inet_ntop(AF_INET, &s->sin_addr, host, (socklen_t)capacity) != NULL;
    }
    if (sa->sa_family == AF_INET6) {
        const struct sockaddr_in6 *s = (const struct sockaddr_in6 *)(const void *)sa;
        *port = ntohs(s->sin6_port);
        return inet_ntop(AF_INET6, &s->sin6_addr, host, (socklen_t)capacity) != NULL;
    }
    return false;
}

static bool hostPortTuple(const struct sockaddr *sa, Value *out) {
    char host[INET6_ADDRSTRLEN + 1];
    int port = 0;
    if (!addressText(sa, host, sizeof host, &port)) {
        host[0] = '\0';
    }
    ObjString *text = jaiStringNew(host, strlen(host));
    if (text == NULL) return false;
    jaiGCPushRoot(OBJ_VAL(text));
    Value items[2] = {OBJ_VAL(text), INT_VAL(port)};
    ObjTuple *tuple = jaiTupleNew(items, 2);
    jaiGCPopRoot();
    if (tuple == NULL) return false;
    *out = OBJ_VAL(tuple);
    return true;
}

static int waitFd(int fd, short events, int64_t timeoutNs, short *revents) {
    int64_t deadline = timeoutNs > 0 ? nowNs() + timeoutNs : 0;
    for (;;) {
        int ms;
        if (timeoutNs < 0) {
            ms = -1;
        } else if (timeoutNs == 0) {
            ms = 0;
        } else {
            int64_t left = deadline - nowNs();
            if (left <= 0) {
                ms = 0;
            } else {
                int64_t rounded = (left + 999999) / 1000000;
                ms = rounded > INT_MAX ? INT_MAX : (int)rounded;
            }
        }
        struct pollfd p = {fd, events, 0};
        int r = poll(&p, 1, ms);
        if (r > 0) {
            if (revents != NULL) *revents = p.revents;
            return 1;
        }
        if (r == 0) return 0;
        if (errno != EINTR) return -errno;
    }
}

static int configureNew(int fd) {
    int flags = fcntl(fd, F_GETFD);
    if (flags >= 0) (void)fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
#if defined(SO_NOSIGPIPE)
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    return 0;
}

static bool nNetSocket(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t family, kind;
    if (!jaiArgInt(args[0], 1, "net_socket", &family)) return false;
    if (!jaiArgInt(args[1], 2, "net_socket", &kind)) return false;
    if (family != 4 && family != 6)
        return jaiThrow(vm.cValueError, "net_socket(): family must be 4 or 6");
    int fd = socket(family == 6 ? AF_INET6 : AF_INET,
                    kind == 1 ? SOCK_STREAM : SOCK_DGRAM, 0);
    if (fd < 0) return failErrno(out);
    configureNew(fd);
    *out = INT_VAL(fd);
    return true;
}

static bool nNetClose(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd;
    if (!jaiArgInt(args[0], 1, "net_close", &fd)) return false;
    if (fd < 0) {
        *out = INT_VAL(0);
        return true;
    }
    if (close((int)fd) != 0 && errno != EINTR) return failErrno(out);
    *out = INT_VAL(0);
    return true;
}

static bool bindOrConnect(const char *fnName, int argc, Value *args, Value *out,
                          bool connecting) {
    int64_t fd, port, timeoutNs = -1;
    char host[256];
    if (!jaiArgInt(args[0], 1, fnName, &fd)) return false;
    if (!copyText(args[1], 2, fnName, host, sizeof host)) return false;
    if (!jaiArgInt(args[2], 3, fnName, &port)) return false;
    if (argc > 3 && !jaiArgInt(args[3], 4, fnName, &timeoutNs)) return false;

    int family = socketFamily((int)fd);
    if (family < 0) return failErrno(out);
    Address a;
    int rc = fillAddress(&a, family == AF_INET6 ? AF_INET6 : AF_INET, host, (int)port);
    if (rc != 0) return failWith(-rc, out);

    if (!connecting) {
        if (bind((int)fd, (struct sockaddr *)&a.storage, a.length) != 0)
            return failErrno(out);
        *out = INT_VAL(0);
        return true;
    }

    int savedFlags = -1;
    if (timeoutNs >= 0) {
        savedFlags = fcntl((int)fd, F_GETFL);
        if (savedFlags >= 0) (void)fcntl((int)fd, F_SETFL, savedFlags | O_NONBLOCK);
    }
    int result = 0;
    if (connect((int)fd, (struct sockaddr *)&a.storage, a.length) != 0) {
        int err = errno;
        if (err == EINTR || (err == EINPROGRESS && timeoutNs >= 0)) {
            short revents = 0;
            int w = waitFd((int)fd, POLLOUT, timeoutNs, &revents);
            if (w == 0) {
                result = -ETIMEDOUT;
            } else if (w < 0) {
                result = w;
            } else {
                int soError = 0;
                socklen_t len = sizeof soError;
                if (getsockopt((int)fd, SOL_SOCKET, SO_ERROR, &soError, &len) != 0)
                    result = -errno;
                else if (soError != 0)
                    result = -soError;
            }
        } else {
            result = -err;
        }
    }
    if (savedFlags >= 0) (void)fcntl((int)fd, F_SETFL, savedFlags);
    *out = INT_VAL(result);
    return true;
}

static bool nNetBind(int argc, Value *args, Value *out) {
    return bindOrConnect("net_bind", argc, args, out, false);
}

static bool nNetConnect(int argc, Value *args, Value *out) {
    return bindOrConnect("net_connect", argc, args, out, true);
}

static bool nNetListen(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, backlog;
    if (!jaiArgInt(args[0], 1, "net_listen", &fd)) return false;
    if (!jaiArgInt(args[1], 2, "net_listen", &backlog)) return false;
    if (listen((int)fd, (int)backlog) != 0) return failErrno(out);
    *out = INT_VAL(0);
    return true;
}

static bool nNetAccept(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, timeoutNs;
    if (!jaiArgInt(args[0], 1, "net_accept", &fd)) return false;
    if (!jaiArgInt(args[1], 2, "net_accept", &timeoutNs)) return false;
    if (timeoutNs >= 0) {
        int w = waitFd((int)fd, POLLIN, timeoutNs, NULL);
        if (w < 0) return failWith(-w, out);
        if (w == 0) return failWith(timeoutNs == 0 ? EAGAIN : ETIMEDOUT, out);
    }
    int conn;
    do {
        conn = accept((int)fd, NULL, NULL);
    } while (conn < 0 && errno == EINTR);
    if (conn < 0) return failErrno(out);
    configureNew(conn);
    int flags = fcntl(conn, F_GETFL);
    if (flags >= 0 && (flags & O_NONBLOCK)) (void)fcntl(conn, F_SETFL, flags & ~O_NONBLOCK);
    *out = INT_VAL(conn);
    return true;
}

static bool nameOf(const char *fnName, Value *args, Value *out, bool peer) {
    int64_t fd;
    if (!jaiArgInt(args[0], 1, fnName, &fd)) return false;
    struct sockaddr_storage ss;
    socklen_t len = sizeof ss;
    int rc = peer ? getpeername((int)fd, (struct sockaddr *)&ss, &len)
                  : getsockname((int)fd, (struct sockaddr *)&ss, &len);
    if (rc != 0) return failErrno(out);
    return hostPortTuple((struct sockaddr *)&ss, out);
}

static bool nNetSockname(int argc, Value *args, Value *out) {
    (void)argc;
    return nameOf("net_sockname", args, out, false);
}

static bool nNetPeername(int argc, Value *args, Value *out) {
    (void)argc;
    return nameOf("net_peername", args, out, true);
}

static bool nNetSend(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd;
    ObjBytes *data;
    if (!jaiArgInt(args[0], 1, "net_send", &fd)) return false;
    if (!dataArg(args[1], 2, "net_send", &data)) return false;
    ssize_t n;
    do {
        n = send((int)fd, data->data, data->length, SEND_FLAGS);
    } while (n < 0 && errno == EINTR);
    if (n < 0) return failErrno(out);
    *out = INT_VAL((int64_t)n);
    return true;
}

static bool nNetSendTo(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, port;
    ObjBytes *data;
    char host[256];
    if (!jaiArgInt(args[0], 1, "net_send_to", &fd)) return false;
    if (!dataArg(args[1], 2, "net_send_to", &data)) return false;
    if (!copyText(args[2], 3, "net_send_to", host, sizeof host)) return false;
    if (!jaiArgInt(args[3], 4, "net_send_to", &port)) return false;
    int family = socketFamily((int)fd);
    if (family < 0) return failErrno(out);
    Address a;
    int rc = fillAddress(&a, family == AF_INET6 ? AF_INET6 : AF_INET, host, (int)port);
    if (rc != 0) return failWith(-rc, out);
    ssize_t n;
    do {
        n = sendto((int)fd, data->data, data->length, SEND_FLAGS,
                   (struct sockaddr *)&a.storage, a.length);
    } while (n < 0 && errno == EINTR);
    if (n < 0) return failErrno(out);
    *out = INT_VAL((int64_t)n);
    return true;
}

static bool nNetSendParts(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, start, length;
    ObjBytes *head, *data;
    if (!jaiArgInt(args[0], 1, "net_send_parts", &fd)) return false;
    if (!dataArg(args[1], 2, "net_send_parts", &head)) return false;
    if (!dataArg(args[2], 3, "net_send_parts", &data)) return false;
    if (!jaiArgInt(args[3], 4, "net_send_parts", &start)) return false;
    if (!jaiArgInt(args[4], 5, "net_send_parts", &length)) return false;
    if (start < 0 || length < 0 || (uint64_t)(start + length) > data->length) {
        return jaiThrow(vm.cValueError, "net_send_parts(): range %lld+%lld is outside the %u bytes",
                        (long long)start, (long long)length, data->length);
    }
    struct iovec iov[2];
    iov[0].iov_base = head->data;
    iov[0].iov_len = head->length;
    iov[1].iov_base = data->data + start;
    iov[1].iov_len = (size_t)length;
    struct msghdr msg;
    memset(&msg, 0, sizeof msg);
    msg.msg_iov = iov;
    msg.msg_iovlen = 2;
    ssize_t n;
    do {
        n = sendmsg((int)fd, &msg, SEND_FLAGS);
    } while (n < 0 && errno == EINTR);
    if (n < 0) return failErrno(out);
    *out = INT_VAL((int64_t)n);
    return true;
}

static bool nNetSendAll(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, timeoutNs;
    ObjBytes *data;
    if (!jaiArgInt(args[0], 1, "net_send_all", &fd)) return false;
    if (!dataArg(args[1], 2, "net_send_all", &data)) return false;
    if (!jaiArgInt(args[2], 3, "net_send_all", &timeoutNs)) return false;
    int64_t deadline = timeoutNs >= 0 ? nowNs() + timeoutNs : 0;
    size_t sent = 0;
    while (sent < data->length) {
        ssize_t n = send((int)fd, data->data + sent, data->length - sent, SEND_FLAGS);
        if (n >= 0) {
            sent += (size_t)n;
            continue;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return failErrno(out);
        int64_t left = -1;
        if (timeoutNs >= 0) {
            left = deadline - nowNs();
            if (left < 0) left = 0;
        }
        int w = waitFd((int)fd, POLLOUT, left, NULL);
        if (w < 0) return failWith(-w, out);
        if (w == 0) return failWith(ETIMEDOUT, out);
    }
    *out = INT_VAL(0);
    return true;
}

static int readyFlags(int fd, int64_t timeoutNs, int *flags) {
    *flags = 0;
    if (timeoutNs < 0) return 0;
    int w = waitFd(fd, POLLIN, timeoutNs, NULL);
    if (w < 0) return w;
    if (w == 0) return timeoutNs == 0 ? -EAGAIN : -ETIMEDOUT;
    *flags = MSG_DONTWAIT;
    return 0;
}

static bool recvCommon(const char *fnName, Value *args, Value *out, bool withSource) {
    int64_t fd, maxLen, timeoutNs;
    if (!jaiArgInt(args[0], 1, fnName, &fd)) return false;
    if (!jaiArgInt(args[1], 2, fnName, &maxLen)) return false;
    if (!jaiArgInt(args[2], 3, fnName, &timeoutNs)) return false;
    if (maxLen < 0 || maxLen > MAX_RECV)
        return jaiThrow(vm.cValueError, "%s(): size %lld is out of range", fnName,
                        (long long)maxLen);
    uint8_t *buffer = scratch((size_t)maxLen + 1);
    if (buffer == NULL) return jaiThrow(vm.cOSError, "%s(): out of memory", fnName);

    int flags;
    int rc = readyFlags((int)fd, timeoutNs, &flags);
    if (rc != 0) return failWith(-rc, out);

    struct sockaddr_storage ss;
    socklen_t len = sizeof ss;
    ssize_t n;
    do {
        len = sizeof ss;
        n = recvfrom((int)fd, buffer, (size_t)maxLen, flags,
                     withSource ? (struct sockaddr *)&ss : NULL,
                     withSource ? &len : NULL);
    } while (n < 0 && errno == EINTR);
    if (n < 0) return failErrno(out);

    ObjBytes *bytes = jaiBytesNew(buffer, (size_t)n);
    if (bytes == NULL) return false;
    if (!withSource) {
        *out = OBJ_VAL(bytes);
        return true;
    }
    jaiGCPushRoot(OBJ_VAL(bytes));
    Value source;
    bool ok = hostPortTuple((struct sockaddr *)&ss, &source);
    if (ok) {
        ObjTuple *peer = AS_TUPLE(source);
        Value triple[3] = {OBJ_VAL(bytes), peer->items[0], peer->items[1]};
        jaiGCPushRoot(source);
        ObjTuple *tuple = jaiTupleNew(triple, 3);
        jaiGCPopRoot();
        ok = tuple != NULL;
        if (ok) *out = OBJ_VAL(tuple);
    }
    jaiGCPopRoot();
    return ok;
}

static bool nNetRecv(int argc, Value *args, Value *out) {
    (void)argc;
    return recvCommon("net_recv", args, out, false);
}

static bool nNetRecvFrom(int argc, Value *args, Value *out) {
    (void)argc;
    return recvCommon("net_recv_from", args, out, true);
}

static bool nNetRecvExact(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, want, timeoutNs;
    if (!jaiArgInt(args[0], 1, "net_recv_exact", &fd)) return false;
    if (!jaiArgInt(args[1], 2, "net_recv_exact", &want)) return false;
    if (!jaiArgInt(args[2], 3, "net_recv_exact", &timeoutNs)) return false;
    if (want < 0 || want > MAX_RECV)
        return jaiThrow(vm.cValueError, "net_recv_exact(): size %lld is out of range",
                        (long long)want);
    ObjBytes *bytes = jaiBytesNew(NULL, (size_t)want);
    if (bytes == NULL) return false;
    int64_t deadline = timeoutNs >= 0 ? nowNs() + timeoutNs : 0;
    size_t got = 0;
    while (got < (size_t)want) {
        int64_t left = -1;
        if (timeoutNs >= 0) {
            left = deadline - nowNs();
            if (left < 0) left = 0;
        }
        int flags = 0;
        if (timeoutNs >= 0) {
            int w = waitFd((int)fd, POLLIN, left, NULL);
            if (w < 0) return failWith(-w, out);
            if (w == 0) return failWith(ETIMEDOUT, out);
            flags = MSG_DONTWAIT;
        }
        ssize_t n = recv((int)fd, bytes->data + got, (size_t)want - got, flags);
        if (n > 0) {
            got += (size_t)n;
            continue;
        }
        if (n == 0) return failWith(ECONNRESET, out);
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (timeoutNs >= 0) continue;
            return failErrno(out);
        }
        return failErrno(out);
    }
    *out = OBJ_VAL(bytes);
    return true;
}

static bool nNetShutdown(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, how;
    if (!jaiArgInt(args[0], 1, "net_shutdown", &fd)) return false;
    if (!jaiArgInt(args[1], 2, "net_shutdown", &how)) return false;
    int mode = how == 0 ? SHUT_RD : (how == 1 ? SHUT_WR : SHUT_RDWR);
    if (shutdown((int)fd, mode) != 0) return failErrno(out);
    *out = INT_VAL(0);
    return true;
}

static bool nNetWait(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, events, timeoutNs;
    if (!jaiArgInt(args[0], 1, "net_wait", &fd)) return false;
    if (!jaiArgInt(args[1], 2, "net_wait", &events)) return false;
    if (!jaiArgInt(args[2], 3, "net_wait", &timeoutNs)) return false;
    short want = (short)(((events & EV_READABLE) ? POLLIN : 0) |
                         ((events & EV_WRITABLE) ? POLLOUT : 0));
    short got = 0;
    int w = waitFd((int)fd, want, timeoutNs, &got);
    if (w < 0) return failWith(-w, out);
    int bits = 0;
    if (w > 0) {
        if (got & POLLIN) bits |= EV_READABLE;
        if (got & POLLOUT) bits |= EV_WRITABLE;
        if (got & POLLHUP) bits |= EV_HUP | EV_READABLE;
        if (got & (POLLERR | POLLNVAL)) bits |= EV_FAULT;
    }
    *out = INT_VAL(bits);
    return true;
}

typedef struct {
    const char *name;
    int         level;
    int         option;
    bool        isByte;
} OptionSpec;

static int findOption(int fd, const char *name, OptionSpec *spec) {
    static const OptionSpec fixed[] = {
        {"reuseaddr", SOL_SOCKET, SO_REUSEADDR, false},
        {"reuseport", SOL_SOCKET, SO_REUSEPORT, false},
        {"broadcast", SOL_SOCKET, SO_BROADCAST, false},
        {"keepalive", SOL_SOCKET, SO_KEEPALIVE, false},
        {"rcvbuf", SOL_SOCKET, SO_RCVBUF, false},
        {"sndbuf", SOL_SOCKET, SO_SNDBUF, false},
        {"error", SOL_SOCKET, SO_ERROR, false},
        {"nodelay", IPPROTO_TCP, TCP_NODELAY, false},
        {"v6only", IPPROTO_IPV6, IPV6_V6ONLY, false},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        if (strcmp(fixed[i].name, name) == 0) {
            *spec = fixed[i];
            return 0;
        }
    }
    int family = socketFamily(fd);
    if (family < 0) return -errno;
    bool v6 = family == AF_INET6;
    if (strcmp(name, "ttl") == 0) {
        *spec = (OptionSpec){name, v6 ? IPPROTO_IPV6 : IPPROTO_IP,
                             v6 ? IPV6_UNICAST_HOPS : IP_TTL, false};
        return 0;
    }
    if (strcmp(name, "multicast_ttl") == 0) {
        *spec = (OptionSpec){name, v6 ? IPPROTO_IPV6 : IPPROTO_IP,
                             v6 ? IPV6_MULTICAST_HOPS : IP_MULTICAST_TTL, !v6};
        return 0;
    }
    if (strcmp(name, "multicast_loop") == 0) {
        *spec = (OptionSpec){name, v6 ? IPPROTO_IPV6 : IPPROTO_IP,
                             v6 ? IPV6_MULTICAST_LOOP : IP_MULTICAST_LOOP, !v6};
        return 0;
    }
    return -ENOPROTOOPT;
}

static bool nNetSetopt(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, value;
    char name[32];
    if (!jaiArgInt(args[0], 1, "net_setopt", &fd)) return false;
    if (!copyText(args[1], 2, "net_setopt", name, sizeof name)) return false;
    if (!jaiArgInt(args[2], 3, "net_setopt", &value)) return false;
    if (strcmp(name, "nonblock") == 0) {
        int flags = fcntl((int)fd, F_GETFL);
        if (flags < 0) return failErrno(out);
        flags = value ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
        if (fcntl((int)fd, F_SETFL, flags) != 0) return failErrno(out);
        *out = INT_VAL(0);
        return true;
    }
    OptionSpec spec;
    int rc = findOption((int)fd, name, &spec);
    if (rc != 0) return failWith(-rc, out);
    int result;
    if (spec.isByte) {
        unsigned char small = (unsigned char)value;
        result = setsockopt((int)fd, spec.level, spec.option, &small, sizeof small);
    } else {
        int wide = (int)value;
        result = setsockopt((int)fd, spec.level, spec.option, &wide, sizeof wide);
    }
    if (result != 0) return failErrno(out);
    *out = INT_VAL(0);
    return true;
}

static bool nNetGetopt(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd;
    char name[32];
    if (!jaiArgInt(args[0], 1, "net_getopt", &fd)) return false;
    if (!copyText(args[1], 2, "net_getopt", name, sizeof name)) return false;
    if (strcmp(name, "nonblock") == 0) {
        int flags = fcntl((int)fd, F_GETFL);
        if (flags < 0) return failErrno(out);
        *out = INT_VAL((flags & O_NONBLOCK) ? 1 : 0);
        return true;
    }
    OptionSpec spec;
    int rc = findOption((int)fd, name, &spec);
    if (rc != 0) return failWith(-rc, out);
    int value = 0;
    if (spec.isByte) {
        unsigned char small = 0;
        socklen_t len = sizeof small;
        if (getsockopt((int)fd, spec.level, spec.option, &small, &len) != 0)
            return failErrno(out);
        value = small;
    } else {
        socklen_t len = sizeof value;
        if (getsockopt((int)fd, spec.level, spec.option, &value, &len) != 0)
            return failErrno(out);
    }
    *out = INT_VAL(value);
    return true;
}

static int v4InterfaceAddress(const char *iface, struct in_addr *addr) {
    if (iface[0] == '\0') {
        addr->s_addr = htonl(INADDR_ANY);
        return 0;
    }
    if (inet_pton(AF_INET, iface, addr) == 1) return 0;
    struct ifaddrs *list = NULL;
    if (getifaddrs(&list) != 0) return -errno;
    int rc = -ENODEV;
    for (struct ifaddrs *it = list; it != NULL; it = it->ifa_next) {
        if (it->ifa_addr == NULL || it->ifa_addr->sa_family != AF_INET) continue;
        if (strcmp(it->ifa_name, iface) != 0) continue;
        *addr = ((struct sockaddr_in *)(void *)it->ifa_addr)->sin_addr;
        rc = 0;
        break;
    }
    freeifaddrs(list);
    return rc;
}

static unsigned v6InterfaceIndex(const char *iface) {
    if (iface[0] == '\0') return 0;
    if (iface[0] >= '0' && iface[0] <= '9') return (unsigned)strtoul(iface, NULL, 10);
    return if_nametoindex(iface);
}

static bool nNetMulticast(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd, join;
    char group[128], iface[64];
    if (!jaiArgInt(args[0], 1, "net_multicast", &fd)) return false;
    if (!jaiArgInt(args[1], 2, "net_multicast", &join)) return false;
    if (!copyText(args[2], 3, "net_multicast", group, sizeof group)) return false;
    if (!copyText(args[3], 4, "net_multicast", iface, sizeof iface)) return false;
    int family = socketFamily((int)fd);
    if (family < 0) return failErrno(out);
    int rc;
    if (family == AF_INET6) {
        struct ipv6_mreq req;
        memset(&req, 0, sizeof req);
        if (inet_pton(AF_INET6, group, &req.ipv6mr_multiaddr) != 1) return failWith(EINVAL, out);
        req.ipv6mr_interface = v6InterfaceIndex(iface);
        if (iface[0] != '\0' && req.ipv6mr_interface == 0) return failWith(ENODEV, out);
        rc = setsockopt((int)fd, IPPROTO_IPV6, join ? IPV6_JOIN_GROUP : IPV6_LEAVE_GROUP,
                        &req, sizeof req);
    } else {
        struct ip_mreq req;
        memset(&req, 0, sizeof req);
        if (inet_pton(AF_INET, group, &req.imr_multiaddr) != 1) return failWith(EINVAL, out);
        int e = v4InterfaceAddress(iface, &req.imr_interface);
        if (e != 0) return failWith(-e, out);
        rc = setsockopt((int)fd, IPPROTO_IP, join ? IP_ADD_MEMBERSHIP : IP_DROP_MEMBERSHIP,
                        &req, sizeof req);
    }
    if (rc != 0) return failErrno(out);
    *out = INT_VAL(0);
    return true;
}

static bool nNetMulticastIf(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t fd;
    char iface[64];
    if (!jaiArgInt(args[0], 1, "net_multicast_if", &fd)) return false;
    if (!copyText(args[1], 2, "net_multicast_if", iface, sizeof iface)) return false;
    int family = socketFamily((int)fd);
    if (family < 0) return failErrno(out);
    int rc;
    if (family == AF_INET6) {
        unsigned index = v6InterfaceIndex(iface);
        if (iface[0] != '\0' && index == 0) return failWith(ENODEV, out);
        rc = setsockopt((int)fd, IPPROTO_IPV6, IPV6_MULTICAST_IF, &index, sizeof index);
    } else {
        struct in_addr addr;
        int e = v4InterfaceAddress(iface, &addr);
        if (e != 0) return failWith(-e, out);
        rc = setsockopt((int)fd, IPPROTO_IP, IP_MULTICAST_IF, &addr, sizeof addr);
    }
    if (rc != 0) return failErrno(out);
    *out = INT_VAL(0);
    return true;
}

static bool nNetResolve(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t port, family, kind;
    char host[256];
    if (!copyText(args[0], 1, "net_resolve", host, sizeof host)) return false;
    if (!jaiArgInt(args[1], 2, "net_resolve", &port)) return false;
    if (!jaiArgInt(args[2], 3, "net_resolve", &family)) return false;
    if (!jaiArgInt(args[3], 4, "net_resolve", &kind)) return false;
    struct addrinfo hints;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = family == 4 ? AF_INET : (family == 6 ? AF_INET6 : AF_UNSPEC);
    hints.ai_socktype = kind == 1 ? SOCK_STREAM : (kind == 0 ? SOCK_DGRAM : 0);
    if (host[0] == '\0') hints.ai_flags = AI_PASSIVE;
    struct addrinfo *found = NULL;
    int rc = getaddrinfo(host[0] == '\0' ? NULL : host, "0", &hints, &found);
    if (rc != 0) return failWith(-gaiToError(rc), out);

    ObjList *list = jaiListNew(4);
    if (list == NULL) {
        freeaddrinfo(found);
        return false;
    }
    jaiGCPushRoot(OBJ_VAL(list));
    bool ok = true;
    for (struct addrinfo *it = found; it != NULL && ok; it = it->ai_next) {
        if (it->ai_family != AF_INET && it->ai_family != AF_INET6) continue;
        char text[INET6_ADDRSTRLEN + 1];
        int ignored = 0;
        if (!addressText(it->ai_addr, text, sizeof text, &ignored)) continue;
        bool duplicate = false;
        int famNumber = it->ai_family == AF_INET6 ? 6 : 4;
        for (int i = 0; i < list->count && !duplicate; i++) {
            ObjTuple *prior = AS_TUPLE(jaiListGet(list, i));
            ObjString *priorHost = AS_STRING(prior->items[1]);
            duplicate = AS_INT(prior->items[0]) == famNumber &&
                        priorHost->length == strlen(text) &&
                        memcmp(priorHost->chars, text, priorHost->length) == 0;
        }
        if (duplicate) continue;
        ObjString *s = jaiStringNew(text, strlen(text));
        if (s == NULL) {
            ok = false;
            break;
        }
        jaiGCPushRoot(OBJ_VAL(s));
        Value items[3] = {INT_VAL(famNumber), OBJ_VAL(s), INT_VAL(port)};
        ObjTuple *tuple = jaiTupleNew(items, 3);
        jaiGCPopRoot();
        if (tuple == NULL) {
            ok = false;
            break;
        }
        jaiListPush(list, OBJ_VAL(tuple));
    }
    freeaddrinfo(found);
    jaiGCPopRoot();
    if (!ok) return false;
    *out = OBJ_VAL(list);
    return true;
}

static bool nNetPollerNew(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
#if defined(__APPLE__)
    int fd = kqueue();
#else
    int fd = epoll_create1(EPOLL_CLOEXEC);
#endif
    if (fd < 0) return failErrno(out);
    int flags = fcntl(fd, F_GETFD);
    if (flags >= 0) (void)fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
    *out = INT_VAL(fd);
    return true;
}

static bool nNetPollerSet(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t poller, fd, events;
    if (!jaiArgInt(args[0], 1, "net_poller_set", &poller)) return false;
    if (!jaiArgInt(args[1], 2, "net_poller_set", &fd)) return false;
    if (!jaiArgInt(args[2], 3, "net_poller_set", &events)) return false;
#if defined(__APPLE__)
    const int filters[2] = {EVFILT_READ, EVFILT_WRITE};
    const int wanted[2] = {(events & EV_READABLE) != 0, (events & EV_WRITABLE) != 0};
    for (int i = 0; i < 2; i++) {
        struct kevent change;
        EV_SET(&change, (uintptr_t)fd, filters[i],
               wanted[i] ? (EV_ADD | EV_ENABLE) : EV_DELETE, 0, 0, NULL);
        if (kevent((int)poller, &change, 1, NULL, 0, NULL) != 0 &&
            !(errno == ENOENT && !wanted[i]))
            return failErrno(out);
    }
#else
    if (events == 0) {
        if (epoll_ctl((int)poller, EPOLL_CTL_DEL, (int)fd, NULL) != 0 && errno != ENOENT)
            return failErrno(out);
    } else {
        struct epoll_event ev;
        memset(&ev, 0, sizeof ev);
        ev.events = ((events & EV_READABLE) ? EPOLLIN : 0) |
                    ((events & EV_WRITABLE) ? EPOLLOUT : 0);
        ev.data.fd = (int)fd;
        if (epoll_ctl((int)poller, EPOLL_CTL_MOD, (int)fd, &ev) != 0) {
            if (errno != ENOENT) return failErrno(out);
            if (epoll_ctl((int)poller, EPOLL_CTL_ADD, (int)fd, &ev) != 0)
                return failErrno(out);
        }
    }
#endif
    *out = INT_VAL(0);
    return true;
}

#define POLLER_BATCH 256

static bool nNetPollerWait(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t poller, timeoutNs, maxEvents;
    if (!jaiArgInt(args[0], 1, "net_poller_wait", &poller)) return false;
    if (!jaiArgInt(args[1], 2, "net_poller_wait", &timeoutNs)) return false;
    if (!jaiArgInt(args[2], 3, "net_poller_wait", &maxEvents)) return false;
    if (maxEvents < 1) maxEvents = 1;
    if (maxEvents > POLLER_BATCH) maxEvents = POLLER_BATCH;

    int fds[POLLER_BATCH];
    int bits[POLLER_BATCH];
    int count = 0;

#if defined(__APPLE__)
    struct kevent events[POLLER_BATCH];
    struct timespec limit;
    struct timespec *limitPtr = NULL;
    if (timeoutNs >= 0) {
        limit.tv_sec = (time_t)(timeoutNs / 1000000000);
        limit.tv_nsec = (long)(timeoutNs % 1000000000);
        limitPtr = &limit;
    }
    int n = kevent((int)poller, NULL, 0, events, (int)maxEvents, limitPtr);
    if (n < 0) {
        if (errno == EINTR) n = 0;
        else return failErrno(out);
    }
    for (int i = 0; i < n; i++) {
        int fd = (int)events[i].ident;
        int mask = 0;
        if (events[i].flags & EV_ERROR) mask |= EV_FAULT;
        if (events[i].filter == EVFILT_READ) mask |= EV_READABLE;
        if (events[i].filter == EVFILT_WRITE) mask |= EV_WRITABLE;
        if (events[i].flags & EV_EOF) mask |= EV_HUP;
        int slot = -1;
        for (int j = 0; j < count; j++)
            if (fds[j] == fd) slot = j;
        if (slot < 0) {
            slot = count++;
            fds[slot] = fd;
            bits[slot] = 0;
        }
        bits[slot] |= mask;
    }
#else
    struct epoll_event events[POLLER_BATCH];
    int ms = -1;
    if (timeoutNs == 0) {
        ms = 0;
    } else if (timeoutNs > 0) {
        int64_t rounded = (timeoutNs + 999999) / 1000000;
        ms = rounded > INT_MAX ? INT_MAX : (int)rounded;
    }
    int n = epoll_wait((int)poller, events, (int)maxEvents, ms);
    if (n < 0) {
        if (errno == EINTR) n = 0;
        else return failErrno(out);
    }
    for (int i = 0; i < n; i++) {
        int mask = 0;
        if (events[i].events & EPOLLIN) mask |= EV_READABLE;
        if (events[i].events & EPOLLOUT) mask |= EV_WRITABLE;
        if (events[i].events & (EPOLLHUP | EPOLLRDHUP)) mask |= EV_HUP | EV_READABLE;
        if (events[i].events & EPOLLERR) mask |= EV_FAULT | EV_READABLE;
        fds[count] = events[i].data.fd;
        bits[count] = mask;
        count++;
    }
#endif

    ObjList *list = jaiListNew(count * 2 > 0 ? count * 2 : 1);
    if (list == NULL) return false;
    for (int i = 0; i < count; i++) {
        jaiListPush(list, INT_VAL(fds[i]));
        jaiListPush(list, INT_VAL(bits[i]));
    }
    *out = OBJ_VAL(list);
    return true;
}

void jaiRegisterNetPrimitives(void) {
    if (vm.builtins == NULL) return;

    jaiDefineNative("__prim__.net_strerror", nNetStrerror, 1, 1);
    jaiDefineNative("__prim__.net_error_kind", nNetErrorKind, 1, 1);
    jaiDefineNative("__prim__.net_socket", nNetSocket, 2, 2);
    jaiDefineNative("__prim__.net_close", nNetClose, 1, 1);
    jaiDefineNative("__prim__.net_bind", nNetBind, 3, 3);
    jaiDefineNative("__prim__.net_connect", nNetConnect, 4, 4);
    jaiDefineNative("__prim__.net_listen", nNetListen, 2, 2);
    jaiDefineNative("__prim__.net_accept", nNetAccept, 2, 2);
    jaiDefineNative("__prim__.net_sockname", nNetSockname, 1, 1);
    jaiDefineNative("__prim__.net_peername", nNetPeername, 1, 1);
    jaiDefineNative("__prim__.net_send", nNetSend, 2, 2);
    jaiDefineNative("__prim__.net_send_to", nNetSendTo, 4, 4);
    jaiDefineNative("__prim__.net_send_parts", nNetSendParts, 5, 5);
    jaiDefineNative("__prim__.net_send_all", nNetSendAll, 3, 3);
    jaiDefineNative("__prim__.net_recv", nNetRecv, 3, 3);
    jaiDefineNative("__prim__.net_recv_from", nNetRecvFrom, 3, 3);
    jaiDefineNative("__prim__.net_recv_exact", nNetRecvExact, 3, 3);
    jaiDefineNative("__prim__.net_shutdown", nNetShutdown, 2, 2);
    jaiDefineNative("__prim__.net_wait", nNetWait, 3, 3);
    jaiDefineNative("__prim__.net_setopt", nNetSetopt, 3, 3);
    jaiDefineNative("__prim__.net_getopt", nNetGetopt, 2, 2);
    jaiDefineNative("__prim__.net_multicast", nNetMulticast, 4, 4);
    jaiDefineNative("__prim__.net_multicast_if", nNetMulticastIf, 2, 2);
    jaiDefineNative("__prim__.net_resolve", nNetResolve, 4, 4);
    jaiDefineNative("__prim__.net_poller_new", nNetPollerNew, 0, 0);
    jaiDefineNative("__prim__.net_poller_set", nNetPollerSet, 3, 3);
    jaiDefineNative("__prim__.net_poller_wait", nNetPollerWait, 3, 3);
}
