// Channels: bounded multi-producer multi-consumer queues of encoded messages shared between isolates.

#include <stdlib.h>
#if defined(__APPLE__)
#include <os/lock.h>
#else
#include <pthread.h>
#endif

#include "runtime/isolate.h"
#include "runtime/isolate_chan.h"

#define CHAN_SPIN_NS 20000u
#define CHAN_SLOT (sizeof(JaiMsg) + JAI_MSG_SMALL)
#define CHAN_INLINE_MAX 1024u

typedef struct {
    _Atomic uint32_t word;
} Parker;

typedef struct {
    Parker  **items;
    uint32_t  count, cap;
} ParkerList;

struct JaiChannel {
    JaiShared        base;
#if defined(__APPLE__)
    os_unfair_lock   lock;
#else
    pthread_mutex_t  lock;
#endif
    uint32_t         cap, head, count;
    uint8_t          policy;
    _Atomic uint32_t avail;
    _Atomic uint32_t closed;
    ParkerList       recvWaiters;
    ParkerList       sendWaiters;
    JaiMsg         **slots;
    uint8_t         *inlineArea;
};

static _Thread_local Parker sParker;

static inline void chanLock(JaiChannel *c) {
#if defined(__APPLE__)
    os_unfair_lock_lock(&c->lock);
#else
    pthread_mutex_lock(&c->lock);
#endif
}

static inline void chanUnlock(JaiChannel *c) {
#if defined(__APPLE__)
    os_unfair_lock_unlock(&c->lock);
#else
    pthread_mutex_unlock(&c->lock);
#endif
}

static void parkerAdd(ParkerList *l, Parker *p) {
    if (l->count == l->cap) {
        l->cap = l->cap < 4 ? 4 : l->cap * 2;
        l->items = (Parker **)realloc(l->items, l->cap * sizeof(Parker *));
        if (l->items == NULL) JAI_PANIC("out of memory registering a channel waiter");
    }
    l->items[l->count++] = p;
}

static void parkerRemove(ParkerList *l, Parker *p) {
    for (uint32_t i = 0; i < l->count; i++) {
        if (l->items[i] != p) continue;
        l->items[i] = l->items[--l->count];
        return;
    }
}

static void wakeAll(ParkerList *l) {
    for (uint32_t i = 0; i < l->count; i++) {
        atomic_store_explicit(&l->items[i]->word, 1, memory_order_release);
        jaiFutexWake(&l->items[i]->word, false);
    }
    l->count = 0;
}

static void destroyChannel(JaiShared *s) {
    JaiChannel *c = (JaiChannel *)s;
    for (uint32_t i = 0; i < c->count; i++) jaiMsgFree(c->slots[(c->head + i) % c->cap]);
    free(c->slots);
    free(c->inlineArea);
    free(c->recvWaiters.items);
    free(c->sendWaiters.items);
#if !defined(__APPLE__)
    pthread_mutex_destroy(&c->lock);
#endif
    free(c);
}

JaiChannel *jaiChannelNew(uint32_t capacity, uint8_t policy) {
    JaiChannel *c = (JaiChannel *)calloc(1, sizeof *c);
    if (c == NULL) JAI_PANIC("out of memory creating a channel");
    c->slots = (JaiMsg **)calloc(capacity, sizeof(JaiMsg *));
    if (c->slots == NULL) JAI_PANIC("out of memory creating a channel");
    if (capacity <= CHAN_INLINE_MAX) {
        c->inlineArea = (uint8_t *)malloc(capacity * CHAN_SLOT);
        if (c->inlineArea == NULL) JAI_PANIC("out of memory creating a channel");
    }
    atomic_init(&c->base.refs, 1);
    c->base.kind = JAI_SHARED_CHANNEL;
    c->base.destroy = destroyChannel;
#if defined(__APPLE__)
    c->lock = OS_UNFAIR_LOCK_INIT;
#else
    pthread_mutex_init(&c->lock, NULL);
#endif
    c->cap = capacity;
    c->policy = policy;
    return c;
}

bool jaiChannelHasInline(const JaiChannel *c) { return c->inlineArea != NULL; }

static void push(JaiChannel *c, JaiMsg *msg) {
    uint32_t at = (c->head + c->count) % c->cap;
    if (msg->borrowed) {
        JaiMsg *slot = (JaiMsg *)(void *)(c->inlineArea + (size_t)at * CHAN_SLOT);
        memcpy(slot, msg, sizeof(JaiMsg) + msg->len);
        msg = slot;
    }
    c->slots[at] = msg;
    c->count++;
    atomic_store_explicit(&c->avail, c->count, memory_order_release);
    if (c->recvWaiters.count > 0) wakeAll(&c->recvWaiters);
}

static JaiMsg *pop(JaiChannel *c) {
    JaiMsg *msg = c->slots[c->head];
    c->slots[c->head] = NULL;
    c->head = (c->head + 1) % c->cap;
    c->count--;
    atomic_store_explicit(&c->avail, c->count, memory_order_release);
    if (c->sendWaiters.count > 0) wakeAll(&c->sendWaiters);
    return msg;
}

static bool spinUntil(JaiChannel *c, bool forRecv) {
    uint64_t until = 0;
    for (uint32_t i = 1;; i++) {
        uint32_t avail = atomic_load_explicit(&c->avail, memory_order_acquire);
        if (atomic_load_explicit(&c->closed, memory_order_acquire)) return true;
        if (forRecv ? avail > 0 : avail < c->cap) return true;
        JAI_SPIN_PAUSE();
        if ((i & 31u) == 0) {
            uint64_t now = jaiNowNs();
            if (until == 0) until = now + CHAN_SPIN_NS;
            else if (now >= until) return false;
        }
    }
}

static JaiWait park(JaiChannel **chans, int n, bool forRecv, uint64_t deadline) {
    atomic_store_explicit(&sParker.word, 0, memory_order_relaxed);
    bool ready = false;
    int registered = 0;
    for (; registered < n; registered++) {
        JaiChannel *c = chans[registered];
        chanLock(c);
        bool now = atomic_load(&c->closed) != 0 ||
                   (forRecv ? c->count > 0 : c->count < c->cap);
        if (!now) parkerAdd(forRecv ? &c->recvWaiters : &c->sendWaiters, &sParker);
        chanUnlock(c);
        if (now) {
            ready = true;
            break;
        }
    }
    JaiWait w = JAI_WAIT_OK;
    while (!ready && atomic_load_explicit(&sParker.word, memory_order_acquire) == 0) {
        w = jaiWaitSlice(&sParker.word, 0, deadline);
        if (w != JAI_WAIT_OK) break;
    }
    for (int i = 0; i < registered; i++) {
        JaiChannel *c = chans[i];
        chanLock(c);
        parkerRemove(forRecv ? &c->recvWaiters : &c->sendWaiters, &sParker);
        chanUnlock(c);
    }
    return w;
}

JaiChanResult jaiChannelSend(JaiChannel *c, JaiMsg *msg, bool block,
                             uint64_t deadline, JaiMsg **dropped) {
    *dropped = NULL;
    bool spun = false;
    for (;;) {
        chanLock(c);
        if (atomic_load(&c->closed)) {
            chanUnlock(c);
            return JAI_CHAN_CLOSED;
        }
        if (c->count < c->cap) {
            push(c, msg);
            chanUnlock(c);
            return JAI_CHAN_OK;
        }
        if (c->policy == JAI_CHAN_DROP_OLDEST) {
            *dropped = pop(c);
            push(c, msg);
            chanUnlock(c);
            return JAI_CHAN_OK;
        }
        chanUnlock(c);
        if (c->policy == JAI_CHAN_DROP_NEWEST) {
            *dropped = msg;
            return JAI_CHAN_DROPPED;
        }
        if (!block) return JAI_CHAN_FULL;
        if (!spun) {
            spun = true;
            if (spinUntil(c, false)) continue;
        }
        JaiWait w = park(&c, 1, false, deadline);
        if (w == JAI_WAIT_INTERRUPTED) return JAI_CHAN_INTERRUPTED;
        if (w == JAI_WAIT_TIMEOUT) {
            chanLock(c);
            bool room = c->count < c->cap && !atomic_load(&c->closed);
            if (room) push(c, msg);
            chanUnlock(c);
            return room ? JAI_CHAN_OK : JAI_CHAN_FULL;
        }
    }
}

static JaiChanResult tryTake(JaiChannel *c, JaiMsg **out, JaiMsg *inbox) {
    if (atomic_load_explicit(&c->avail, memory_order_acquire) == 0 &&
        !atomic_load_explicit(&c->closed, memory_order_acquire))
        return JAI_CHAN_EMPTY;
    chanLock(c);
    if (c->count > 0) {
        *out = pop(c);
        if ((*out)->borrowed) {
            memcpy(inbox, *out, sizeof(JaiMsg) + (*out)->len);
            *out = inbox;
        }
        chanUnlock(c);
        return JAI_CHAN_OK;
    }
    bool closed = atomic_load(&c->closed) != 0;
    chanUnlock(c);
    return closed ? JAI_CHAN_CLOSED : JAI_CHAN_EMPTY;
}

JaiChanResult jaiChannelRecv(JaiChannel *c, JaiMsg **out, JaiMsg *inbox, bool block,
                             uint64_t deadline) {
    *out = NULL;
    bool spun = false;
    for (;;) {
        JaiChanResult r = tryTake(c, out, inbox);
        if (r != JAI_CHAN_EMPTY) return r;
        if (!block) return JAI_CHAN_EMPTY;
        if (!spun) {
            spun = true;
            if (spinUntil(c, true)) continue;
        }
        JaiWait w = park(&c, 1, true, deadline);
        if (w == JAI_WAIT_INTERRUPTED) return JAI_CHAN_INTERRUPTED;
        if (w == JAI_WAIT_TIMEOUT) {
            r = tryTake(c, out, inbox);
            return r == JAI_CHAN_EMPTY ? JAI_CHAN_TIMEOUT : r;
        }
    }
}

int jaiChannelSelect(JaiChannel **chans, int n, uint64_t deadline, JaiChanResult *status) {
    *status = JAI_CHAN_OK;
    for (;;) {
        for (int i = 0; i < n; i++) {
            if (atomic_load_explicit(&chans[i]->avail, memory_order_acquire) > 0 ||
                atomic_load_explicit(&chans[i]->closed, memory_order_acquire))
                return i;
        }
        JaiWait w = park(chans, n, true, deadline);
        if (w == JAI_WAIT_INTERRUPTED) {
            *status = JAI_CHAN_INTERRUPTED;
            return -1;
        }
        if (w == JAI_WAIT_TIMEOUT) {
            for (int i = 0; i < n; i++) {
                if (atomic_load(&chans[i]->avail) > 0 || atomic_load(&chans[i]->closed))
                    return i;
            }
            *status = JAI_CHAN_TIMEOUT;
            return -1;
        }
    }
}

void jaiChannelClose(JaiChannel *c) {
    chanLock(c);
    atomic_store(&c->closed, 1);
    wakeAll(&c->recvWaiters);
    wakeAll(&c->sendWaiters);
    chanUnlock(c);
}

uint32_t jaiChannelLen(JaiChannel *c) {
    return atomic_load_explicit(&c->avail, memory_order_acquire);
}
