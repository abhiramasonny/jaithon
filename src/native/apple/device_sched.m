// Work queued on devices other than the GPU queue (Core ML predictions), tracked per buffer so reads, writes and GPU encodes wait for it, plus each device's backlog.

#ifdef __APPLE__

#include "native/apple/gpu_internal.h"

#include <pthread.h>

#define JAI_LANES 3

struct JaiDeviceWork {
    _Atomic int refs;
    bool        done;
    bool        ok;
    int         lane;
    double      queuedAt;
    char        trouble[512];
};

typedef struct {
    dispatch_queue_t queue;
    int              pending;
    double           serviceSeconds;
    double           startedAt;
    uint64_t         finished;
} JaiLane;

static pthread_mutex_t gWorkLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  gWorkCond = PTHREAD_COND_INITIALIZER;
static JaiLane         gLanes[JAI_LANES];
static int             gOutstanding;

static double nowSeconds(void) {
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

dispatch_queue_t deviceLaneQueue(int lane) {
    if (lane < 0 || lane >= JAI_LANES) lane = 0;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *names[JAI_LANES] = {"jaithon.ane", "jaithon.coreml-cpu", "jaithon.coreml-gpu"};
        for (int i = 0; i < JAI_LANES; i++) {
            dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
            gLanes[i].queue = dispatch_queue_create(names[i], attr);
        }
    });
    return gLanes[lane].queue;
}

JaiDeviceWork *deviceWorkNew(int lane) {
    JaiDeviceWork *work = calloc(1, sizeof *work);
    if (work == NULL) return NULL;
    atomic_store(&work->refs, 1);
    work->lane = lane < 0 || lane >= JAI_LANES ? 0 : lane;
    work->ok = true;
    work->queuedAt = nowSeconds();
    pthread_mutex_lock(&gWorkLock);
    gLanes[work->lane].pending++;
    gOutstanding++;
    pthread_mutex_unlock(&gWorkLock);
    return work;
}

void deviceWorkRetain(JaiDeviceWork *work) {
    if (work != NULL) atomic_fetch_add(&work->refs, 1);
}

void deviceWorkRelease(JaiDeviceWork *work) {
    if (work == NULL) return;
    if (atomic_fetch_sub(&work->refs, 1) == 1) free(work);
}

void deviceWorkBegin(JaiDeviceWork *work) {
    pthread_mutex_lock(&gWorkLock);
    gLanes[work->lane].startedAt = nowSeconds();
    pthread_mutex_unlock(&gWorkLock);
}

void deviceWorkFinish(JaiDeviceWork *work, bool ok, const char *trouble) {
    pthread_mutex_lock(&gWorkLock);
    JaiLane *lane = &gLanes[work->lane];
    const double took = nowSeconds() - (lane->startedAt > 0.0 ? lane->startedAt : work->queuedAt);
    if (took > 0.0) {
        lane->serviceSeconds = lane->serviceSeconds > 0.0 ? 0.75 * lane->serviceSeconds + 0.25 * took : took;
    }
    lane->startedAt = 0.0;
    lane->pending--;
    lane->finished++;
    gOutstanding--;
    work->ok = ok;
    if (!ok) snprintf(work->trouble, sizeof work->trouble, "%s", trouble != NULL && trouble[0] != '\0' ? trouble : "the prediction failed");
    work->done = true;
    pthread_cond_broadcast(&gWorkCond);
    pthread_mutex_unlock(&gWorkLock);
}

static void waitDone(JaiDeviceWork *work) {
    pthread_mutex_lock(&gWorkLock);
    while (!work->done) pthread_cond_wait(&gWorkCond, &gWorkLock);
    pthread_mutex_unlock(&gWorkLock);
}

bool deviceWorkWait(JaiDeviceWork *work, char *errBuf, size_t errSize) {
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    if (work == NULL) return false;
    waitDone(work);
    if (!work->ok && errBuf != NULL && errSize > 0) snprintf(errBuf, errSize, "%s", work->trouble);
    return work->ok;
}

bool deviceWorkReady(JaiDeviceWork *work) {
    if (work == NULL) return true;
    pthread_mutex_lock(&gWorkLock);
    const bool done = work->done;
    pthread_mutex_unlock(&gWorkLock);
    return done;
}

void externalAttach(JaiDeviceWork *work, JaiGpuBuffer *b, bool writes) {
    if (work == NULL || b == NULL) return;
    if (b->external != NULL) {
        if (b->external->lane != work->lane) waitDone(b->external);
        deviceWorkRelease(b->external);
    }
    deviceWorkRetain(work);
    b->external = work;
    b->externalWrites = writes;
}

bool externalPending(JaiGpuBuffer *b) {
    if (b == NULL || b->external == NULL) return false;
    return !deviceWorkReady(b->external);
}

bool externalWait(JaiGpuBuffer *b, int mode) {
    if (b == NULL || b->external == NULL) return true;
    if (mode == JAI_EXTERNAL_READ && !b->externalWrites) return true;
    JaiDeviceWork *work = b->external;
    waitDone(work);
    const bool poisoned = !work->ok && b->externalWrites;
    if (poisoned && mode == JAI_EXTERNAL_READ) {
        recordGpuFailure(work->trouble);
        return false;
    }
    if (poisoned && mode == JAI_EXTERNAL_ENCODE) recordGpuFailure(work->trouble);
    b->external = NULL;
    b->externalWrites = false;
    deviceWorkRelease(work);
    return true;
}

bool deviceWaitAll(void) {
    pthread_mutex_lock(&gWorkLock);
    while (gOutstanding > 0) pthread_cond_wait(&gWorkCond, &gWorkLock);
    pthread_mutex_unlock(&gWorkLock);
    return true;
}

bool jaiDeviceBacklog(int device, double *out, int count) {
    if (out == NULL || count < 4) return false;
    for (int i = 0; i < count; i++) out[i] = 0.0;
    if (device == 0) return gpuBacklog(out);
    const int lane = device - 1;
    if (lane < 0 || lane >= JAI_LANES) return false;
    pthread_mutex_lock(&gWorkLock);
    const JaiLane *held = &gLanes[lane];
    double left = 0.0;
    if (held->pending > 0 && held->serviceSeconds > 0.0) {
        left = held->serviceSeconds * (double)held->pending;
        if (held->startedAt > 0.0) {
            const double into = nowSeconds() - held->startedAt;
            left -= into < held->serviceSeconds ? into : held->serviceSeconds;
        }
    }
    out[0] = left > 0.0 ? left : 0.0;
    out[1] = (double)held->pending;
    out[2] = held->serviceSeconds;
    out[3] = (double)held->finished;
    pthread_mutex_unlock(&gWorkLock);
    return true;
}

bool jaiDeviceWaitAll(void) { return deviceWaitAll(); }

bool jaiGpuBufferResident(JaiGpuBuffer *b) {
    if (b == NULL || gQueue == nil) return false;
    @synchronized(gQueue) {
        if (gMlpSide != 0 || gMlpAccSide != 0 || gMlp3Side != 0) return true;
        return b->lastBatch > b->hostSeen && b->lastBatch > gSyncedBatch;
    }
}

#endif
