// Channels between isolates: a bounded queue of encoded messages with a send policy for when it is full.
#ifndef JAI_ISOLATE_CHAN_H
#define JAI_ISOLATE_CHAN_H

#include "runtime/isolate.h"
#include "runtime/isolate_sync.h"

typedef struct JaiChannel JaiChannel;

enum { JAI_CHAN_BLOCK = 0, JAI_CHAN_DROP_OLDEST = 1, JAI_CHAN_DROP_NEWEST = 2 };

typedef enum {
    JAI_CHAN_OK,
    JAI_CHAN_EMPTY,
    JAI_CHAN_FULL,
    JAI_CHAN_DROPPED,
    JAI_CHAN_CLOSED,
    JAI_CHAN_TIMEOUT,
    JAI_CHAN_INTERRUPTED,
} JaiChanResult;

JaiChannel   *jaiChannelNew(uint32_t capacity, uint8_t policy);
JaiChanResult jaiChannelSend(JaiChannel *c, JaiMsg *msg, bool block,
                             uint64_t deadline, JaiMsg **dropped);
JaiChanResult jaiChannelRecv(JaiChannel *c, JaiMsg **out, JaiMsg *inbox, bool block,
                             uint64_t deadline);
bool          jaiChannelHasInline(const JaiChannel *c);
int           jaiChannelSelect(JaiChannel **chans, int n, uint64_t deadline,
                               JaiChanResult *status);
void          jaiChannelClose(JaiChannel *c);
uint32_t      jaiChannelLen(JaiChannel *c);

#endif
