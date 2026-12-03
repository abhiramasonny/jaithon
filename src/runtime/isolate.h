// Isolates, the message codec that moves values between them, and the shared blocks they pass by reference.
#ifndef JAI_ISOLATE_H
#define JAI_ISOLATE_H

#include "runtime/runtime.h"

typedef struct JaiMsg {
    size_t      len;
    uint32_t    sharedCount;
    uint32_t    borrowed;
    JaiShared **shared;
    uint8_t     data[];
} JaiMsg;

#define JAI_MSG_SMALL 232

JaiMsg *jaiMsgEncode(Value v, const char *root);
JaiMsg *jaiMsgEncodeSmall(Value v, const char *root, JaiMsg *small);
bool    jaiMsgDecode(const JaiMsg *msg, Value *out);
void    jaiMsgFree(JaiMsg *msg);
void    jaiMsgReleaseScratch(void);

bool       jaiSourcePathOf(ObjModule *module, char *out, size_t size);
ObjModule *jaiIsolateModuleFor(const char *path);

void jaiIsolateWarmProcess(void);

#endif
