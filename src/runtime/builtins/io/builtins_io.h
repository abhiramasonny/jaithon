// Helpers shared by the I/O builtin files: errno-to-exception mapping,
// NUL-safe path strings and dict building.

#ifndef JAI_BUILTINS_IO_H
#define JAI_BUILTINS_IO_H

#include "runtime/runtime.h"

bool jaiIOThrowErrno(int err, const char *what, const char *path);
bool jaiIOThrowErrno2(int err, const char *what, const char *from,
                      const char *to);

const char *jaiIOPathCStr(ObjString *path, char **tmp);
void jaiIOPathDone(char *tmp);

bool jaiIOCheckPath(ObjString *path, const char *fnName);

void jaiIODictPut(ObjDict *dict, const char *key, Value value);

#endif
