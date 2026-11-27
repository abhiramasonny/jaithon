// Declarations shared by the str method files. Not a public interface.
#ifndef JAI_BUILTINS_STR_METHODS_H
#define JAI_BUILTINS_STR_METHODS_H

#include "runtime/builtins/text/builtins_str.h"

bool strReceiver(int argc, Value *args, const char *method, ObjString **out);

bool optStr(int argc, Value *args, int slot, const char *method,
           const char *what, ObjString **out);

void resolveWindow(ObjString *s, int64_t start, int64_t end,
                   size_t *outStart, size_t *outEnd);

size_t scalarIndexOf(ObjString *s, size_t offset);

const char *rfindBytes(const char *hay, size_t hayLen, const char *needle,
                       size_t needleLen);

bool isSpaceCp(int32_t c);

bool pushSlice(ObjList *list, const char *chars, size_t length);

bool strUpper(int argc, Value *args, Value *out);
bool strLower(int argc, Value *args, Value *out);
bool strTitle(int argc, Value *args, Value *out);
bool strCapitalize(int argc, Value *args, Value *out);
bool strStrip(int argc, Value *args, Value *out);
bool strLstrip(int argc, Value *args, Value *out);
bool strRstrip(int argc, Value *args, Value *out);
bool strIsDigit(int argc, Value *args, Value *out);
bool strIsAlpha(int argc, Value *args, Value *out);
bool strIsAlnum(int argc, Value *args, Value *out);
bool strIsSpace(int argc, Value *args, Value *out);
bool strIsUpper(int argc, Value *args, Value *out);
bool strIsLower(int argc, Value *args, Value *out);
bool strPadLeft(int argc, Value *args, Value *out);
bool strPadRight(int argc, Value *args, Value *out);
bool strCenter(int argc, Value *args, Value *out);
bool strRepeat(int argc, Value *args, Value *out);

bool strFind(int argc, Value *args, Value *out);
bool strRfind(int argc, Value *args, Value *out);
bool strIndex(int argc, Value *args, Value *out);
bool strCount(int argc, Value *args, Value *out);
bool strStartsWith(int argc, Value *args, Value *out);
bool strEndsWith(int argc, Value *args, Value *out);
bool strContains(int argc, Value *args, Value *out);

bool strSplit(int argc, Value *args, Value *out);
bool strRsplit(int argc, Value *args, Value *out);
bool strSplitlines(int argc, Value *args, Value *out);
bool strJoin(int argc, Value *args, Value *out);
bool strReplace(int argc, Value *args, Value *out);
bool strFormat(int argc, Value *args, Value *out);

bool strChars(int argc, Value *args, Value *out);
bool strBytes(int argc, Value *args, Value *out);
bool strCodePoints(int argc, Value *args, Value *out);
bool strToBytes(int argc, Value *args, Value *out);
bool strParseInt(int argc, Value *args, Value *out);
bool strParseFloat(int argc, Value *args, Value *out);
bool strToInt(int argc, Value *args, Value *out);
bool strToFloat(int argc, Value *args, Value *out);
bool strToStr(int argc, Value *args, Value *out);

bool primStrFromCodepoint(int argc, Value *args, Value *out);
bool primStrToCodepoint(int argc, Value *args, Value *out);
bool primStrEncode(int argc, Value *args, Value *out);
bool primStrDecode(int argc, Value *args, Value *out);

#endif
