// Records a graph for Core ML, compiles the serialized program once and caches the result on disk.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CommonCrypto/CommonDigest.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "native/apple/coreml_mil_internal.h"

@implementation JaiMilNode
@end

@interface JaiMilRecorder : NSObject
@property(nonatomic, strong) NSMutableArray *nodes;
@property(nonatomic, strong) JaiMilNode *pending;
@end

@implementation JaiMilRecorder
@end

static JaiMilRecorder *recorderOf(JaiGraphBuilder *b) {
    if (b->mil == NULL) {
        JaiMilRecorder *made = [JaiMilRecorder new];
        made.nodes = [NSMutableArray new];
        b->mil = (__bridge_retained void *)made;
    }
    return (__bridge JaiMilRecorder *)b->mil;
}

static NSArray<NSNumber *> *numbers64(const int64_t *values, int count) {
    NSMutableArray *out = [NSMutableArray arrayWithCapacity:(NSUInteger)(count > 0 ? count : 0)];
    for (int i = 0; i < count; i++) [out addObject:@(values[i])];
    return out;
}

void jaiMilPending(JaiGraphBuilder *b, int kind, int sub, const int *ins, int nIns,
                   const int64_t *ints, int nInts, const float *floats, int nFloats, NSData *data) {
    if (b == NULL) return;
    JaiMilNode *node = [JaiMilNode new];
    node.kind = kind;
    node.sub = sub;
    NSMutableArray *inputs = [NSMutableArray arrayWithCapacity:(NSUInteger)(nIns > 0 ? nIns : 0)];
    for (int i = 0; i < nIns; i++) [inputs addObject:@(ins[i])];
    node.ins = inputs;
    node.ints = numbers64(ints, nInts);
    NSMutableArray *reals = [NSMutableArray arrayWithCapacity:(NSUInteger)(nFloats > 0 ? nFloats : 0)];
    for (int i = 0; i < nFloats; i++) [reals addObject:@(floats[i])];
    node.floats = reals;
    node.data = data;
    recorderOf(b).pending = node;
}

void jaiMilRecorded(JaiGraphBuilder *b, int id, MPSGraphTensor *tensor) {
    if (b == NULL) return;
    JaiMilRecorder *recorder = recorderOf(b);
    JaiMilNode *node = recorder.pending;
    recorder.pending = nil;
    if (id < 0 || tensor == nil) return;
    if (node == nil) {
        node = [JaiMilNode new];
        node.kind = MIL_UNSUPPORTED;
    }
    if (tensor.dataType != MPSDataTypeFloat32 && tensor.dataType != MPSDataTypeFloat16) {
        node.kind = MIL_UNSUPPORTED;
    }
    node.shape = tensor.shape != nil ? tensor.shape : @[];
    NSMutableArray *nodes = recorder.nodes;
    while ((int)nodes.count < id) [nodes addObject:[NSNull null]];
    if ((int)nodes.count == id) [nodes addObject:node];
    else nodes[(NSUInteger)id] = node;
}

void jaiMilForget(JaiGraphBuilder *b) {
    if (b == NULL || b->mil == NULL) return;
    CFBridgingRelease(b->mil);
    b->mil = NULL;
}

static NSString *refusalFor(NSArray *nodes, NSArray<NSNumber *> *inputs, NSArray<NSNumber *> *outputs) {
    NSMutableIndexSet *live = [NSMutableIndexSet new];
    NSMutableArray<NSNumber *> *work = [outputs mutableCopy];
    NSSet *fed = [NSSet setWithArray:inputs];
    while (work.count > 0) {
        int id = work.lastObject.intValue;
        [work removeLastObject];
        if (id < 0 || [live containsIndex:(NSUInteger)id]) continue;
        [live addIndex:(NSUInteger)id];
        JaiMilNode *node = nodeAt(nodes, id);
        if (node == nil) return [NSString stringWithFormat:@"value %d was made by an operation the exporter never saw", id];
        if (node.kind == MIL_UNSUPPORTED)
            return [NSString stringWithFormat:@"value %d comes from %@", id, kindName(node.kind)];
        if (node.kind == MIL_INPUT && ![fed containsObject:@(id)])
            return [NSString stringWithFormat:@"value %d is an input the program is not fed", id];
        for (NSNumber *dim in node.shape) {
            if (dim.longLongValue < 0)
                return [NSString stringWithFormat:@"value %d (%@) has an open dimension", id, kindName(node.kind)];
        }
        for (NSNumber *in in node.ins) {
            if (in.intValue >= 0) [work addObject:in];
        }
    }
    for (NSNumber *id in inputs) {
        JaiMilNode *node = nodeAt(nodes, id.intValue);
        if (node == nil || node.kind != MIL_INPUT)
            return [NSString stringWithFormat:@"value %d is fed but is not an input", id.intValue];
        if (node.shape.count == 0) return @"an input has no dimensions";
    }
    for (NSNumber *id in outputs) {
        JaiMilNode *node = nodeAt(nodes, id.intValue);
        if (node == nil || node.shape.count == 0) return @"an output has no dimensions";
    }
    return nil;
}

JaiMilProgram *jaiMilTake(JaiGraphBuilder *b, const int *inputs, int inputCount,
                          const int *outputs, int outputCount) {
    if (b == NULL || outputCount <= 0 || (inputCount > 0 && inputs == NULL) || outputs == NULL)
        return NULL;
    @autoreleasepool {
        NSArray *nodes = b->mil != NULL ? [recorderOf(b).nodes copy] : @[];
        NSMutableArray *ins = [NSMutableArray new];
        for (int i = 0; i < inputCount; i++) [ins addObject:@(inputs[i])];
        NSMutableArray *outs = [NSMutableArray new];
        for (int i = 0; i < outputCount; i++) [outs addObject:@(outputs[i])];
        NSString *refusal = refusalFor(nodes, ins, outs);
        JaiMilProgram *program = JAI_ALLOC(JaiMilProgram, 1);
        program->nodes = (__bridge_retained void *)nodes;
        program->inputs = (__bridge_retained void *)ins;
        program->outputs = (__bridge_retained void *)outs;
        program->refusal = refusal != nil ? (__bridge_retained void *)[refusal copy] : NULL;
        return program;
    }
}

const char *jaiMilRefusal(JaiMilProgram *program) {
    if (program == NULL) return "there is no program";
    if (program->refusal == NULL) return NULL;
    return [(__bridge NSString *)program->refusal UTF8String];
}

void jaiMilFree(JaiMilProgram *program) {
    if (program == NULL) return;
    @autoreleasepool {
        CFBridgingRelease(program->nodes);
        CFBridgingRelease(program->inputs);
        CFBridgingRelease(program->outputs);
        if (program->refusal != NULL) CFBridgingRelease(program->refusal);
    }
    JAI_FREE(JaiMilProgram, program);
}

#define MIL_FORMAT_TAG "jaithon-mil-1"

static NSString *digestOf(NSData *model, NSData *weights) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx, MIL_FORMAT_TAG, (CC_LONG)strlen(MIL_FORMAT_TAG));
    CC_SHA256_Update(&ctx, model.bytes, (CC_LONG)model.length);
    CC_SHA256_Update(&ctx, weights.bytes, (CC_LONG)weights.length);
    unsigned char sum[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(sum, &ctx);
    NSMutableString *hex = [NSMutableString new];
    for (int i = 0; i < 16; i++) [hex appendFormat:@"%02x", sum[i]];
    return hex;
}

static NSString *cacheDirectory(void) {
    const char *forced = getenv("JAITHON_COREML_CACHE");
    if (forced != NULL && forced[0] != '\0') return [NSString stringWithUTF8String:forced];
    return [NSHomeDirectory() stringByAppendingPathComponent:@".cache/jaithon/coreml"];
}

static void say(char *buf, size_t size, NSString *text) {
    if (buf != NULL && size > 0) snprintf(buf, size, "%s", text != nil ? text.UTF8String : "");
}

bool jaiMilDigest(JaiMilProgram *program, int half, char *out, size_t size, char *errBuf,
                  size_t errSize) {
    say(errBuf, errSize, @"");
    if (program == NULL) return false;
    @autoreleasepool {
        NSData *model = nil, *weights = nil;
        NSString *trouble = nil;
        if (!jaiMilSerialize(program, half, &model, &weights, &trouble)) {
            say(errBuf, errSize, trouble);
            return false;
        }
        say(out, size, digestOf(model, weights));
        return true;
    }
}

static int compiled = 0;

int jaiMilCompileCount(void) { return compiled; }

static double cacheLimitBytes(void) {
    const char *text = getenv("JAITHON_COREML_CACHE_MB");
    double mb = text != NULL && text[0] != '\0' ? atof(text) : 2048.0;
    return mb < 0.0 ? 0.0 : mb * 1024.0 * 1024.0;
}

static unsigned long long treeBytes(NSFileManager *files, NSString *path) {
    unsigned long long total = 0;
    NSDirectoryEnumerator *walk = [files enumeratorAtPath:path];
    for (NSString *inner in walk) {
        NSDictionary *attrs = walk.fileAttributes;
        if ([attrs[NSFileType] isEqual:NSFileTypeRegular]) total += [attrs[NSFileSize] unsignedLongLongValue];
        (void)inner;
    }
    return total;
}

static void touchEntry(NSString *path) {
    [[NSFileManager defaultManager] setAttributes:@{NSFileModificationDate : [NSDate date]} ofItemAtPath:path
                                            error:nil];
}

static int pruneCache(NSString *keep) {
    @autoreleasepool {
        NSFileManager *files = [NSFileManager defaultManager];
        NSString *dir = cacheDirectory();
        NSArray<NSString *> *names = [files contentsOfDirectoryAtPath:dir error:nil];
        NSMutableArray<NSDictionary *> *entries = [NSMutableArray new];
        double total = 0.0;
        NSDate *stale = [NSDate dateWithTimeIntervalSinceNow:-3600.0];
        int removed = 0;
        for (NSString *name in names) {
            NSString *path = [dir stringByAppendingPathComponent:name];
            NSDate *used = [files attributesOfItemAtPath:path error:nil][NSFileModificationDate];
            if (used == nil) continue;
            BOOL partial = [name hasSuffix:@".mlpackage"] || [name hasSuffix:@".staged"];
            if (partial && [used compare:stale] == NSOrderedAscending) {
                if ([files removeItemAtPath:path error:nil]) removed += 1;
                continue;
            }
            if (![name hasSuffix:@".mlmodelc"]) continue;
            double bytes = (double)treeBytes(files, path);
            total += bytes;
            if (keep != nil && [path isEqualToString:keep]) continue;
            [entries addObject:@{@"path" : path, @"used" : used, @"bytes" : @(bytes)}];
        }
        double limit = cacheLimitBytes();
        if (total <= limit) return removed;
        [entries sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
            return [a[@"used"] compare:b[@"used"]];
        }];
        for (NSDictionary *entry in entries) {
            if (total <= limit) break;
            if ([files removeItemAtPath:entry[@"path"] error:nil]) {
                total -= [entry[@"bytes"] doubleValue];
                removed += 1;
            }
        }
        return removed;
    }
}

int jaiMilCachePruneNow(void) { return pruneCache(nil); }

static NSString *manifest(void) {
    NSString *spec = [[NSUUID UUID] UUIDString];
    NSString *weights = [[NSUUID UUID] UUIDString];
    return [NSString stringWithFormat:
        @"{\n    \"fileFormatVersion\": \"1.0.0\",\n    \"itemInfoEntries\": {\n"
         "        \"%@\": {\n            \"author\": \"com.apple.CoreML\",\n"
         "            \"description\": \"CoreML Model Specification\",\n"
         "            \"name\": \"model.mlmodel\",\n            \"path\": \"com.apple.CoreML/model.mlmodel\"\n        },\n"
         "        \"%@\": {\n            \"author\": \"com.apple.CoreML\",\n"
         "            \"description\": \"CoreML Model Weights\",\n"
         "            \"name\": \"weights\",\n            \"path\": \"com.apple.CoreML/weights\"\n        }\n"
         "    },\n    \"rootModelIdentifier\": \"%@\"\n}\n",
        spec, weights, spec];
}

bool jaiMilCompile(JaiMilProgram *program, int half, char *pathOut, size_t pathSize, char *errBuf,
                   size_t errSize) {
    say(errBuf, errSize, @"");
    say(pathOut, pathSize, @"");
    if (program == NULL) return false;
    @autoreleasepool {
        NSData *model = nil, *weights = nil;
        NSString *trouble = nil;
        if (!jaiMilSerialize(program, half, &model, &weights, &trouble)) {
            say(errBuf, errSize, trouble);
            return false;
        }
        NSString *digest = digestOf(model, weights);
        NSFileManager *files = [NSFileManager defaultManager];
        NSString *dir = cacheDirectory();
        NSError *error = nil;
        if (![files createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:&error]) {
            say(errBuf, errSize, error.localizedDescription);
            return false;
        }
        NSString *final = [dir stringByAppendingPathComponent:[digest stringByAppendingString:@".mlmodelc"]];
        NSString *marker = [final stringByAppendingPathComponent:@"coremldata.bin"];
        if ([files fileExistsAtPath:marker]) {
            touchEntry(final);
            say(pathOut, pathSize, final);
            return true;
        }
        NSString *package = [dir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"%@.%d.mlpackage", digest, (int)getpid()]];
        NSString *data = [package stringByAppendingPathComponent:@"Data/com.apple.CoreML"];
        NSString *weightDir = [data stringByAppendingPathComponent:@"weights"];
        [files removeItemAtPath:package error:nil];
        BOOL wrote = [files createDirectoryAtPath:weightDir withIntermediateDirectories:YES attributes:nil error:&error] &&
                     [model writeToFile:[data stringByAppendingPathComponent:@"model.mlmodel"] options:0 error:&error] &&
                     [weights writeToFile:[weightDir stringByAppendingPathComponent:@"weight.bin"] options:0 error:&error] &&
                     [manifest() writeToFile:[package stringByAppendingPathComponent:@"Manifest.json"] atomically:NO
                                    encoding:NSUTF8StringEncoding error:&error];
        if (!wrote) {
            [files removeItemAtPath:package error:nil];
            say(errBuf, errSize, error.localizedDescription);
            return false;
        }
        NSURL *made = nil;
        @try {
            made = [MLModel compileModelAtURL:[NSURL fileURLWithPath:package] error:&error];
        } @catch (NSException *exception) {
            made = nil;
            error = [NSError errorWithDomain:@"jaithon.coreml" code:1
                                    userInfo:@{NSLocalizedDescriptionKey : exception.reason ?: exception.name}];
        }
        [files removeItemAtPath:package error:nil];
        if (made == nil) {
            say(errBuf, errSize, error != nil ? error.localizedDescription : @"Core ML would not compile the program");
            return false;
        }
        NSString *staged = [dir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"%@.%d.staged", digest, (int)getpid()]];
        [files removeItemAtPath:staged error:nil];
        if (![files moveItemAtPath:made.path toPath:staged error:&error]) {
            say(errBuf, errSize, error.localizedDescription);
            return false;
        }
        if (rename(staged.fileSystemRepresentation, final.fileSystemRepresentation) != 0) {
            [files removeItemAtPath:staged error:nil];
            if (![files fileExistsAtPath:marker]) {
                say(errBuf, errSize, @"the compiled program could not be put in the cache");
                return false;
            }
        }
        compiled += 1;
        touchEntry(final);
        pruneCache(final);
        say(pathOut, pathSize, final);
        return true;
    }
}

bool jaiCoreMLDevices(const char *path, int units, double *out, char *errBuf, size_t errSize) {
    say(errBuf, errSize, @"");
    if (path == NULL || out == NULL || units < 0 || units > 3) return false;
    for (int i = 0; i < 6; i++) out[i] = 0.0;
    if (@available(macOS 14.4, *)) {
        @autoreleasepool {
            MLModelConfiguration *configuration = [MLModelConfiguration new];
            configuration.computeUnits = (MLComputeUnits)units;
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            __block MLComputePlan *found = nil;
            __block NSError *failure = nil;
            [MLComputePlan loadContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]]
                               configuration:configuration
                           completionHandler:^(MLComputePlan *plan, NSError *error) {
                               found = plan;
                               failure = error;
                               dispatch_semaphore_signal(done);
                           }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            if (found == nil) {
                say(errBuf, errSize, failure != nil ? failure.localizedDescription : @"no compute plan");
                return false;
            }
            MLModelStructureProgramFunction *main = found.modelStructure.program.functions[@"main"];
            for (MLModelStructureProgramOperation *op in main.block.operations) {
                if ([op.operatorName isEqualToString:@"const"]) continue;
                MLComputePlanDeviceUsage *usage = [found computeDeviceUsageForMLProgramOperation:op];
                id device = usage.preferredComputeDevice;
                int slot = [device isKindOfClass:[MLNeuralEngineComputeDevice class]] ? 2
                           : [device isKindOfClass:[MLGPUComputeDevice class]]       ? 1
                                                                                      : 0;
                out[slot] += 1.0;
                out[3 + slot] += [found estimatedCostOfMLProgramOperation:op].weight;
            }
            return true;
        }
    }
    say(errBuf, errSize, @"compute plans need macOS 14.4");
    return false;
}
