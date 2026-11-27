// Ping-ponged loss and correct-count accumulators for the fused MLP epochs, shared by gpu_mlp.m and gpu_mlp3.m.

#ifndef JAI_GPU_MLP_ACC_H
#define JAI_GPU_MLP_ACC_H

#ifdef __APPLE__

#include "native/apple/gpu_internal.h"

bool mlpEpochAccPingPong(void);
void mlpWireEpochAccs(NSMutableDictionary *feedsA, NSMutableDictionary *feedsB,
                      NSMutableDictionary *resultsA, NSMutableDictionary *resultsB,
                      bool firstIsA, MPSGraphTensor *accIn, MPSGraphTensor *corrIn,
                      MPSGraphTensor *accOut, MPSGraphTensor *corrOut,
                      MPSGraphTensorData *liveAcc, MPSGraphTensorData *liveCorr,
                      MPSGraphTensorData *scratchAcc, MPSGraphTensorData *scratchCorr);
void mlpNoteEpochAccsLocked(JaiGpuBuffer *lossAcc, JaiGpuBuffer *correctAcc);
bool mlpSettleEpochAccsLocked(uint32_t steps, JaiGpuBuffer *lossAcc, size_t lossOff,
                              JaiGpuBuffer *correctAcc, size_t correctOff);

#endif
#endif
