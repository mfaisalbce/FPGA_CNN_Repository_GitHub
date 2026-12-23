// Author: Dr. M Faisal Siddiqui
#ifndef BASIC_CONV_H
#define BASIC_CONV_H

#include <iostream>
#include "ap_int.h"
#include <string.h>

// Baseline (sequential, float) single-channel 3x3 convolution, from
// Row_CNN\final_Optimizied_codes\non_optimization_Conv_layer. Revision changes: image size
// selectable with -DIMG_SIZE (32 or 224) and 'same' output (OUT_SIZE = IMG_SIZE, zero padding).
#ifndef IMG_SIZE
#define IMG_SIZE 32
#endif
#define KERNEL_SIZE 3
#define OUT_SIZE IMG_SIZE
#define PAD (KERNEL_SIZE/2)

// names used by the shared test bench (hls/conv1ch/conv1ch_tb.cpp)
typedef float pix_t;
typedef float data_t;
typedef float acc_t;
#define PHASE 0
#define NUM_THREADS 1
#define PIXELS_PER_CYCLE 1

void conv_layer(float input[IMG_SIZE][IMG_SIZE], float output[IMG_SIZE][IMG_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE]);
void top_function(float input[IMG_SIZE][IMG_SIZE], float output[IMG_SIZE][IMG_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE]);

#endif  // BASIC_CONV_H
