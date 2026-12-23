// Author: Dr. M Faisal Siddiqui
#ifndef BASIC_CONV_H
#define BASIC_CONV_H


//#include "hls_half.h"
//typedef half data_t;

#include <iostream>
#include "ap_int.h"
#include <string.h>
#include <ap_fixed.h>

// ---- Fixed-point typedefs (tune if needed) ----
// input pixels: 0..255
typedef ap_ufixed<9,9>   pix_t;

// kernel weights: signed small ints
typedef ap_int<8>      data_t;

// accumulator / output: wide enough for sums (~�10000).
// 32 total bits, 20 integer bits  �524k range (very safe for conv1)
typedef ap_fixed<20,12>  acc_t; //32.16//24.16

//#include "hls_half.h"
//typedef half data_t;
#define IMG_SIZE 224


#define OUT_SIZE 224
#define KERNEL_SIZE 3
#ifndef NUM_THREADS
#define NUM_THREADS 16
#endif

//#include <ap_int.h>
#define PIXELS_PER_CYCLE 8
typedef ap_uint<8*PIXELS_PER_CYCLE> pix_pack_t; // 4 pixels per write
//#define OUT_SIZE (IMG_SIZE) // assuming stride=1, same padding
//#define OUT_PAR 8          // Number of output channels per thread

#define IMG_SIZE_224 224
//static const int ROWS_PER_THREAD = (OUT_SIZE / NUM_THREADS);

void conv_layer(const pix_t input[IMG_SIZE][IMG_SIZE],
        acc_t output[OUT_SIZE][OUT_SIZE],
        data_t kernel[KERNEL_SIZE][KERNEL_SIZE] );
void top_function(const pix_t input[IMG_SIZE][IMG_SIZE],
        acc_t output[OUT_SIZE][OUT_SIZE],
        data_t kernel[KERNEL_SIZE][KERNEL_SIZE]);
//void ConvLayer_1(const pix_t input[32][32], acc_t C1_value[6][28][28], data_t weights[150]);
#endif  // BASIC_CONV_H
