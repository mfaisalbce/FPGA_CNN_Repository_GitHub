// Author: Dr. M Faisal Siddiqui
#ifndef CONVLAYER_1_H
#define CONVLAYER_1_H

#include <stdint.h>
#include "hls_half.h"
typedef half data_t;

#define IMG_SIZE 32
#define OUT_SIZE 28
#define KERNEL_SIZE 5
#define NUM_KERNELS 6

//typedef float data_t;

// Function prototype
int LeNet(float input[32][32], data_t weights[61470]);
int top_function(float input[32][32], data_t weights[61470]);
void ConvLayer_3(float input[6][14][14], float C3_value[16][10][10], data_t weights[2400]);
void ConvLayer_1(float input[32][32], float C1_value[6][28][28], data_t weights[150]);
int Softmax_1_8(float input[10], int8_t &maxClass);
void FullyConnLayer_7(float input[84], float F7_value[10], data_t weights[840]);

void FullyConnLayer_6(float input[120], float F6_value[84], data_t weights[10080]);
void FullyConnLayer_5(float input[16][5][5], float F5_value[120], data_t weights[48000]);
void MaxpoolLayer_2(float input[6][28][28], float A2_value[6][14][14]) ;
void MaxpoolLayer_4(float input[16][10][10], float A4_value[16][5][5]);

#endif // CONVLAYER_1_H
