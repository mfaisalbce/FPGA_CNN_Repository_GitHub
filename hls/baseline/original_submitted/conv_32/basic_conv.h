// Author: Dr. M Faisal Siddiqui
#ifndef BASIC_CONV_H
#define BASIC_CONV_H

#include <iostream>
#include "ap_int.h"
#include <string.h>

#define IMG_SIZE 32
#define KERNEL_SIZE 3

void conv_layer(float input[IMG_SIZE][IMG_SIZE], float output[IMG_SIZE][IMG_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE]);
void top_function(float input[IMG_SIZE][IMG_SIZE], float output[IMG_SIZE][IMG_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE]);

#endif  // BASIC_CONV_H
