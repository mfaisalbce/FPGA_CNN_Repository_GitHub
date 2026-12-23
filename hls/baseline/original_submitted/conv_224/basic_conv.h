// Author: Dr. M Faisal Siddiqui
#ifndef BASIC_CONV_H
#define BASIC_CONV_H

#include <iostream>
#include "ap_int.h"
#include <string.h>

#define IMG_SIZE 224
#define KERNEL_SIZE 3
#define OUT_SIZE     (IMG_SIZE - KERNEL_SIZE + 1)
void conv_layer(float input[IMG_SIZE][IMG_SIZE], float output[OUT_SIZE][OUT_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE]);
void top_function(float input[IMG_SIZE][IMG_SIZE], float output[OUT_SIZE][OUT_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE]);

#endif  // BASIC_CONV_H
