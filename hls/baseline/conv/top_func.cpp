// Author: Dr. M Faisal Siddiqui
#include "basic_conv.h"

void top_function(float input[IMG_SIZE][IMG_SIZE], float output[IMG_SIZE][IMG_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE]) {
  conv_layer(input, output, kernel);
}
