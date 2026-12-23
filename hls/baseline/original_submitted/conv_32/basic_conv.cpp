// Author: Dr. M Faisal Siddiqui
#include "basic_conv.h"

void conv_layer(float input[IMG_SIZE][IMG_SIZE], float output[IMG_SIZE][IMG_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE]) {
  for (int i = 1; i < IMG_SIZE - 1; i++) {
    for (int j = 1; j < IMG_SIZE - 1; j++) {
      float sum = 0.0;
      for (int ki = 0; ki < KERNEL_SIZE; ki++) {
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
          sum += input[i + ki - 1][j + kj - 1] * kernel[ki][kj];
        }
      }
      output[i][j] = sum;
    }
  }
}

