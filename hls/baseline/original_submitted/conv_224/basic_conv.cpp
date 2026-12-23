// Author: Dr. M Faisal Siddiqui
#include "basic_conv.h"


void conv_layer(float input[IMG_SIZE][IMG_SIZE],
                float output[OUT_SIZE][OUT_SIZE],
                float kernel[KERNEL_SIZE][KERNEL_SIZE]) {

  // Sequential baseline convolution (single-channel)
  for (int i = 0; i < OUT_SIZE; i++) {
    for (int j = 0; j < OUT_SIZE; j++) {
      float sum = 0.0;
      for (int ki = 0; ki < KERNEL_SIZE; ki++) {
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
          sum += input[i + ki][j + kj] * kernel[ki][kj];
        }
      }
      output[i][j] = sum;
    }
  }
}
