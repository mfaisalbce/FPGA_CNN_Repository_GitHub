// Author: Dr. M Faisal Siddiqui
#include "basic_conv.h"

// Same loop nest as the original baseline (no directives); only change: all IMG_SIZE x IMG_SIZE
// outputs are computed ('same' convolution) and out-of-image taps read zero.
void conv_layer(float input[IMG_SIZE][IMG_SIZE], float output[IMG_SIZE][IMG_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE]) {
  for (int i = 0; i < IMG_SIZE; i++) {
    for (int j = 0; j < IMG_SIZE; j++) {
      float sum = 0.0;
      for (int ki = 0; ki < KERNEL_SIZE; ki++) {
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
          int r = i + ki - 1, c = j + kj - 1;
          float v = (r >= 0 && r < IMG_SIZE && c >= 0 && c < IMG_SIZE) ? input[r][c] : 0.0f;
          sum += v * kernel[ki][kj];
        }
      }
      output[i][j] = sum;
    }
  }
}
