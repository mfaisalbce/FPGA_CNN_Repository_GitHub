// Author: Dr. M Faisal Siddiqui
#include "basic_conv.h"

int main() {
  float input[IMG_SIZE][IMG_SIZE] = {
    {1, 1, 2, 0, 0},
    {0, 1, 1, 1, 0},
    {0, 0, 1, 1, 1},
    {0, 0, 1, 1, 0},
    {0, 1, 1, 0, 0}
  };

  float output[IMG_SIZE][IMG_SIZE]={};

  float kernel[KERNEL_SIZE][KERNEL_SIZE] = {
    {1, 0, -1},
    {1, 0, -1},
    {1, 0, -1}
  };

  top_function(input, output, kernel);

  // Print output
  std::cout << "Result:" << std::endl;
  for (int i = 0; i < IMG_SIZE; i++) {
    for (int j = 0; j < IMG_SIZE; j++) {
      std::cout << output[i][j] << "\t";
    }
    std::cout << std::endl;
  }

  return 0;
}

