// Author: Dr. M Faisal Siddiqui
#include <stdint.h>
#include "ConvLayer_1.h"  // Make sure this header declares ConvLayer_1

#include <iostream>
#include <cmath>


#include <hls_half.h>
typedef half data_t;


float relu(float x) {
    return (x > 0) ? x : 0;
}


void ConvLayer_1(float input[32][32], float C1_value[6][28][28], data_t weights[150]) {
    for (int k = 0; k < 6; k++) {
        float kernel[25];
        for (int i = 0; i < 25; i++) {
            kernel[i] = weights[k * 25 + i];
        }

        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                float sum = 0;
                for (int ky = 0; ky < 5; ky++) {
                    for (int kx = 0; kx < 5; kx++) {
                        sum += input[y + ky][x + kx] * kernel[ky * 5 + kx];
                    }
                }
                C1_value[k][y][x] = sum;
            }
        }
    }
}



void MaxpoolLayer_2(float input[6][28][28], float A2_value[6][14][14]) {
    for (int k = 0; k < 6; k++) {
        for (int y = 0; y < 28; y += 2) {
            for (int x = 0; x < 28; x += 2) {
                float max_val = input[k][y][x];
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        float val = input[k][y + dy][x + dx];
                        if (val > max_val) max_val = val;
                    }
                }
                A2_value[k][y / 2][x / 2] = relu(max_val);
            }
        }
    }
}


void ConvLayer_3(float input[6][14][14], float C3_value[16][10][10], data_t weights[2400]) {
    for (int nk = 0; nk < 16; nk++) {
        for (int y = 0; y < 10; y++) {
            for (int x = 0; x < 10; x++) {
                float sum = 0;
                for (int k = 0; k < 6; k++) {
                    float kernel[25];
                    for (int i = 0; i < 25; i++) {
                        kernel[i] = weights[nk * 150 + k * 25 + i];
                    }

                    for (int ky = 0; ky < 5; ky++) {
                        for (int kx = 0; kx < 5; kx++) {
                            sum += input[k][y + ky][x + kx] * kernel[ky * 5 + kx];
                        }
                    }
                }
                C3_value[nk][y][x] = sum;
            }
        }
    }
}


void MaxpoolLayer_4(float input[16][10][10], float A4_value[16][5][5]) {
    for (int k = 0; k < 16; k++) {
        for (int y = 0; y < 10; y += 2) {
            for (int x = 0; x < 10; x += 2) {
                float max_val = input[k][y][x];
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        float val = input[k][y + dy][x + dx];
                        if (val > max_val) max_val = val;
                    }
                }
                A4_value[k][y / 2][x / 2] = relu(max_val);
            }
        }
    }
}

void FullyConnLayer_5(float input[16][5][5], float F5_value[120], data_t weights[48000]) {
    for (int i = 0; i < 120; i++) {
        float sum = 0;
        for (int k = 0; k < 16; k++) {
            for (int y = 0; y < 5; y++) {
                for (int x = 0; x < 5; x++) {
                    int idx = i * 400 + k * 25 + y * 5 + x;
                    sum += input[k][y][x] * weights[idx];
                }
            }
        }
        F5_value[i] = relu(sum);
    }
}


void FullyConnLayer_6(float input[120], float F6_value[84], data_t weights[10080]) {
    for (int i = 0; i < 84; i++) {
        float sum = 0;
        for (int j = 0; j < 120; j++) {
            sum += input[j] * weights[i * 120 + j];
        }
        F6_value[i] = relu(sum);
    }
}

void FullyConnLayer_7(float input[84], float F7_value[10], data_t weights[840]) {
    for (int i = 0; i < 10; i++) {
        float sum = 0;
        for (int j = 0; j < 84; j++) {
            sum += input[j] * weights[i * 84 + j];
        }
        F7_value[i] = relu(sum);
    }
}


int Softmax_1_8(float input[10], int8_t &maxClass) {
    float max_val = input[0];
    maxClass = 0;
    for (int i = 1; i < 10; i++) {
        if (input[i] > max_val) {
            max_val = input[i];
            maxClass = i;
        }
    }
    return maxClass;
}






