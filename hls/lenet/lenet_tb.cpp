// Author: Dr. M Faisal Siddiqui
// C simulation / co-simulation test bench: classifies the first 100 MNIST test images.
// Passes if accuracy >= 97% (the 10,000-image accuracy is measured with eval_mnist.cpp).
#include "lenet.h"
#include "weights.h"
#include "mnist_test100.h"
#include <cstdio>
static data_t w1[NW_C1], w3[NW_C3], w5[NW_F5], w6[NW_F6], w7[NW_F7];
int main() {
    for (int i = 0; i < NW_C1; i++) w1[i] = w_conv1_f[i];
    for (int i = 0; i < NW_C3; i++) w3[i] = w_conv3_f[i];
    for (int i = 0; i < NW_F5; i++) w5[i] = w_fc5_f[i];
    for (int i = 0; i < NW_F6; i++) w6[i] = w_fc6_f[i];
    for (int i = 0; i < NW_F7; i++) w7[i] = w_fc7_f[i];
    int ok = 0;
#ifndef N_RUN
#define N_RUN N_TEST
#endif
    for (int n = 0; n < N_RUN; n++) {
        static pix_t in[32][32];
        for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) {
            int yy = y - 2, xx = x - 2;
            int p = (yy >= 0 && yy < 28 && xx >= 0 && xx < 28) ? test_img[n][yy][xx] : 0;
            in[y][x] = (pix_t)(p >> IN_SHIFT);
        }
        ok += (top_function(in, w1, w3, w5, w6, w7) == test_lbl[n]);
    }
    printf("LeNet-5 (C1_K=%d C1_M=%d C3_K=%d C3_M=%d FC_U=%d acc<%d,%d> shift %d): %d/%d correct\n",
           C1_K, C1_M, C3_K, C3_M, FC_U, ACC_W, ACC_I, IN_SHIFT, ok, N_RUN);
    return (ok * 100 >= 97 * N_RUN) ? 0 : 1;
}
