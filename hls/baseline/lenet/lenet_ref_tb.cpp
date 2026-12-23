// Author: Dr. M Faisal Siddiqui
// Writes the predictions of the revised fixed-point LeNet-5 (hls/lenet, ZU7EV configuration) for the
// first 100 MNIST test images, as the reference for the baseline LeNet-5 test bench.
#include "lenet.h"
#include "weights.h"
#include "mnist_test100.h"
#include <cstdio>
#ifndef REF_PREDS_FILE   // csim runs in build/<job>/sol/csim/build; this is hls/baseline/lenet_ref_preds.txt
#define REF_PREDS_FILE "../../../../../hls/baseline/lenet_ref_preds.txt"
#endif
static data_t w1[NW_C1], w3[NW_C3], w5[NW_F5], w6[NW_F6], w7[NW_F7];
int main() {
    for (int i = 0; i < NW_C1; i++) w1[i] = w_conv1_f[i];
    for (int i = 0; i < NW_C3; i++) w3[i] = w_conv3_f[i];
    for (int i = 0; i < NW_F5; i++) w5[i] = w_fc5_f[i];
    for (int i = 0; i < NW_F6; i++) w6[i] = w_fc6_f[i];
    for (int i = 0; i < NW_F7; i++) w7[i] = w_fc7_f[i];
    FILE *f = fopen(REF_PREDS_FILE, "w");
    int ok = 0;
    for (int n = 0; n < N_TEST; n++) {
        static pix_t in[32][32];
        for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) {
            int yy = y - 2, xx = x - 2;
            int p = (yy >= 0 && yy < 28 && xx >= 0 && xx < 28) ? test_img[n][yy][xx] : 0;
            in[y][x] = (pix_t)(p >> IN_SHIFT);
        }
        int c = top_function(in, w1, w3, w5, w6, w7);
        fprintf(f, "%d\n", c); ok += (c == test_lbl[n]);
    }
    fclose(f);
    printf("hls/lenet reference: %d/%d correct, predictions written\n", ok, N_TEST);
    return 0;
}
