// Author: Dr. M Faisal Siddiqui
// Test bench for the baseline (non-optimised, float) LeNet-5 of the first submission (LENET-nonoptimized).
// Uses the retrained weights of hls/lenet/weights.h (same layout: conv [o][ci][5][5], FC [o][i]),
// the first 100 MNIST test images with the same input scaling as hls/lenet (pixel >> 4), and
// compares every prediction with hls/lenet (file written by the lenet_ref job).
#include "ConvLayer_1.h"
#include "../../lenet/weights.h"
#include "../../lenet/mnist_test100.h"
#include <cstdio>
#ifndef REF_PREDS_FILE   // csim runs in build/<job>/sol/csim/build; this is hls/baseline/lenet_ref_preds.txt
#define REF_PREDS_FILE "../../../../../hls/baseline/lenet_ref_preds.txt"
#endif
static data_t w[61470];
int main() {
    int o = 0;
    for (int i = 0; i < 150; i++)   w[o++] = (data_t)w_conv1_f[i];
    for (int i = 0; i < 2400; i++)  w[o++] = (data_t)w_conv3_f[i];
    for (int i = 0; i < 48000; i++) w[o++] = (data_t)w_fc5_f[i];
    for (int i = 0; i < 10080; i++) w[o++] = (data_t)w_fc6_f[i];
    for (int i = 0; i < 840; i++)   w[o++] = (data_t)w_fc7_f[i];
    int ref[N_TEST]; int have_ref = 0;
    FILE *f = fopen(REF_PREDS_FILE, "r");
    if (f) { have_ref = 1; for (int n = 0; n < N_TEST; n++) if (fscanf(f, "%d", &ref[n]) != 1) have_ref = 0; fclose(f); }
    int ok = 0, same = 0;
    static float in[32][32];
    printf("PRED:");
    for (int n = 0; n < N_TEST; n++) {
        for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) {
            int yy = y - 2, xx = x - 2;
            int p = (yy >= 0 && yy < 28 && xx >= 0 && xx < 28) ? test_img[n][yy][xx] : 0;
            in[y][x] = (float)(p >> 4);
        }
        int c = top_function(in, w);
        printf(" %d", c);
        ok += (c == test_lbl[n]);
        if (have_ref) same += (c == ref[n]);
    }
    printf("\nBaseline LeNet-5: %d/%d correct", ok, N_TEST);
    if (have_ref) printf(", %d/%d predictions identical to hls/lenet", same, N_TEST); else printf(", no reference file");
    printf("\n");
    return (have_ref && same == N_TEST) ? 0 : 1;
}
