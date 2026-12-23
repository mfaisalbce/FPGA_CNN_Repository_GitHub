// Author: Dr. M Faisal Siddiqui
// Full 10,000-image MNIST accuracy of the fixed-point C model (run on a PC, not in HLS).
// usage: eval_mnist t10k-images-idx3-ubyte t10k-labels-idx1-ubyte
#include "lenet.h"
#include "weights.h"
#include <cstdio>
#include <vector>
static data_t w1[NW_C1], w3[NW_C3], w5[NW_F5], w6[NW_F6], w7[NW_F7];
int main(int argc, char **argv) {
    for (int i = 0; i < NW_C1; i++) w1[i] = w_conv1_f[i];
    for (int i = 0; i < NW_C3; i++) w3[i] = w_conv3_f[i];
    for (int i = 0; i < NW_F5; i++) w5[i] = w_fc5_f[i];
    for (int i = 0; i < NW_F6; i++) w6[i] = w_fc6_f[i];
    for (int i = 0; i < NW_F7; i++) w7[i] = w_fc7_f[i];
    std::vector<unsigned char> im(16 + 10000 * 784), lb(8 + 10000);
    FILE *f = fopen(argv[1], "rb"); fread(im.data(), 1, im.size(), f); fclose(f);
    f = fopen(argv[2], "rb"); fread(lb.data(), 1, lb.size(), f); fclose(f);
    int ok = 0;
    for (int n = 0; n < 10000; n++) {
        static pix_t in[32][32];
        for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) {
            int yy = y - 2, xx = x - 2;
            int p = (yy >= 0 && yy < 28 && xx >= 0 && xx < 28) ? im[16 + n * 784 + yy * 28 + xx] : 0;
            in[y][x] = (pix_t)(p >> IN_SHIFT);
        }
        ok += (top_function(in, w1, w3, w5, w6, w7) == lb[8 + n]);
    }
    printf("acc<%d,%d> shift %d (C1_K=%d C1_M=%d C3_K=%d C3_M=%d FC_U=%d): %d/10000 = %.2f%%\n",
           ACC_W, ACC_I, IN_SHIFT, C1_K, C1_M, C3_K, C3_M, FC_U, ok, ok / 100.0);
}
