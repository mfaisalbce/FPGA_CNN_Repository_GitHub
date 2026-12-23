// Author: Dr. M Faisal Siddiqui
// C simulation / co-simulation test bench for lenet_zed (first 100 MNIST test images).
#include "lenet.h"
#include "weights.h"
#include "mnist_test100.h"
#include <cstdio>
int lenet_zed(const unsigned char *img, const short *weights, int load_weights);
static short wq[61470];
int main() {
    const float *src[5] = {w_conv1_f, w_conv3_f, w_fc5_f, w_fc6_f, w_fc7_f};
    const int n[5] = {NW_C1, NW_C3, NW_F5, NW_F6, NW_F7};
    int o = 0;
    for (int l = 0; l < 5; l++) for (int i = 0; i < n[l]; i++) { data_t q = src[l][i]; wq[o++] = (short)q.range().to_int(); }
    lenet_zed(0, wq, 1);
    int ok = 0; static unsigned char img[1024];
    for (int k = 0; k < N_TEST; k++) {
        for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) {
            int yy = y - 2, xx = x - 2;
            img[y * 32 + x] = (yy >= 0 && yy < 28 && xx >= 0 && xx < 28) ? test_img[k][yy][xx] : 0;
        }
        ok += lenet_zed(img, wq, 0) == test_lbl[k];
    }
    printf("lenet_zed: %d/%d correct\n", ok, N_TEST);
    return ok >= 97 ? 0 : 1;
}
