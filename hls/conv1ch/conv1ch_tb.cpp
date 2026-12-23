// Author: Dr. M Faisal Siddiqui
// Self-checking test bench: compares every output pixel (borders included) with an
// independent integer reference for several images and kernels. Returns 0 on pass.
#include "conv1ch.h"
#include <cstdio>
#include <cstdlib>

static pix_t  in[IMG_SIZE][IMG_SIZE];
static acc_t  out[OUT_SIZE][OUT_SIZE];
static int    img[IMG_SIZE][IMG_SIZE];

static int ref_px(int i, int j, const int k[KERNEL_SIZE][KERNEL_SIZE]) {
    int s = 0;
    for (int ki = 0; ki < KERNEL_SIZE; ki++)
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
            int r = i + ki - PAD, c = j + kj - PAD;
            if (r >= 0 && r < IMG_SIZE && c >= 0 && c < IMG_SIZE) s += img[r][c] * k[ki][kj];
        }
    return s;
}

int main() {
    static const int K3[4][3][3] = {
        {{-1,-2,-1},{0,0,0},{1,2,1}},      // Sobel (paper)
        {{-1,0,1},{-2,0,2},{-1,0,1}},      // Sobel-x
        {{-1,-1,-1},{-1,8,-1},{-1,-1,-1}}, // Laplacian
        {{1,0,-1},{0,1,0},{-1,0,1}}};
    int errors = 0, checked = 0;
    srand(12345);
    for (int im = 0; im < 3; im++) {
        for (int r = 0; r < IMG_SIZE; r++)
            for (int c = 0; c < IMG_SIZE; c++) {
                int v;
                if (im == 0) v = rand() % 256;                                   // noise
                else if (im == 1) v = ((r / 7 + c / 5) % 2) ? 255 : (r + c) % 256; // edges + ramp
                else v = (r < 2 || c < 2 || r >= IMG_SIZE-2 || c >= IMG_SIZE-2) ? 255 : 0; // bright border
                img[r][c] = v; in[r][c] = (pix_t)v;
            }
        for (int kk = 0; kk < 4; kk++) {
#if KERNEL_SIZE == 3
            int k[3][3]; data_t kd[3][3];
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { k[a][b] = K3[kk][a][b]; kd[a][b] = (data_t)k[a][b]; }
#endif
#if PHASE == 5
            top_function(in, (acc_t (*)[ROWS_PER_THREAD][OUT_SIZE])out, kd);
#else
            top_function(in, out, kd);
#endif
            for (int i = 0; i < OUT_SIZE; i++)
                for (int j = 0; j < OUT_SIZE; j++) {
                    int ref = ref_px(i, j, k);
                    double got = (double)out[i][j];
                    checked++;
                    if (got != (double)ref) { if (errors < 10) printf("MISMATCH img%d k%d (%d,%d): ref %d got %g\n", im, kk, i, j, ref, got); errors++; }
                }
        }
    }
    printf("PHASE %d K=%d P=%d: %d/%d output pixels match the integer reference (%s)\n",
           PHASE, NUM_THREADS, PIXELS_PER_CYCLE, checked - errors, checked, errors ? "FAIL" : "PASS");
    return errors ? 1 : 0;
}
