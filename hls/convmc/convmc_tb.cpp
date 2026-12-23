// Author: Dr. M Faisal Siddiqui
// Bit-exact check of the multi-channel layer against an integer reference (random data).
#include "convmc.h"
#include <cstdio>
#include <cstdlib>
static pix_t in[CIN][H][W]; static data_t wt[COUT][CIN][KS][KS]; static acc_t out[COUT][H][W];
static int iin[CIN][H][W], iw[COUT][CIN][KS][KS];
int main() {
    srand(7);
    for (int c = 0; c < CIN; c++) for (int r = 0; r < H; r++) for (int j = 0; j < W; j++) { iin[c][r][j] = rand() % 256; in[c][r][j] = iin[c][r][j]; }
    for (int o = 0; o < COUT; o++) for (int c = 0; c < CIN; c++) for (int a = 0; a < KS; a++) for (int b = 0; b < KS; b++) { iw[o][c][a][b] = rand() % 256 - 128; wt[o][c][a][b] = iw[o][c][a][b]; }
    top_function(in, wt, (acc_t (*)[NUM_THREADS][R][W])out);
    long err = 0, n = 0;
    for (int o = 0; o < COUT; o++) for (int r = 0; r < H; r++) for (int j = 0; j < W; j++) {
        long s = 0;
        for (int c = 0; c < CIN; c++) for (int a = 0; a < KS; a++) for (int b = 0; b < KS; b++) {
            int rr = r + a - PAD, jj = j + b - PAD;
            if (rr >= 0 && rr < H && jj >= 0 && jj < W) s += (long)iin[c][rr][jj] * iw[o][c][a][b];
        }
        n++; if ((long)out[o][r][j] != s) { if (err < 5) printf("MISMATCH o%d (%d,%d) ref %ld got %ld\n", o, r, j, s, (long)out[o][r][j]); err++; }
    }
    printf("convmc %dx%d, %d->%d, K=%d, M_PAR=%d, P=%d: %ld/%ld outputs exact (%s)\n", H, W, CIN, COUT, NUM_THREADS, M_PAR, PIXELS_PER_CYCLE, n - err, n, err ? "FAIL" : "PASS");
    return err ? 1 : 0;
}
