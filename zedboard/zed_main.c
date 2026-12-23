/* Author: Dr. M Faisal Siddiqui */
/* ZedBoard application (Vitis 2020.2, standalone, Cortex-A9 core 0).
 * 1) Cortex-A9 software baseline (R2 M2): float LeNet-5, 224x224 3x3 layer, 56x56 64->64 layer.
 * 2) Accelerator (R2 M4): LeNet-5 on the PL, 100 MNIST test images, latency per inference.
 * 3) Power loops (R2 M4, R1 #3): runs the accelerator or the software continuously for
 *    POWER_SECONDS so that board current can be read on the 12 V shunt (J21).
 * Build with -O3 -mfpu=neon -mfloat-abi=hard (default in Vitis for Cortex-A9).
 * Define NO_ACCEL to build only the software part (e.g. on a PC for checking). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "weights.h"
#include "mnist_test100.h"

#ifndef NO_ACCEL
#include "xparameters.h"
#include "xil_cache.h"
#include "xtime_l.h"
#include "xlenet_zed.h"
static double now_us(void) { XTime t; XTime_GetTime(&t); return (double)t * 1e6 / COUNTS_PER_SECOND; }
#else
#include <time.h>
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
#endif

#define POWER_SECONDS 60

/* ---------------------------------------------------------------- software LeNet-5 (float) */
static float relu(float x) { return x > 0 ? x : 0; }
static int lenet_sw(const unsigned char img[32][32]) {
    static float in[32][32], c1[6][28][28], a2[6][14][14], c3[16][10][10], a4[400], f5[120], f6[84], f7[10];
    for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) in[y][x] = (float)(img[y][x] >> 4);
    for (int k = 0; k < 6; k++) for (int y = 0; y < 28; y++) for (int x = 0; x < 28; x++) {
        float s = 0; const float *w = &w_conv1_f[k * 25];
        for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) s += in[y + i][x + j] * w[i * 5 + j];
        c1[k][y][x] = s; }
    for (int k = 0; k < 6; k++) for (int y = 0; y < 14; y++) for (int x = 0; x < 14; x++) {
        float m = fmaxf(fmaxf(c1[k][2*y][2*x], c1[k][2*y][2*x+1]), fmaxf(c1[k][2*y+1][2*x], c1[k][2*y+1][2*x+1]));
        a2[k][y][x] = relu(m); }
    for (int o = 0; o < 16; o++) for (int y = 0; y < 10; y++) for (int x = 0; x < 10; x++) {
        float s = 0;
        for (int c = 0; c < 6; c++) { const float *w = &w_conv3_f[o * 150 + c * 25];
            for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) s += a2[c][y + i][x + j] * w[i * 5 + j]; }
        c3[o][y][x] = s; }
    for (int k = 0; k < 16; k++) for (int y = 0; y < 5; y++) for (int x = 0; x < 5; x++) {
        float m = fmaxf(fmaxf(c3[k][2*y][2*x], c3[k][2*y][2*x+1]), fmaxf(c3[k][2*y+1][2*x], c3[k][2*y+1][2*x+1]));
        a4[k * 25 + y * 5 + x] = relu(m); }
    for (int o = 0; o < 120; o++) { float s = 0; for (int i = 0; i < 400; i++) s += a4[i] * w_fc5_f[o * 400 + i]; f5[o] = relu(s); }
    for (int o = 0; o < 84; o++)  { float s = 0; for (int i = 0; i < 120; i++) s += f5[i] * w_fc6_f[o * 120 + i]; f6[o] = relu(s); }
    for (int o = 0; o < 10; o++)  { float s = 0; for (int i = 0; i < 84; i++)  s += f6[i] * w_fc7_f[o * 84 + i];  f7[o] = s; }
    int b = 0; for (int i = 1; i < 10; i++) if (f7[i] > f7[b]) b = i;
    return b;
}

/* ---------------------------------------------------------------- software conv layers (int) */
static unsigned char img224[224][224]; static int out224[224][224];
static void conv224_sw(void) {
    static const int k[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};
    for (int i = 0; i < 224; i++) for (int j = 0; j < 224; j++) {
        int s = 0;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            int r = i + a - 1, c = j + b - 1;
            if (r >= 0 && r < 224 && c >= 0 && c < 224) s += img224[r][c] * k[a][b]; }
        out224[i][j] = s; }
}
#define MH 56
#define MC 64
static unsigned char fm[MC][MH + 2][MH + 2]; static signed char wmc[MC][MC][3][3]; static int omc[MC][MH][MH];
static void conv_mc_sw(void) {   /* 3x3, 64 -> 64, 56x56, zero-padded input stored with a 1-pixel border */
    for (int o = 0; o < MC; o++) for (int i = 0; i < MH; i++) for (int j = 0; j < MH; j++) omc[o][i][j] = 0;
    for (int o = 0; o < MC; o++) for (int c = 0; c < MC; c++) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
        int w = wmc[o][c][a][b];
        for (int i = 0; i < MH; i++) { const unsigned char *row = &fm[c][i + a][b]; int *orow = omc[o][i];
            for (int j = 0; j < MH; j++) orow[j] += row[j] * w; } }
}

static void pad_digit(int n, unsigned char out[32][32]) {
    for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) {
        int yy = y - 2, xx = x - 2;
        out[y][x] = (yy >= 0 && yy < 28 && xx >= 0 && xx < 28) ? test_img[n][yy][xx] : 0; }
}

int main(void) {
    static unsigned char dig[N_TEST][32][32];
    for (int n = 0; n < N_TEST; n++) pad_digit(n, dig[n]);
    srand(1);
    for (int i = 0; i < 224; i++) for (int j = 0; j < 224; j++) img224[i][j] = rand() & 255;
    for (int c = 0; c < MC; c++) for (int i = 0; i < MH + 2; i++) for (int j = 0; j < MH + 2; j++)
        fm[c][i][j] = (i == 0 || j == 0 || i == MH + 1 || j == MH + 1) ? 0 : rand() & 255;
    for (int o = 0; o < MC; o++) for (int c = 0; c < MC; c++) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) wmc[o][c][a][b] = (rand() & 255) - 128;

    printf("\r\n=== Cortex-A9 software baseline ===\r\n");
    int ok = 0; double t0 = now_us();
    for (int n = 0; n < N_TEST; n++) ok += lenet_sw(dig[n]) == test_lbl[n];
    double t1 = now_us();
    printf("SW LeNet-5 (float): %d/%d correct, %.1f us per inference\r\n", ok, N_TEST, (t1 - t0) / N_TEST);
    t0 = now_us(); for (int r = 0; r < 10; r++) conv224_sw(); t1 = now_us();
    printf("SW 224x224 3x3 layer: %.1f us (checksum %d)\r\n", (t1 - t0) / 10, out224[100][37] + out224[223][0]);
    t0 = now_us(); conv_mc_sw(); t1 = now_us();
    printf("SW 56x56 3x3 64->64 layer: %.1f us (checksum %d)\r\n", t1 - t0, omc[5][7][9]);

#ifndef NO_ACCEL
    printf("\r\n=== PL accelerator (LeNet-5) ===\r\n");
    static short wq[61470];
    const float *src[5] = {w_conv1_f, w_conv3_f, w_fc5_f, w_fc6_f, w_fc7_f};
    const int nw[5] = {150, 2400, 48000, 10080, 840};
    int o = 0;
    for (int l = 0; l < 5; l++) for (int i = 0; i < nw[l]; i++) wq[o++] = (short)floor(src[l][i] * 256.0);  /* ap_fixed<12,4> */
    XLenet_zed acc;
    if (XLenet_zed_Initialize(&acc, XPAR_LENET_ZED_0_DEVICE_ID) != XST_SUCCESS) { printf("IP init failed\r\n"); return 1; }
    Xil_DCacheFlushRange((INTPTR)wq, sizeof(wq));
    Xil_DCacheFlushRange((INTPTR)dig, sizeof(dig));
    XLenet_zed_Set_weights(&acc, (u32)(UINTPTR)wq);
    XLenet_zed_Set_load_weights(&acc, 1);
    XLenet_zed_Start(&acc); while (!XLenet_zed_IsDone(&acc));
    XLenet_zed_Set_load_weights(&acc, 0);
    ok = 0; double tsum = 0, tmin = 1e9, tmax = 0;
    for (int n = 0; n < N_TEST; n++) {
        XLenet_zed_Set_img(&acc, (u32)(UINTPTR)dig[n]);
        t0 = now_us();
        XLenet_zed_Start(&acc); while (!XLenet_zed_IsDone(&acc));
        t1 = now_us();
        int cls = (int)XLenet_zed_Get_return(&acc);
        ok += cls == test_lbl[n];
        double d = t1 - t0; tsum += d; if (d < tmin) tmin = d; if (d > tmax) tmax = d;
    }
    printf("PL LeNet-5: %d/%d correct, latency per inference: mean %.2f us, min %.2f, max %.2f\r\n",
           ok, N_TEST, tsum / N_TEST, tmin, tmax);
    printf("(includes the AXI read of the 1 KB image; clock %d MHz)\r\n", XPAR_CPU_CORTEXA9_0_CPU_CLK_FREQ_HZ / 1000000);

    printf("\r\n=== Power measurement ===\r\n");
    printf("Read the 12 V current now for the IDLE value (10 s)...\r\n");
    t0 = now_us(); while (now_us() - t0 < 10e6);
    printf("Accelerator running continuously for %d s: read the current now.\r\n", POWER_SECONDS);
    long runs = 0; t0 = now_us();
    while (now_us() - t0 < POWER_SECONDS * 1e6) {
        XLenet_zed_Set_img(&acc, (u32)(UINTPTR)dig[runs % N_TEST]);
        XLenet_zed_Start(&acc); while (!XLenet_zed_IsDone(&acc)); runs++; }
    printf("  %ld inferences (%.2f us each)\r\n", runs, POWER_SECONDS * 1e6 / runs);
    printf("Software LeNet-5 running continuously for %d s: read the current now.\r\n", POWER_SECONDS);
    runs = 0; t0 = now_us();
    while (now_us() - t0 < POWER_SECONDS * 1e6) { lenet_sw(dig[runs % N_TEST]); runs++; }
    printf("  %ld inferences (%.2f us each)\r\nDone.\r\n", runs, POWER_SECONDS * 1e6 / runs);
#endif
    return 0;
}
