// Author: Dr. M Faisal Siddiqui
// ZedBoard (xc7z020) wrapper for the revised LeNet-5 accelerator.
// AXI4 master ports read the image and (once) the weights from DDR; control via AXI4-Lite.
// Weights are passed as raw 16-bit words holding the ap_fixed<12,4> bit pattern.
#include "lenet.h"

int lenet_zed(const unsigned char *img, const short *weights, int load_weights) {
#pragma HLS INTERFACE m_axi port=img     offset=slave bundle=gmem depth=1024
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=gmem depth=61470
#pragma HLS INTERFACE s_axilite port=img
#pragma HLS INTERFACE s_axilite port=weights
#pragma HLS INTERFACE s_axilite port=load_weights
#pragma HLS INTERFACE s_axilite port=return
    static data_t w1[NW_C1], w3[NW_C3], w5[NW_F5], w6[NW_F6], w7[NW_F7];
    if (load_weights) {
        for (int i = 0; i < NW_C1; i++) {
#pragma HLS PIPELINE II=1
            w1[i].range() = weights[i]; }
        for (int i = 0; i < NW_C3; i++) {
#pragma HLS PIPELINE II=1
            w3[i].range() = weights[NW_C1 + i]; }
        for (int i = 0; i < NW_F5; i++) {
#pragma HLS PIPELINE II=1
            w5[i].range() = weights[NW_C1 + NW_C3 + i]; }
        for (int i = 0; i < NW_F6; i++) {
#pragma HLS PIPELINE II=1
            w6[i].range() = weights[NW_C1 + NW_C3 + NW_F5 + i]; }
        for (int i = 0; i < NW_F7; i++) {
#pragma HLS PIPELINE II=1
            w7[i].range() = weights[NW_C1 + NW_C3 + NW_F5 + NW_F6 + i]; }
        return -1;
    }
    pix_t in[32][32];
    for (int i = 0; i < 1024; i++) {
#pragma HLS PIPELINE II=1
        in[i / 32][i % 32] = (pix_t)(img[i] >> IN_SHIFT);   // img is the 32x32 zero-padded digit
    }
    return top_function(in, w1, w3, w5, w6, w7);
}
