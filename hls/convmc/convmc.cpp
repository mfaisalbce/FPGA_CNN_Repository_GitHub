// Author: Dr. M Faisal Siddiqui
#include "convmc.h"

// Loader: for every output-filter group and input channel, sends the K bands
// (with halo rows) band-interleaved, P pixels per word.
static void loader(const pix_t input[CIN][H][W], hls::stream<pix_pack_t> s[NUM_THREADS]) {
    for (int g = 0; g < NGROUP; g++)
      for (int ci = 0; ci < CIN; ci++)
        for (int rl = 0; rl < SEG_ROWS; rl++)
          for (int t = 0; t < NUM_THREADS; t++)
            for (int c = 0; c < W; c += PIXELS_PER_CYCLE) {
#pragma HLS PIPELINE II=1
                int r = t * R - PAD + rl;
                pix_pack_t p = 0;
                for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                    pix_t v = (r >= 0 && r < H) ? input[ci][r][c + i] : (pix_t)0;
                    p.range(8 * i + 7, 8 * i) = v;
                }
                s[t].write(p);
            }
}

// Weight broadcast: for every (group, ci) the M_PAR x k x k coefficients.
static void wbcast(const data_t weights[COUT][CIN][KS][KS], hls::stream<data_t> s[NUM_THREADS]) {
    for (int g = 0; g < NGROUP; g++)
      for (int ci = 0; ci < CIN; ci++)
        for (int m = 0; m < M_PAR; m++)
          for (int a = 0; a < KS; a++)
            for (int b = 0; b < KS; b++) {
#pragma HLS PIPELINE II=1
                data_t v = weights[g * M_PAR + m][ci][a][b];
                for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                    s[t].write(v);
                }
            }
}

static void engine(hls::stream<pix_pack_t> &in, hls::stream<data_t> &ws, hls::stream<acc_t> &out) {
    const int NSLOT = KS + 1;
    pix_t lb[NSLOT][W];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=0
    acc_t acc[M_PAR][R][W];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1
    data_t kr[M_PAR][KS][KS];
#pragma HLS ARRAY_PARTITION variable=kr complete dim=0
GROUP: for (int g = 0; g < NGROUP; g++) {
      for (int r = 0; r < R; r++)
        for (int j = 0; j < W; j++) {
#pragma HLS PIPELINE II=1
            for (int m = 0; m < M_PAR; m++) {
#pragma HLS UNROLL
                acc[m][r][j] = 0;
            }
        }
CH:   for (int ci = 0; ci < CIN; ci++) {
        for (int m = 0; m < M_PAR; m++)
          for (int a = 0; a < KS; a++)
            for (int b = 0; b < KS; b++) {
#pragma HLS PIPELINE II=1
                kr[m][a][b] = ws.read();
            }
        for (int r = 0; r < KS; r++)
          for (int c = 0; c < W; c += PIXELS_PER_CYCLE) {
#pragma HLS PIPELINE II=1
              pix_pack_t p = in.read();
              for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                  lb[r][c + i] = p.range(8 * i + 7, 8 * i);
              }
          }
        ap_uint<3> top = 0, spare = KS;
ROWS:   for (int r = 0; r < R; r++) {
            const bool refill = (r + KS) < SEG_ROWS;
            ap_uint<3> sl[KS];
#pragma HLS ARRAY_PARTITION variable=sl complete
            for (int a = 0; a < KS; a++) {
#pragma HLS UNROLL
                int x = top + a; sl[a] = (x >= NSLOT) ? x - NSLOT : x;
            }
COLS:       for (int j = 0; j < W; j++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=lb inter false
                if (refill && (j % PIXELS_PER_CYCLE) == 0) {
                    pix_pack_t p = in.read();
                    for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                        lb[spare][j + i] = p.range(8 * i + 7, 8 * i);
                    }
                }
                pix_t rowv[NSLOT][KS];
#pragma HLS ARRAY_PARTITION variable=rowv complete dim=0
                pix_t win[KS][KS];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0
                for (int q = 0; q < NSLOT; q++)
                    for (int b = 0; b < KS; b++) {
#pragma HLS UNROLL
                        int c = j + b - PAD;
                        rowv[q][b] = (c >= 0 && c < W) ? lb[q][c] : (pix_t)0;
                    }
                for (int a = 0; a < KS; a++)
                    for (int b = 0; b < KS; b++) {
#pragma HLS UNROLL
                        win[a][b] = rowv[sl[a]][b];
                    }
                for (int m = 0; m < M_PAR; m++) {
#pragma HLS UNROLL
                    acc_t s = 0;
                    for (int a = 0; a < KS; a++)
                        for (int b = 0; b < KS; b++) {
#pragma HLS UNROLL
                            s += (acc_t)win[a][b] * (acc_t)kr[m][a][b];
                        }
                    acc[m][r][j] += s;
                }
            }
            top = (top == NSLOT - 1) ? (ap_uint<3>)0 : (ap_uint<3>)(top + 1);
            spare = (spare == NSLOT - 1) ? (ap_uint<3>)0 : (ap_uint<3>)(spare + 1);
        }
      }
      for (int m = 0; m < M_PAR; m++)
        for (int r = 0; r < R; r++)
          for (int j = 0; j < W; j++) {
#pragma HLS PIPELINE II=1
              out.write(acc[m][r][j]);
          }
    }
}

static void collector(hls::stream<acc_t> s[NUM_THREADS], acc_t output[COUT][NUM_THREADS][R][W]) {
    for (int g = 0; g < NGROUP; g++)
      for (int m = 0; m < M_PAR; m++)
        for (int r = 0; r < R; r++)
          for (int j = 0; j < W; j++) {
#pragma HLS PIPELINE II=1
              for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                  output[g * M_PAR + m][t][r][j] = s[t].read();
              }
          }
}

void top_function(const pix_t input[CIN][H][W], const data_t weights[COUT][CIN][KS][KS],
                  acc_t output[COUT][NUM_THREADS][R][W]) {
#pragma HLS ARRAY_PARTITION variable=input cyclic factor=PIXELS_PER_CYCLE_c dim=3
#pragma HLS ARRAY_PARTITION variable=output complete dim=2
#pragma HLS DATAFLOW
    hls::stream<pix_pack_t> in_s[NUM_THREADS];
#pragma HLS STREAM variable=in_s depth=64
    hls::stream<data_t> w_s[NUM_THREADS];
#pragma HLS STREAM variable=w_s depth=WS_DEPTH_c
    hls::stream<acc_t> out_s[NUM_THREADS];
#pragma HLS STREAM variable=out_s depth=64
    loader(input, in_s);
    wbcast(weights, w_s);
ENG: for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
        engine(in_s[t], w_s[t], out_s[t]);
    }
    collector(out_s, output);
}
