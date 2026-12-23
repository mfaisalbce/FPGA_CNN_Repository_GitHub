// Author: Dr. M Faisal Siddiqui
#include "lenet.h"

// ============================================================================
// Generic Phase V convolution layer ("valid" convolution, stride 1).
// IT: input element type, IH: input height = width, CI/CO: channels, KS: kernel,
// KT: engines (row bands), MP: output filters per engine, P: input elements per word.
// ============================================================================
template<typename IT, int P> struct pack_t { IT v[P]; };

template<typename IT, int IH, int CI, int CO, int KS, int KT, int MP, int P>
struct ConvLayer {
    static const int OH = IH - KS + 1;
    static const int R = OH / KT;
    static const int SEG = R + KS - 1;
    static const int NG = CO / MP;
    static const int NPK = IH / P;
    typedef pack_t<IT, P> pk;

    static void loader(const IT in[CI][IH][IH], hls::stream<pk> s[KT]) {
        for (int g = 0; g < NG; g++)
          for (int ci = 0; ci < CI; ci++)
            for (int rl = 0; rl < SEG; rl++)
              for (int t = 0; t < KT; t++)
                for (int c = 0; c < NPK; c++) {
#pragma HLS PIPELINE II=1
                    pk p;
                    for (int i = 0; i < P; i++) {
#pragma HLS UNROLL
                        p.v[i] = in[ci][t * R + rl][c * P + i];
                    }
                    s[t].write(p);
                }
    }
    static void wbcast(const data_t w[], hls::stream<data_t> s[KT]) {
        for (int g = 0; g < NG; g++)
          for (int ci = 0; ci < CI; ci++)
            for (int m = 0; m < MP; m++)
              for (int k = 0; k < KS * KS; k++) {
#pragma HLS PIPELINE II=1
                  data_t v = w[((g * MP + m) * CI + ci) * KS * KS + k];
                  for (int t = 0; t < KT; t++) {
#pragma HLS UNROLL
                      s[t].write(v);
                  }
              }
    }
    static void engine(hls::stream<pk> &in, hls::stream<data_t> &ws, hls::stream<acc_t> &out) {
        const int NS = KS + 1;
        IT lb[NS][IH];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
#pragma HLS ARRAY_PARTITION variable=lb cyclic factor=5 dim=2
        acc_t acc[MP][R][OH];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1
        data_t kr[MP][KS][KS];
#pragma HLS ARRAY_PARTITION variable=kr complete dim=0
        for (int g = 0; g < NG; g++) {
          for (int r = 0; r < R; r++)
            for (int j = 0; j < OH; j++) {
#pragma HLS PIPELINE II=1
                for (int m = 0; m < MP; m++) {
#pragma HLS UNROLL
                    acc[m][r][j] = 0;
                }
            }
          for (int ci = 0; ci < CI; ci++) {
            for (int m = 0; m < MP; m++)
              for (int k = 0; k < KS * KS; k++) {
#pragma HLS PIPELINE II=1
                  kr[m][k / KS][k % KS] = ws.read();
              }
            for (int r = 0; r < KS; r++)
              for (int c = 0; c < NPK; c++) {
#pragma HLS PIPELINE II=1
                  pk p = in.read();
                  for (int i = 0; i < P; i++) {
#pragma HLS UNROLL
                      lb[r][c * P + i] = p.v[i];
                  }
              }
            ap_uint<4> top = 0, spare = KS;
            for (int r = 0; r < R; r++) {
                const bool refill = (r + KS) < SEG;
                ap_uint<4> sl[KS];
#pragma HLS ARRAY_PARTITION variable=sl complete
                for (int a = 0; a < KS; a++) {
#pragma HLS UNROLL
                    int x = top + a; sl[a] = (x >= NS) ? x - NS : x;
                }
                for (int j = 0; j < OH; j++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=lb inter false
                    if (refill && j < NPK) {          // next row streams in while this row is computed
                        pk p = in.read();
                        for (int i = 0; i < P; i++) {
#pragma HLS UNROLL
                            lb[spare][j * P + i] = p.v[i];
                        }
                    }
                    IT rowv[NS][KS];
#pragma HLS ARRAY_PARTITION variable=rowv complete dim=0
                    for (int q = 0; q < NS; q++)
                        for (int b = 0; b < KS; b++) {
#pragma HLS UNROLL
                            rowv[q][b] = lb[q][j + b];
                        }
                    for (int m = 0; m < MP; m++) {
#pragma HLS UNROLL
                        acc_t s = acc[m][r][j];
                        for (int a = 0; a < KS; a++)
                            for (int b = 0; b < KS; b++) {
#pragma HLS UNROLL
                                s += (acc_t)rowv[sl[a]][b] * (acc_t)kr[m][a][b];
                            }
                        acc[m][r][j] = s;
                    }
                }
                top = (top == NS - 1) ? (ap_uint<4>)0 : (ap_uint<4>)(top + 1);
                spare = (spare == NS - 1) ? (ap_uint<4>)0 : (ap_uint<4>)(spare + 1);
            }
          }
          for (int m = 0; m < MP; m++)
            for (int r = 0; r < R; r++)
              for (int j = 0; j < OH; j++) {
#pragma HLS PIPELINE II=1
                  out.write(acc[m][r][j]);
              }
        }
    }
    static void collector(hls::stream<acc_t> s[KT], acc_t out[CO][OH][OH]) {
        for (int g = 0; g < NG; g++)
          for (int m = 0; m < MP; m++)
            for (int r = 0; r < R; r++)
              for (int j = 0; j < OH; j++) {
#pragma HLS PIPELINE II=1
                  for (int t = 0; t < KT; t++) {
#pragma HLS UNROLL
                      out[g * MP + m][t * R + r][j] = s[t].read();
                  }
              }
    }
    static void run(const IT in[CI][IH][IH], const data_t w[], acc_t out[CO][OH][OH]) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
        hls::stream<pk> in_s[KT];
#pragma HLS STREAM variable=in_s depth=32
        hls::stream<data_t> w_s[KT];
#pragma HLS STREAM variable=w_s depth=2*MP*KS*KS
        hls::stream<acc_t> out_s[KT];
#pragma HLS STREAM variable=out_s depth=32
        loader(in, in_s);
        wbcast(w, w_s);
        for (int t = 0; t < KT; t++) {
#pragma HLS UNROLL
            engine(in_s[t], w_s[t], out_s[t]);
        }
        collector(out_s, out);
    }
};

typedef ConvLayer<pix_t, 32, 1, 6, 5, C1_K, C1_M, 4>   C1L;   // 32x32 -> 6 x 28x28
typedef ConvLayer<acc_t, 14, 6, 16, 5, C3_K, C3_M, 2>  C3L;   // 6 x 14x14 -> 16 x 10x10

#if (28 % C1_K) || (10 % C3_K) || (6 % C1_M) || (16 % C3_M)
#error "engine count must divide the output height and M must divide the output channels"
#endif

// 2x2 max pooling followed by ReLU (as in the submitted design)
template<int C, int N>
static void pool_relu(const acc_t in[C][N][N], acc_t out[C][N / 2][N / 2]) {
    for (int c = 0; c < C; c++)
      for (int y = 0; y < N / 2; y++)
        for (int x = 0; x < N / 2; x++) {
#pragma HLS PIPELINE II=1
            acc_t m = in[c][2 * y][2 * x];
            if (in[c][2 * y][2 * x + 1] > m) m = in[c][2 * y][2 * x + 1];
            if (in[c][2 * y + 1][2 * x] > m) m = in[c][2 * y + 1][2 * x];
            if (in[c][2 * y + 1][2 * x + 1] > m) m = in[c][2 * y + 1][2 * x + 1];
            out[c][y][x] = (m > 0) ? m : (acc_t)0;
        }
}

// Fully connected layer with ReLU, U MACs per cycle (the submitted design used one)
template<int NI, int NO, int U>
static void fc_relu(const acc_t in[NI], const data_t w[NI * NO], acc_t out[NO]) {
    for (int o = 0; o < NO; o++) {
        acc_t sum = 0;
        for (int i = 0; i < NI; i += U) {
#pragma HLS PIPELINE II=1
            acc_t part = 0;
            for (int u = 0; u < U; u++) {
#pragma HLS UNROLL
                if (i + u < NI) part += in[i + u] * (acc_t)w[o * NI + i + u];
            }
            sum += part;
        }
        out[o] = (sum > 0) ? sum : (acc_t)0;
    }
}

int top_function(const pix_t input[32][32], const data_t w_conv1[NW_C1], const data_t w_conv3[NW_C3],
                 const data_t w_fc5[NW_F5], const data_t w_fc6[NW_F6], const data_t w_fc7[NW_F7]) {
#pragma HLS ARRAY_PARTITION variable=input cyclic factor=4 dim=2
#pragma HLS ARRAY_PARTITION variable=w_fc5 cyclic factor=FC_U_c
#pragma HLS ARRAY_PARTITION variable=w_fc6 cyclic factor=FC_U_c
#pragma HLS ARRAY_PARTITION variable=w_fc7 cyclic factor=FC_U_c
    pix_t in1[1][32][32];
#pragma HLS ARRAY_PARTITION variable=in1 cyclic factor=4 dim=3
    acc_t c1[6][28][28], a2[6][14][14], c3[16][10][10], a4[16][5][5];
#pragma HLS ARRAY_PARTITION variable=c1 block factor=C1_K_c dim=2
#pragma HLS ARRAY_PARTITION variable=a2 cyclic factor=2 dim=3
#pragma HLS ARRAY_PARTITION variable=c3 block factor=C3_K_c dim=2
    acc_t f4[400], f5[120], f6[84], f7[10];
#pragma HLS ARRAY_PARTITION variable=f4 cyclic factor=FC_U_c
#pragma HLS ARRAY_PARTITION variable=f5 cyclic factor=FC_U_c
#pragma HLS ARRAY_PARTITION variable=f6 cyclic factor=FC_U_c
    for (int y = 0; y < 32; y++)
        for (int x = 0; x < 32; x++) {
#pragma HLS PIPELINE II=1
            in1[0][y][x] = input[y][x];
        }
    C1L::run(in1, w_conv1, c1);
    pool_relu<6, 28>(c1, a2);
    C3L::run(a2, w_conv3, c3);
    pool_relu<16, 10>(c3, a4);
    for (int k = 0; k < 16; k++)
        for (int y = 0; y < 5; y++)
            for (int x = 0; x < 5; x++) {
#pragma HLS PIPELINE II=1
                f4[k * 25 + y * 5 + x] = a4[k][y][x];
            }
    fc_relu<400, 120, FC_U>(f4, w_fc5, f5);
    fc_relu<120, 84, FC_U>(f5, w_fc6, f6);
    fc_relu<84, 10, FC_U>(f6, w_fc7, f7);
    int best = 0;
    for (int i = 1; i < 10; i++) if (f7[i] > f7[best]) best = i;
    return best;
}
