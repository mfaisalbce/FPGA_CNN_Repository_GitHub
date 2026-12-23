// Author: Dr. M Faisal Siddiqui
// LeNet-5 for the CMC revision: C1 and C3 use the Phase V row-segmented engine
// (circular line buffer, refill overlapped with compute, M_PAR filters per engine),
// fully connected layers are pipelined with U MACs per cycle (R3 #2).
// Configurations (set by -D flags, see run_all.tcl):
//   ZU7EV  : C1_K=4 C1_M=2  C3_K=2 C3_M=4  FC_U=16
//   ZedBoard (xc7z020): C1_K=2 C1_M=1  C3_K=2 C3_M=1  FC_U=4
// Number formats (R2 M8): IN_SHIFT=4 -> 4-bit input (0..15); IN_SHIFT=0 -> 8-bit input.
#ifndef LENET_H
#define LENET_H
#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_stream.h>

#ifndef C1_K
#define C1_K 4
#endif
#ifndef C1_M
#define C1_M 2
#endif
#ifndef C3_K
#define C3_K 2
#endif
#ifndef C3_M
#define C3_M 4
#endif
#ifndef FC_U
#define FC_U 16
#endif
#ifndef ACC_W
#define ACC_W 20
#define ACC_I 12
#endif
#ifndef IN_SHIFT
#define IN_SHIFT 4
#endif

typedef ap_ufixed<9,9>         pix_t;    // input pixel after shift
typedef ap_fixed<12,4>         data_t;   // weights
typedef ap_fixed<ACC_W,ACC_I>  acc_t;    // activations / accumulators

#define NW_C1 150
#define NW_C3 2400
#define NW_F5 48000
#define NW_F6 10080
#define NW_F7 840
// Vitis HLS 2020.2 does not expand macros in #pragma HLS arguments: named constants for pragmas.
static const int C1_K_c = C1_K;
static const int C3_K_c = C3_K;
static const int FC_U_c = FC_U;

int top_function(const pix_t input[32][32], const data_t w_conv1[NW_C1], const data_t w_conv3[NW_C3],
                 const data_t w_fc5[NW_F5], const data_t w_fc6[NW_F6], const data_t w_fc7[NW_F7]);
#endif
