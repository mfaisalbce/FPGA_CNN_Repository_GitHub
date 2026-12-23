// Author: Dr. M Faisal Siddiqui
// Multi-channel k x k "same" convolution layer (R2 M3, R3 #1) built from the
// Phase V row-segmented engine. K engines split the output rows into bands; each
// engine applies M_PAR output filters to the same window (output-channel
// parallelism inside the engine) and accumulates over all CIN input channels on chip.
// Examples:  56x56, 64 -> 64:  -DH=56 -DCIN=64 -DCOUT=64 -DNUM_THREADS=8 -DM_PAR=4
//            Pandey [34] workload, 28x28, nine 3x3 filters: -DH=28 -DCIN=1 -DCOUT=9 -DM_PAR=9 -DNUM_THREADS=4
#ifndef CONVMC_H
#define CONVMC_H
#include <ap_int.h>
#include <hls_stream.h>
#ifndef H
#define H 56
#endif
#define W H
#ifndef CIN
#define CIN 64
#endif
#ifndef COUT
#define COUT 64
#endif
#ifndef KS
#define KS 3
#endif
#ifndef NUM_THREADS
#define NUM_THREADS 8
#endif
#ifndef M_PAR
#define M_PAR 4
#endif
#ifndef PIXELS_PER_CYCLE
#define PIXELS_PER_CYCLE 8
#endif
#define PAD (KS/2)
#define R (H/NUM_THREADS)
#define SEG_ROWS (R + 2*PAD)
#define NGROUP (COUT/M_PAR)
#if (H % NUM_THREADS) || (COUT % M_PAR) || (W % PIXELS_PER_CYCLE)
#error "NUM_THREADS must divide H, M_PAR must divide COUT, P must divide W"
#endif
typedef ap_uint<8>  pix_t;    // 8-bit activation
typedef ap_int<8>   data_t;   // 8-bit weight
typedef ap_int<32>  acc_t;    // exact integer accumulator
typedef ap_uint<8*PIXELS_PER_CYCLE> pix_pack_t;
// Vitis HLS 2020.2 does not expand macros in #pragma HLS arguments: named constants for pragmas.
static const int NUM_THREADS_c = NUM_THREADS;
static const int PIXELS_PER_CYCLE_c = PIXELS_PER_CYCLE;
static const int PPC2_c = 2*PIXELS_PER_CYCLE;
static const int WS_DEPTH_c = 4*M_PAR*KS*KS;
void top_function(const pix_t input[CIN][H][W], const data_t weights[COUT][CIN][KS][KS],
                  acc_t output[COUT][NUM_THREADS][R][W]);   // v8: band-major, same layout as [COUT][H][W]
#endif
