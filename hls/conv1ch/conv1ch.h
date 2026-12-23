// Author: Dr. M Faisal Siddiqui
// Single-channel k x k "same" convolution layer, all optimization phases.
// Revision for CMC (R2 M5, M6, M7). Select with -DPHASE=<n> (1..5) and -DNUM_THREADS=<K>.
//   PHASE 1: one datapath, kernel loops unrolled, column loop pipelined at II=1 (float)
//   PHASE 2: + K row-band engines in one DATAFLOW region, intermediate arrays (float)
//   PHASE 3: + per-engine line buffers, complete partitioning, fixed-point types
//   PHASE 4: + streams between loader, engines and collector (submitted design, border fix)
//   PHASE 5: + circular line buffer, refill overlapped with compute, streamed collector
// The sequential baseline (PHASE 0) is the unchanged code in ../baseline_*.
#ifndef CONV1CH_H
#define CONV1CH_H
#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_stream.h>

#ifndef PHASE
#define PHASE 5
#endif
#ifndef IMG_SIZE
#define IMG_SIZE 224
#endif
#ifndef KERNEL_SIZE
#define KERNEL_SIZE 3
#endif
#ifndef NUM_THREADS
#define NUM_THREADS 16
#endif
#ifndef PIXELS_PER_CYCLE
#define PIXELS_PER_CYCLE 8
#endif
#ifndef ACC_W
#define ACC_W 20
#define ACC_I 12
#endif

#define OUT_SIZE IMG_SIZE
#define PAD (KERNEL_SIZE/2)
#define ROWS_PER_THREAD (OUT_SIZE/NUM_THREADS)
#define SEG_ROWS (ROWS_PER_THREAD + 2*PAD)
#if (OUT_SIZE % NUM_THREADS) != 0
#error "NUM_THREADS must divide OUT_SIZE"
#endif
#if (IMG_SIZE % PIXELS_PER_CYCLE) != 0
#error "PIXELS_PER_CYCLE must divide IMG_SIZE"
#endif

#if PHASE < 3
typedef float pix_t;
typedef float data_t;
typedef float acc_t;
#else
typedef ap_ufixed<9,9>         pix_t;   // 0..255
typedef ap_int<8>              data_t;  // kernel coefficient
typedef ap_fixed<ACC_W,ACC_I>  acc_t;   // accumulator / output
#endif
typedef ap_uint<8*PIXELS_PER_CYCLE> pix_pack_t;
// Vitis HLS 2020.2 does not expand macros in #pragma HLS arguments: named constants for pragmas.
static const int KERNEL_SIZE_c = KERNEL_SIZE;
static const int NUM_THREADS_c = NUM_THREADS;
static const int PIXELS_PER_CYCLE_c = PIXELS_PER_CYCLE;
static const int PPC2_c = 2*PIXELS_PER_CYCLE;

// v8: Phase 5 output is declared band-major ([engine][row in band][col], same memory layout as
// [engine*ROWS_PER_THREAD + row][col]) so each engine writes its own bank with a static index.
#if PHASE == 5
#define OUT_DECL(name) acc_t name[NUM_THREADS][ROWS_PER_THREAD][OUT_SIZE]
#else
#define OUT_DECL(name) acc_t name[OUT_SIZE][OUT_SIZE]
#endif
void top_function(const pix_t input[IMG_SIZE][IMG_SIZE], OUT_DECL(output),
                  const data_t kernel[KERNEL_SIZE][KERNEL_SIZE]);
#endif
