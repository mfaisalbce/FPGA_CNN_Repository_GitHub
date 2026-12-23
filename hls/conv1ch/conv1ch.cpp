// Author: Dr. M Faisal Siddiqui
#include "conv1ch.h"

// ---------------------------------------------------------------- helpers
static inline bool in_img(int r, int c) { return r >= 0 && r < IMG_SIZE && c >= 0 && c < IMG_SIZE; }

#if PHASE == 1
// ================================================================ PHASE 1
void top_function(const pix_t input[IMG_SIZE][IMG_SIZE], acc_t output[OUT_SIZE][OUT_SIZE],
                  const data_t kernel[KERNEL_SIZE][KERNEL_SIZE]) {
#pragma HLS ARRAY_PARTITION variable=input cyclic factor=KERNEL_SIZE_c dim=1
#pragma HLS ARRAY_PARTITION variable=input cyclic factor=KERNEL_SIZE_c dim=2
#pragma HLS ARRAY_PARTITION variable=kernel complete dim=0
ROW: for (int i = 0; i < OUT_SIZE; i++) {
COL:   for (int j = 0; j < OUT_SIZE; j++) {
#pragma HLS PIPELINE II=1
            acc_t sum = 0;
            for (int ki = 0; ki < KERNEL_SIZE; ki++) {
#pragma HLS UNROLL
                for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS UNROLL
                    int r = i + ki - PAD, c = j + kj - PAD;
                    pix_t v = in_img(r, c) ? input[r][c] : (pix_t)0;
                    sum += (acc_t)v * (acc_t)kernel[ki][kj];
                }
            }
            output[i][j] = sum;
        }
    }
}

#elif PHASE == 2 || PHASE == 3
// ================================================================ PHASE 2 / 3
// Loader copies each band (with halo rows) into an intermediate array; K engines
// run concurrently under DATAFLOW; a collector copies the K output bands back.
static void load_bands(const pix_t input[IMG_SIZE][IMG_SIZE],
                       pix_t band[NUM_THREADS][SEG_ROWS][IMG_SIZE]) {
    for (int r = 0; r < SEG_ROWS; r++)
        for (int c = 0; c < IMG_SIZE; c++) {
#pragma HLS PIPELINE II=1
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                int gr = t * ROWS_PER_THREAD - PAD + r;
                band[t][r][c] = (gr >= 0 && gr < IMG_SIZE) ? input[gr][c] : (pix_t)0;
            }
        }
}

// One private kernel copy per engine, so every DATAFLOW array has a single reader.
static void copy_kernels(const data_t kernel[KERNEL_SIZE][KERNEL_SIZE],
                         data_t kall[NUM_THREADS][KERNEL_SIZE][KERNEL_SIZE]) {
    for (int ki = 0; ki < KERNEL_SIZE; ki++)
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS PIPELINE II=1
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                kall[t][ki][kj] = kernel[ki][kj];
            }
        }
}

static void engine(const pix_t band[SEG_ROWS][IMG_SIZE], acc_t obuf[ROWS_PER_THREAD][OUT_SIZE],
                   const data_t kernel[KERNEL_SIZE][KERNEL_SIZE]) {
    data_t kr[KERNEL_SIZE][KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=kr complete dim=0
    for (int ki = 0; ki < KERNEL_SIZE; ki++)
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS PIPELINE II=1
            kr[ki][kj] = kernel[ki][kj];
        }
#if PHASE == 2
    // reads the band array directly (no line buffer)
    for (int i = 0; i < ROWS_PER_THREAD; i++)
        for (int j = 0; j < OUT_SIZE; j++) {
#pragma HLS PIPELINE II=1
            acc_t sum = 0;
            for (int ki = 0; ki < KERNEL_SIZE; ki++)
                for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS UNROLL
                    int c = j + kj - PAD;
                    pix_t v = (c >= 0 && c < IMG_SIZE) ? band[i + ki][c] : (pix_t)0;
                    sum += (acc_t)v * (acc_t)kr[ki][kj];
                }
            obuf[i][j] = sum;
        }
#else
    // PHASE 3: k-row line buffer, shifted up between output rows
    pix_t lb[KERNEL_SIZE][IMG_SIZE];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
#pragma HLS ARRAY_PARTITION variable=lb cyclic factor=16 dim=2
    for (int r = 0; r < KERNEL_SIZE; r++)
        for (int c = 0; c < IMG_SIZE; c++) {
#pragma HLS PIPELINE II=1
            lb[r][c] = band[r][c];
        }
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
        if (i > 0) {
            for (int k = 0; k < KERNEL_SIZE - 1; k++)
                for (int c = 0; c < IMG_SIZE; c++) {
#pragma HLS PIPELINE II=1
                    lb[k][c] = lb[k + 1][c];
                }
            for (int c = 0; c < IMG_SIZE; c++) {
#pragma HLS PIPELINE II=1
                lb[KERNEL_SIZE - 1][c] = band[i + KERNEL_SIZE - 1][c];
            }
        }
        for (int j = 0; j < OUT_SIZE; j++) {
#pragma HLS PIPELINE II=1
            acc_t sum = 0;
            for (int ki = 0; ki < KERNEL_SIZE; ki++)
                for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS UNROLL
                    int c = j + kj - PAD;
                    pix_t v = (c >= 0 && c < IMG_SIZE) ? lb[ki][c] : (pix_t)0;
                    sum += (acc_t)v * (acc_t)kr[ki][kj];
                }
            obuf[i][j] = sum;
        }
    }
#endif
}

static void collect(acc_t obuf[NUM_THREADS][ROWS_PER_THREAD][OUT_SIZE], acc_t output[OUT_SIZE][OUT_SIZE]) {
    for (int r = 0; r < ROWS_PER_THREAD; r++)
        for (int c = 0; c < OUT_SIZE; c++) {
#pragma HLS PIPELINE II=1
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                output[t * ROWS_PER_THREAD + r][c] = obuf[t][r][c];
            }
        }
}

void top_function(const pix_t input[IMG_SIZE][IMG_SIZE], acc_t output[OUT_SIZE][OUT_SIZE],
                  const data_t kernel[KERNEL_SIZE][KERNEL_SIZE]) {
#pragma HLS ARRAY_PARTITION variable=output complete dim=1
#pragma HLS DATAFLOW
    pix_t band[NUM_THREADS][SEG_ROWS][IMG_SIZE];
#pragma HLS ARRAY_PARTITION variable=band complete dim=1
#if PHASE == 2
#pragma HLS ARRAY_PARTITION variable=band cyclic factor=KERNEL_SIZE_c dim=2
#pragma HLS ARRAY_PARTITION variable=band cyclic factor=KERNEL_SIZE_c dim=3
#endif
    acc_t obuf[NUM_THREADS][ROWS_PER_THREAD][OUT_SIZE];
#pragma HLS ARRAY_PARTITION variable=obuf complete dim=1
    data_t kall[NUM_THREADS][KERNEL_SIZE][KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=kall complete dim=1
    copy_kernels(kernel, kall);
    load_bands(input, band);
ENG: for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
        engine(band[t], obuf[t], kall[t]);
    }
    collect(obuf, output);
}

#else
// ================================================================ PHASE 4 / 5 (streams)
static void unpack(pix_pack_t pack, pix_t out[PIXELS_PER_CYCLE]) {
#pragma HLS INLINE
    for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
        out[i] = pack.range(8 * (i + 1) - 1, 8 * i);
    }
}

// Loader: reads the padded input once, row by row, and sends each row (packed
// P pixels per word) to every engine whose band (with halo rows) contains it.
static void feed_and_load_segments(const pix_t input[IMG_SIZE][IMG_SIZE],
                                   hls::stream<pix_pack_t> row_streams[NUM_THREADS]) {
    for (int r = -PAD; r < OUT_SIZE + PAD; r++) {
        for (int c = 0; c < IMG_SIZE; c += PIXELS_PER_CYCLE) {
#pragma HLS PIPELINE II=1
            pix_pack_t pack = 0;
            for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                pix_t v = (r >= 0 && r < IMG_SIZE) ? input[r][c + i] : (pix_t)0;
                pack.range(8 * (i + 1) - 1, 8 * i) = v;
            }
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                int s = t * ROWS_PER_THREAD - PAD;
                if (r >= s && r < s + SEG_ROWS) row_streams[t].write(pack);
            }
        }
    }
}

#if PHASE == 5
// PHASE 5 loader: band-interleaved. Row r_local of every band is sent before row
// r_local+1 of any band, so all K engines start together and run in lockstep
// (the submitted loader sent the image in raster order, so engine t could only
// start after the bands of engines 0..t-1 had been streamed).
static void feed_interleaved(const pix_t input[IMG_SIZE][IMG_SIZE],
                             hls::stream<pix_pack_t> row_streams[NUM_THREADS]) {
    for (int rl = 0; rl < SEG_ROWS; rl++)
        for (int t = 0; t < NUM_THREADS; t++)
            for (int c = 0; c < IMG_SIZE; c += PIXELS_PER_CYCLE) {
#pragma HLS PIPELINE II=1
                int r = t * ROWS_PER_THREAD - PAD + rl;
                pix_pack_t pack = 0;
                for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                    pix_t v = (r >= 0 && r < IMG_SIZE) ? input[r][c + i] : (pix_t)0;
                    pack.range(8 * (i + 1) - 1, 8 * i) = v;
                }
                row_streams[t].write(pack);
            }
}
#endif

static void broadcast_kernel(const data_t kernel[KERNEL_SIZE][KERNEL_SIZE],
                             hls::stream<data_t> kernel_streams[NUM_THREADS]) {
    for (int ki = 0; ki < KERNEL_SIZE; ki++)
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS PIPELINE II=1
            data_t v = kernel[ki][kj];
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                kernel_streams[t].write(v);
            }
        }
}

static void engine(hls::stream<pix_pack_t> &row_stream, hls::stream<data_t> &kernel_stream,
                   hls::stream<acc_t> &out_stream) {
    data_t kr[KERNEL_SIZE][KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=kr complete dim=0
    for (int ki = 0; ki < KERNEL_SIZE; ki++)
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS PIPELINE II=1
            kr[ki][kj] = kernel_stream.read();
        }
#if PHASE == 4
    // ---- submitted engine: k-row line buffer shifted up between output rows
    pix_t lb[KERNEL_SIZE][IMG_SIZE];
#pragma HLS ARRAY_PARTITION variable=lb cyclic factor=16 dim=2
    for (int r = 0; r < KERNEL_SIZE; r++)
        for (int c = 0; c < IMG_SIZE; c += PIXELS_PER_CYCLE) {
#pragma HLS PIPELINE II=1
            pix_t v[PIXELS_PER_CYCLE];
            unpack(row_stream.read(), v);
            for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                lb[r][c + i] = v[i];
            }
        }
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        if (r > 0) {
            for (int k = 0; k < KERNEL_SIZE - 1; k++)
                for (int c = 0; c < IMG_SIZE; c++) {
#pragma HLS PIPELINE II=1
                    lb[k][c] = lb[k + 1][c];
                }
            for (int c = 0; c < IMG_SIZE; c += PIXELS_PER_CYCLE) {
#pragma HLS PIPELINE II=1
                pix_t v[PIXELS_PER_CYCLE];
                unpack(row_stream.read(), v);
                for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                    lb[KERNEL_SIZE - 1][c + i] = v[i];
                }
            }
        }
        for (int j = 0; j < OUT_SIZE; j++) {
#pragma HLS PIPELINE II=1
            acc_t sum = 0;
            for (int ki = 0; ki < KERNEL_SIZE; ki++)
                for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS UNROLL
                    int c = j + kj - PAD;
                    pix_t v = (c >= 0 && c < IMG_SIZE) ? lb[ki][c] : (pix_t)0;
                    sum += (acc_t)v * (acc_t)kr[ki][kj];
                }
            out_stream.write(sum);   // border columns now computed (R2 M5)
        }
    }
#else
    // ---- PHASE 5: circular line buffer with one spare row. Output row r uses
    // slots (r..r+k-1) mod (k+1); row r+k streams into the spare slot while row r
    // is convolved, so no row is ever copied and refill is hidden behind compute.
    const int NSLOT = KERNEL_SIZE + 1;
    // v7: line buffer padded by PAD zero columns on each side, so window reads need no bounds check.
    const int LBW = IMG_SIZE + 2 * PAD;
    pix_t lb[NSLOT][LBW];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
#pragma HLS ARRAY_PARTITION variable=lb cyclic factor=PIXELS_PER_CYCLE_c dim=2
    for (int q = 0; q < NSLOT; q++)
        for (int c = 0; c < PAD; c++) {
#pragma HLS PIPELINE II=1
            lb[q][c] = 0;
            lb[q][IMG_SIZE + PAD + c] = 0;
        }
    for (int r = 0; r < KERNEL_SIZE; r++)
        for (int c = 0; c < IMG_SIZE; c += PIXELS_PER_CYCLE) {
#pragma HLS PIPELINE II=1
            pix_t v[PIXELS_PER_CYCLE];
            unpack(row_stream.read(), v);
            for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                lb[r][PAD + c + i] = v[i];
            }
        }
    ap_uint<3> top = 0;                     // slot holding row r
    ap_uint<3> spare = KERNEL_SIZE;         // slot receiving row r+k
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        const bool refill = (r + KERNEL_SIZE) < SEG_ROWS;
        ap_uint<3> s[KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=s complete
        for (int ki = 0; ki < KERNEL_SIZE; ki++) {
#pragma HLS UNROLL
            int x = top + ki; s[ki] = (x >= NSLOT) ? x - NSLOT : x;
        }
        for (int j = 0; j < OUT_SIZE; j++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=lb inter false
#pragma HLS DEPENDENCE variable=lb intra false
            if (refill && (j % PIXELS_PER_CYCLE) == 0) {
                pix_t v[PIXELS_PER_CYCLE];
                unpack(row_stream.read(), v);
                for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                    lb[spare][PAD + j + i] = v[i];
                }
            }
            pix_t rowv[NSLOT][KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=rowv complete dim=0
            for (int q = 0; q < NSLOT; q++)
                for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS UNROLL
                    rowv[q][kj] = lb[q][j + kj];
                }
            acc_t sum = 0;
            for (int ki = 0; ki < KERNEL_SIZE; ki++)
                for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS UNROLL
                    sum += (acc_t)rowv[s[ki]][kj] * (acc_t)kr[ki][kj];
                }
            out_stream.write(sum);
        }
        top = (top == NSLOT - 1) ? (ap_uint<3>)0 : (ap_uint<3>)(top + 1);
        spare = (spare == NSLOT - 1) ? (ap_uint<3>)0 : (ap_uint<3>)(spare + 1);
    }
#endif
}

#if PHASE == 4
// submitted collector: engines write shards, merged after all engines finish
static void write_back(hls::stream<acc_t> &in, acc_t shard[ROWS_PER_THREAD][OUT_SIZE]) {
    for (int r = 0; r < ROWS_PER_THREAD; r++)
        for (int c = 0; c < OUT_SIZE; c++) {
#pragma HLS PIPELINE II=1
            shard[r][c] = in.read();
        }
}
static void store_output(acc_t shards[NUM_THREADS][ROWS_PER_THREAD][OUT_SIZE], acc_t output[OUT_SIZE][OUT_SIZE]) {
    for (int r = 0; r < ROWS_PER_THREAD; r++)
        for (int c = 0; c < OUT_SIZE; c++) {
#pragma HLS PIPELINE II=1
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                output[t * ROWS_PER_THREAD + r][c] = shards[t][r][c];
            }
        }
}
#else
// PHASE 5: collector drains all engine streams concurrently with the engines
static void collect_streams(hls::stream<acc_t> out_streams[NUM_THREADS], OUT_DECL(output)) {
    for (int r = 0; r < ROWS_PER_THREAD; r++)
        for (int c = 0; c < OUT_SIZE; c++) {
#pragma HLS PIPELINE II=1
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                output[t][r][c] = out_streams[t].read();
            }
        }
}
#endif

void top_function(const pix_t input[IMG_SIZE][IMG_SIZE], OUT_DECL(output),
                  const data_t kernel[KERNEL_SIZE][KERNEL_SIZE]) {
#pragma HLS ARRAY_PARTITION variable=input cyclic factor=PIXELS_PER_CYCLE_c dim=2
#if PHASE == 5
#pragma HLS ARRAY_PARTITION variable=output complete dim=1
#else
#pragma HLS ARRAY_PARTITION variable=output complete dim=1
#endif
#pragma HLS DATAFLOW
    hls::stream<pix_pack_t> in_streams[NUM_THREADS];
#pragma HLS STREAM variable=in_streams depth=512
    hls::stream<data_t> k_streams[NUM_THREADS];
#pragma HLS STREAM variable=k_streams depth=16
    hls::stream<acc_t> out_streams[NUM_THREADS];
#pragma HLS STREAM variable=out_streams depth=512
#if PHASE == 4
    feed_and_load_segments(input, in_streams);
#else
    feed_interleaved(input, in_streams);
#endif
    broadcast_kernel(kernel, k_streams);
#if PHASE == 4
    static acc_t shards[NUM_THREADS][ROWS_PER_THREAD][OUT_SIZE];
#pragma HLS ARRAY_PARTITION variable=shards complete dim=1
ENG: for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
        engine(in_streams[t], k_streams[t], out_streams[t]);
    }
WB: for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
        write_back(out_streams[t], shards[t]);
    }
    store_output(shards, output);
#else
ENG: for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
        engine(in_streams[t], k_streams[t], out_streams[t]);
    }
    collect_streams(out_streams, output);
#endif
}
#endif
