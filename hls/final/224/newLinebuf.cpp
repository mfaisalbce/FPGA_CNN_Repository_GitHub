// Author: Dr. M Faisal Siddiqui
#include <stdint.h>
#include "basic_conv.h"
#include <hls_stream.h>


#define PAD (KERNEL_SIZE/2)
#define ROWS_PER_THREAD (OUT_SIZE / NUM_THREADS)
#define SEG_ROWS (ROWS_PER_THREAD + 2*PAD)


void feed_thread(int t, int r, pix_t vals[PIXELS_PER_CYCLE], hls::stream<pix_pack_t> &stream)
{
#pragma HLS INLINE
    int start = t * ROWS_PER_THREAD - PAD;
    int end   = start + SEG_ROWS;
    if (r >= start && r < end) {
        pix_pack_t pack = 0;
        for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
            pack.range(8*(i+1)-1, 8*i) = vals[i];
        }
        stream << pack;
    }
}

void feed_and_load_segments(
    const pix_t input[IMG_SIZE][IMG_SIZE],
    hls::stream<pix_pack_t> row_streams[NUM_THREADS])
{
#pragma HLS ARRAY_PARTITION variable=input cyclic factor=16 dim=2
#pragma HLS ARRAY_PARTITION variable=row_streams complete dim=1
#pragma HLS STREAM variable=row_streams depth=512


    int t_start[NUM_THREADS], t_end[NUM_THREADS];
#pragma HLS ARRAY_PARTITION variable=t_start complete
#pragma HLS ARRAY_PARTITION variable=t_end complete

    for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
        t_start[t] = t * ROWS_PER_THREAD - PAD;   // padded start
        t_end[t]   = t_start[t] + SEG_ROWS;       // padded end
    }

    for (int r = -PAD; r < OUT_SIZE + PAD; r++) {
        for (int c = 0; c < IMG_SIZE; c += PIXELS_PER_CYCLE) {
#pragma HLS PIPELINE II=1
            pix_t vals[PIXELS_PER_CYCLE];
#pragma HLS ARRAY_PARTITION variable=vals complete

            // fetch 1 cycle worth of pixels (with padding)
            for (int i = 0; i < PIXELS_PER_CYCLE; i++) {
#pragma HLS UNROLL
                int col = c + i;
                vals[i] = (r >= 0 && r < IMG_SIZE && col < IMG_SIZE) ? input[r][col] : (pix_t)0;
            }

            // send to the responsible thread only
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                if (r >= t_start[t] && r < t_end[t]) {
                    feed_thread(t, r, vals, row_streams[t]);
                }
            }
        }
    }
}


// -------------------- compute_conv_stream with padding --------------------
void compute_conv_stream(hls::stream<pix_pack_t> &row_stream,
                         hls::stream<acc_t> &out_stream,
                         data_t kernel[KERNEL_SIZE][KERNEL_SIZE],
                         int segment_index)
{
    const int rows_per_thread = OUT_SIZE / NUM_THREADS;

    pix_t line_buffer[KERNEL_SIZE][IMG_SIZE];
//#pragma HLS ARRAY_PARTITION variable=line_buffer complete dim=0

//#pragma HLS ARRAY_PARTITION variable=line_buffer complete dim=1
#pragma HLS ARRAY_PARTITION variable=line_buffer cyclic factor=16 dim=2

//#pragma HLS ARRAY_PARTITION variable=line_buffer complete dim=2
    // Helper to unpack pix_pack_t into pix_t array
    auto unpack = [](pix_pack_t pack, pix_t out[PIXELS_PER_CYCLE]){
#pragma HLS INLINE
        for(int i=0;i<PIXELS_PER_CYCLE;i++){
#pragma HLS UNROLL
            out[i] = pack.range(8*(i+1)-1, 8*i);
        }
    };

    int c = 0;
    // Pre-fill line buffer with first KERNEL_SIZE rows
    for(int r=0;r<KERNEL_SIZE;r++){
        for(c=0;c<IMG_SIZE;c+=PIXELS_PER_CYCLE){
#pragma HLS PIPELINE II=1
            pix_pack_t pack = row_stream.read();
            pix_t vals[PIXELS_PER_CYCLE];
#pragma HLS ARRAY_PARTITION variable=vals complete
            unpack(pack, vals);
            for(int i=0;i<PIXELS_PER_CYCLE;i++){
#pragma HLS UNROLL
                line_buffer[r][c+i] = vals[i];
            }
        }
    }

    // Main row processing
    for(int r=0;r<rows_per_thread;r++){
        if(r>0){
            // Shift line buffer up
            for(int k=0;k<KERNEL_SIZE-1;k++){
                for(int col=0;col<IMG_SIZE;col++){
#pragma HLS PIPELINE II=1
                    line_buffer[k][col] = line_buffer[k+1][col];
                }
            }
            // Fill last row from stream
            for(c=0;c<IMG_SIZE;c+=PIXELS_PER_CYCLE){
#pragma HLS PIPELINE II=1
                pix_pack_t pack = row_stream.read();
                pix_t vals[PIXELS_PER_CYCLE];
#pragma HLS ARRAY_PARTITION variable=vals complete
                unpack(pack, vals);
                for(int i=0;i<PIXELS_PER_CYCLE;i++){
#pragma HLS UNROLL
                    line_buffer[KERNEL_SIZE-1][c+i] = vals[i];
                }
            }
        }

        // Convolve
        for(int j=0;j<OUT_SIZE;j++){
#pragma HLS PIPELINE II=1
            acc_t sum = 0;
            for(int ki=0;ki<KERNEL_SIZE;ki++){
#pragma HLS UNROLL
                for(int kj=0;kj<KERNEL_SIZE;kj++){
#pragma HLS UNROLL
                    int col = j+kj-KERNEL_SIZE/2;
                    pix_t pix = (col>=0 && col<IMG_SIZE)?line_buffer[ki][col]:(pix_t)0;
                    sum += (acc_t)pix * (acc_t)kernel[ki][kj];
                }
            }
                            out_stream.write(sum);   // R2 M5: border columns computed (zero-padded input)
        }
    }
}


// -------------------- Thread worker with DATAFLOW --------------------
// Now consumes the per-thread packed stream directly
void conv_layer_thread(hls::stream<pix_pack_t> &input_stream, // packed pixels
                       hls::stream<data_t> &kernel_stream,
                       hls::stream<acc_t> &out_stream,
                       int segment_index) {
    // Reconstruct kernel
    data_t kernel[KERNEL_SIZE][KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=kernel complete dim=0
    for (int ki = 0; ki < KERNEL_SIZE; ki++) {
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS PIPELINE II=1
            kernel[ki][kj] = kernel_stream.read();
        }
    }

    // Directly run compute on the incoming per-thread packed stream
#pragma HLS DATAFLOW
    compute_conv_stream(input_stream, out_stream, kernel, segment_index);
}


// -------------------- Kernel broadcast --------------------
void broadcast_kernel(const data_t kernel[KERNEL_SIZE][KERNEL_SIZE],
                      hls::stream<data_t> kernel_streams[NUM_THREADS]) {

    for (int ki = 0; ki < KERNEL_SIZE; ki++) {
        for (int kj = 0; kj < KERNEL_SIZE; kj++) {
#pragma HLS PIPELINE II=1
            data_t val = kernel[ki][kj];
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                kernel_streams[t].write(val);
            }
        }
    }
}


// -------------------- Write-back --------------------
void write_back_thread(hls::stream<acc_t> &in_stream,
                       acc_t out_buf[ROWS_PER_THREAD][OUT_SIZE]) {
    const int rows_per_thread = OUT_SIZE / NUM_THREADS;
    for (int r = 0; r < rows_per_thread; r++) {
        for (int c = 0; c < OUT_SIZE; c++) {
#pragma HLS PIPELINE II=1
            out_buf[r][c] = in_stream.read();
        }
    }
}


void conv_thread_pipeline(hls::stream<pix_pack_t> &in_stream,
                          hls::stream<data_t> &kernel_stream,
                          acc_t out_shard[ROWS_PER_THREAD][OUT_SIZE],
                          int tid) {

    hls::stream<acc_t> out_stream;
#pragma HLS STREAM variable=out_stream depth=512
#pragma HLS DATAFLOW
    // Read kernel and run convolution
    conv_layer_thread(in_stream, kernel_stream, out_stream, tid);

    // Write-back
    write_back_thread(out_stream, out_shard);
}


// -------------------- Store merged output --------------------
void store_output_from_shards(acc_t output[OUT_SIZE][OUT_SIZE],
                              acc_t output_shards[NUM_THREADS][ROWS_PER_THREAD][OUT_SIZE]) {
#pragma HLS ARRAY_PARTITION variable=output complete dim=1
//#pragma HLS ARRAY_PARTITION variable=output_shards cyclic factor=8 dim=1

    const int rows_per_thread = OUT_SIZE / NUM_THREADS;
    for (int r = 0; r < rows_per_thread; r++) {
        for (int c = 0; c < OUT_SIZE; c++) {
#pragma HLS PIPELINE II=1
            for (int t = 0; t < NUM_THREADS; t++) {
#pragma HLS UNROLL
                output[r + t * rows_per_thread][c] = output_shards[t][r][c];
            }
        }
    }
}


void conv_layer(const pix_t input[IMG_SIZE][IMG_SIZE],
                acc_t output[OUT_SIZE][OUT_SIZE],
                data_t kernel[KERNEL_SIZE][KERNEL_SIZE])
{
#pragma HLS DATAFLOW

    // NOTE: only feed_and_load_segments reads 'input' (single reader)
    hls::stream<pix_pack_t> in_streams[NUM_THREADS];
#pragma HLS STREAM variable=in_streams depth=512
#pragma HLS ARRAY_PARTITION variable=in_streams complete dim=1

    hls::stream<data_t> kernel_streams[NUM_THREADS];
#pragma HLS STREAM variable=kernel_streams depth=9
#pragma HLS ARRAY_PARTITION variable=kernel_streams complete dim=1


    // Single shared output shards (unchanged)
    static acc_t output_shards[NUM_THREADS][ROWS_PER_THREAD][OUT_SIZE];
    #pragma HLS BIND_STORAGE variable=output_shards type=ram_2p impl=bram
    #pragma HLS ARRAY_PARTITION variable=output_shards complete dim=1


    feed_and_load_segments(input, in_streams);

    // Broadcast kernel to per-thread kernel streams
    broadcast_kernel(kernel, kernel_streams);

    // For each thread: compute -> write-back (these are concurrent in DATAFLOW)
    THREAD_LOOP:
        for (int t = 0; t < NUM_THREADS; t++) {
    #pragma HLS UNROLL
            conv_thread_pipeline(in_streams[t], kernel_streams[t], output_shards[t], t);
        }

        // Merge all output shards into final output
        store_output_from_shards(output, output_shards);
}


