// Author: Dr. M Faisal Siddiqui
#include "basic_conv.h"

//void conv_layer(float input[IMG_SIZE][IMG_SIZE], float output[IMG_SIZE][IMG_SIZE], float kernel[KERNEL_SIZE][KERNEL_SIZE])
//void top_function(const data_t input[32][32], data_t C1_value[6][28][28], data_t weights[150])
void top_function(
		const pix_t input[IMG_SIZE][IMG_SIZE],
		                acc_t output[OUT_SIZE][OUT_SIZE],
		                data_t kernel[KERNEL_SIZE][KERNEL_SIZE]
)
{
#pragma HLS DATAFLOW
	//vgg16_first_layer_16oc(input, output, kernel);
	conv_layer(input, output, kernel);
}
