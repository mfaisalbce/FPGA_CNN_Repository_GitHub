// Author: Dr. M Faisal Siddiqui

#include "ConvLayer_1.h"

// Top-level function for HLS synthesis
int top_function(float input[32][32], data_t weights[61470]) {
    // Intermediate feature maps
    float C1[6][28][28];
    float A2[6][14][14];
    float C3[16][10][10];
    float A4[16][5][5];
    float F5[120];
    float F6[84];
    float F7[10];
    int8_t predicted_class;

    // Weight pointers
    data_t* w_conv1 = weights;               // 0
    data_t* w_conv3 = weights + 150;         // 150
    data_t* w_fc5   = weights + 2550;        // 150 + 2400
    data_t* w_fc6   = weights + 50550;       // 2550 + 48000
    data_t* w_fc7   = weights + 60630;       // 50550 + 10080

    // Forward pass
    Conv_Layer1:
    ConvLayer_1(input, C1, w_conv1);
    MaxpoolLayer_2(C1, A2);
    Conv_Layer3:
    ConvLayer_3(A2, C3, w_conv3);
    MaxpoolLayer_4(C3, A4);
    FullyConnLayer_5(A4, F5, w_fc5);
    FullyConnLayer_6(F5, F6, w_fc6);
    FullyConnLayer_7(F6, F7, w_fc7);
    Softmax_1_8(F7, predicted_class);

    return predicted_class;
}


