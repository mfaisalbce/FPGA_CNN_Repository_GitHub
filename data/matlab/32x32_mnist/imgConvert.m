% Author: Dr. M Faisal Siddiqui
% pad_28x28_to_32x32.m
% Take a 28x28 image and pad to 32x32 for HLS input.

clear; clc;

%% Load 28x28 image
%img28 = imread('input/img_8.jpg'); %3
%img28 = imread('input/img_1.jpg');%2
%img28 = imread('input/img_7.jpg');%0
img28 = imread('input/img_6.jpg');%7
if size(img28,3) > 1
    img28 = rgb2gray(img28);         % grayscale if RGB
end
img28 = im2uint8(img28);

[h, w] = size(img28);
if h ~= 28 || w ~= 28
    error('Input image must be 28x28, got %dx%d', h, w);
end

%% Pad to 32x32 (2 pixels on each side)
img32 = zeros(32,32,'uint8');
img32(3:30, 3:30) = img28;

%% Write to C initializer
filename = 'input_32x32.c';
fid = fopen(filename, 'w');
if fid < 0, error('Cannot open file'); end

fprintf(fid, 'const uint8_t input_img[32][32] = {\n');
for r = 1:32
    fprintf(fid, '  {');
    for c = 1:32
        fprintf(fid, '%d', img32(r,c));
        if c < 32
            fprintf(fid, ', ');
        end
    end
    if r < 32
        fprintf(fid, '},\n');
    else
        fprintf(fid, '}\n');
    end
end
fprintf(fid, '};\n');
fclose(fid);

fprintf('Wrote padded 32x32 C array -> %s\n', filename);
