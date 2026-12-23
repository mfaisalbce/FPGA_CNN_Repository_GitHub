% Author: Dr. M Faisal Siddiqui
clear all
clc
% Load the image
img = imread('input/n01440764_10026.jpg');
%img = imread('input/ILSVRC2012_val_00000236.jpg');
%img = imread('cameraman.tif');
% Read the original image
img = imresize(img, [224 224]);     % force 224x224
img_gray = rgb2gray(img);           % convert to grayscale
img_gray = uint8(img_gray);         % use 8-bit integers

% Open header file for writing
fid = fopen('image1.h','w');

% Write header guards
fprintf(fid, '#ifndef IMAGE_H\n');
fprintf(fid, '#define IMAGE_H\n\n');

% Define array
fprintf(fid, 'unsigned char input_image[224][224] = {\n');

for i = 1:224
    fprintf(fid, '    {');
    for j = 1:224
        if j < 224
            fprintf(fid, '%d, ', img_gray(i,j));
        else
            fprintf(fid, '%d', img_gray(i,j));
        end
    end
    if i < 224
        fprintf(fid, '},\n');
    else
        fprintf(fid, '}\n');
    end
end

fprintf(fid, '};\n\n');
fprintf(fid, '#endif // IMAGE_H\n');

% Close file
fclose(fid);


