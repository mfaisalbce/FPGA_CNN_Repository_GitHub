% Author: Dr. M Faisal Siddiqui
clear all
clc
% Load the image
%img = imread('input/img_1.jpg');
%% Load 28x28 image
%img = imread('input/img_1.jpg');%2
%img = imread('input/img_7.jpg');%0
img = imread('input/img_8.jpg');%3
%img = imread('input/img_6.jpg');%7
%img = imread('input/rbg 38.jpg');
%img = imread('cameraman.tif');
% Read the original image
originalImage = img;

% Resize the image to 32x32 using bicubic interpolation
%resizedImage = imresize(originalImage, [32 32], 'bicubic');

% Apply a sharpening filter
%sharpenedImage = imsharpen(resizedImage);

% Display the resized and sharpened image
%imshow(sharpenedImage);

%whos originalImage
%img = rgb2gray(sharpenedImage);
%img = rgb2gray(originalImage);

%img = imresize(originalImage, [32 32]);
%imshow(resizedImage);



dlmwrite('data.txt', img, 'delimiter', ',');


% Laplacian of Gaussian (LoG) kernel
%kernel = [1 0 -1; 1 0 -1; 1 0 -1];
kernel = [-1 -2 -1; 0 0 0; 1 2 1];;
%kernel = ones(5, 5) / 25;

%img=[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,255,255,255,255,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
% image and kernel sizes
img_height = size(img, 1); %rows
img_width = size(img, 2); %cols
kernel_height = size(kernel, 1);
kernel_width = size(kernel, 2);

% Calculate the output image size
output_height = img_height - kernel_height + 1;
output_width = img_width - kernel_width + 1;
% Initialize the output image
output_img = zeros(output_height, output_width, 'uint8');
% Convolve the image with the kernel using for loops
for i = 1:output_height
    for j = 1:output_width
        sum = 0;
        for k = 1:kernel_height
            for m = 1:kernel_width
               sum = sum + double(img(i+k-1, j+m-1)) * kernel(k, m);
            end
        end
        output_img(i, j) = sum;
    end
end
% Pad with 1 pixel of zeros on all sides
output_img= padarray(output_img, [3 3], 0, 'both');
% Convert the grayscale output image back to RGB
output_img1 = cat(3, output_img, output_img, output_img);


% Display the results
figure;
subplot(2,3,2);
imshow(img);
title('Original Image', 'FontSize', 18, 'FontWeight', 'bold');

% Bottom row (3 images)
subplot(2,3,4);
imshow(output_img1);
title('Convolved Img ( MATLAB )', 'FontSize', 18, 'FontWeight', 'bold');

%result= [0,255,255,255,8,0,0,0,0,0,0,255,255,255,14,25,0,0;14,0,1,0,0,11,0,0,0,213,255,255,37,0,0,0,0,11,255,255,255,104,10,2,0,0;14,0,0,4,0,2,0,0,0,0,209,227,61,0,0,0,207,255,255,255,106,0,16,2,0,0;3,0,0,0,0,7,0,0,0,0,0,46,17,0,131,251,255,255,235,83,2,7,22,3,0,0;0,5,0,0,0,7,0,0,0,0,0,0,0,88,174,225,255,189,0,0,11,8,13,2,0,0;0,8,1,0,0,5,0,0,0,0,0,0,0,88,182,162,59,0,14,0,0,8,7,2,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
result= output_img;
%result= uint8(load('result_7.txt'));
%result= uint8(load('result_2.txt'));
%result= uint8(load('result_0.txt'));

result_img = cat(3, result, result, result);
subplot(2,3,5);
imshow(result_img);
title('Convolved Img ( Proposed System )', 'FontSize', 18, 'FontWeight', 'bold');

diff = output_img - output_img;
%diff = output_img - result;
result_diff = cat(3,diff,diff, diff);
subplot(2,3,6);
imshow(result_diff);
title('Difference Image', 'FontSize', 18, 'FontWeight', 'bold');