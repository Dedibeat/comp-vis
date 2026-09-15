clc;
clear all;
close all;

pkg load image;

input_folder = fullfile('input', 'faces-orig');
output_folder = fullfile('output', 'results');
deviation_folder = fullfile(output_folder, 'deviations');

if ~exist(deviation_folder, 'dir')
    mkdir(deviation_folder);
end

files = dir(fullfile(input_folder, '*.jpg'));
M = length(files);
M = 1000;
target_size = [500, 600];
mean_accumulator = zeros(target_size);

% Read every image and accumulate pixel values in double precision.
for i = 1:M
    filename = fullfile(input_folder, files(i).name);
    img = imread(filename);
    if size(img, 3) == 3
        img = rgb2gray(img);
    end
    img = imresize(img, target_size);
    mean_accumulator = mean_accumulator + double(img);
end

mean_double = mean_accumulator / M;
mean_img = uint8(round(mean_double));
imwrite(mean_img, fullfile(output_folder, 'mean_img.jpg'));

% Save every signed deviation. Gray 128 means zero deviation;
% darker pixels are below the mean and lighter pixels are above it.
for i = 1:M
    filename = fullfile(input_folder, files(i).name);
    img = imread(filename);
    if size(img, 3) == 3
        img = rgb2gray(img);
    end
    img = imresize(img, target_size);

    deviation = double(img) - mean_double;
    deviation_vector = reshape(deviation, [], 1);
    deviation_img = reshape(deviation_vector, target_size);
    deviation_img = uint8(min(max(deviation_img + 128, 0), 255));

    [~, base_name, ~] = fileparts(files(i).name);
    output_name = strcat(base_name, '_deviation.jpg');
    imwrite(deviation_img, fullfile(deviation_folder, output_name));
end

fprintf('Processed %s images.\n', num2str(M));
fprintf('Mean image: %s\n', fullfile(output_folder, 'mean_img.jpg'));
fprintf('Deviation images: %s\n', deviation_folder);
