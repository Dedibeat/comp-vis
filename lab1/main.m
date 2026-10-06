clc;
clear all;
close all;

pkg load image;

input_folder = fullfile('input', 'faces-orig');
output_folder = fullfile('output', 'results');
deviation_folder = fullfile(output_folder, 'deviations');
figures_folder = fullfile(output_folder, 'figures');

if ~exist(deviation_folder, 'dir')
    mkdir(deviation_folder);
end
if ~exist(figures_folder, 'dir')
    mkdir(figures_folder);
end

files = dir(fullfile(input_folder, '*.jpg'));
M = length(files);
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

% Numerical analysis of the saved 8-bit output images.
% Reading the files again means the measurements also include JPEG effects.
sample_names = {'Mean', '1-01', '13-07', '25-07', '38-10', '50-14'};
sample_paths = {
    fullfile(output_folder, 'mean_img.jpg'), ...
    fullfile(deviation_folder, '1-01_deviation.jpg'), ...
    fullfile(deviation_folder, '13-07_deviation.jpg'), ...
    fullfile(deviation_folder, '25-07_deviation.jpg'), ...
    fullfile(deviation_folder, '38-10_deviation.jpg'), ...
    fullfile(deviation_folder, '50-14_deviation.jpg')
};

sample_count = length(sample_names);
statistics = zeros(sample_count, 5);
histograms = zeros(256, sample_count);

for i = 1:sample_count
    analysis_img = imread(sample_paths{i});
    if size(analysis_img, 3) == 3
        analysis_img = rgb2gray(analysis_img);
    end

    pixels = double(analysis_img(:));
    statistics(i, 1) = min(pixels);
    statistics(i, 2) = max(pixels);
    statistics(i, 3) = mean(pixels);
    statistics(i, 4) = std(pixels, 1);  % Population standard deviation (N).
    statistics(i, 5) = 100 * sum(pixels == 0 | pixels == 255) / numel(pixels);
    histograms(:, i) = histc(pixels, 0:255);
end

% Store the numerical results in a CSV file for the report.
analysis_file = fullfile(output_folder, 'numerical_analysis.csv');
file_id = fopen(analysis_file, 'w');
if file_id == -1
    error('Could not open analysis output: %s', analysis_file);
end
fprintf(file_id, 'image,min,max,mean,std_dev,clipped_percent\n');
for i = 1:sample_count
    fprintf(file_id, '%s,%d,%d,%.6f,%.6f,%.6f\n', sample_names{i}, ...
        statistics(i, 1), statistics(i, 2), statistics(i, 3), ...
        statistics(i, 4), statistics(i, 5));
end
fclose(file_id);

% Plot intensity distributions for the mean and two deviation images.
histogram_figure = figure('visible', 'off');
semilogy(0:255, histograms(:, 1) + 1, 'linewidth', 1.8);
hold on;
semilogy(0:255, histograms(:, 2) + 1, 'linewidth', 1.4);
semilogy(0:255, histograms(:, 3) + 1, 'linewidth', 1.4);
hold off;
grid on;
xlim([0, 255]);
xlabel('Stored grayscale value');
ylabel('Pixel count + 1 (log scale)');
title('Pixel intensity distributions');
legend({'Mean image', 'Deviation 1-01', 'Deviation 13-07'}, ...
    'location', 'northeast');
print(histogram_figure, fullfile(figures_folder, 'intensity_histograms.png'), ...
    '-dpng', '-r150');
close(histogram_figure);

fprintf('Processed %s images.\n', num2str(M));
fprintf('Mean image: %s\n', fullfile(output_folder, 'mean_img.jpg'));
fprintf('Deviation images: %s\n', deviation_folder);
fprintf('Numerical analysis: %s\n', analysis_file);

fprintf('\n%-8s %9s %10s %12s %12s %12s\n', ...
    'Image', 'Min', 'Max', 'Mean', 'Std. dev.', '0 or 255 (%)');
for i = 1:sample_count
    fprintf('%-8s %9d %10d %12.2f %12.2f %12.3f\n', sample_names{i}, ...
        statistics(i, 1), statistics(i, 2), statistics(i, 3), ...
        statistics(i, 4), statistics(i, 5));
end
