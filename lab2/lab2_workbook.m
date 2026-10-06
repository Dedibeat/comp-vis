%% Lab 2 starter workbook
% Run ./setup_lab.sh once, then execute this first section.
clc;
clear variables;
close all;
pkg load image;
cfg = lab_config();
fprintf('Lab 2 workspace ready: %s\n', cfg.root);

%% Exercise 1 - Spatial and intensity resolution
function result = ToGray(img)
    if size(img, 3) == 3
        img = rgb2gray(img);
    end
    result = img;
endfunction
function result = Quantize(img, N)
    img = double(img) / 255;
    img = round(img * (N - 1)) / (N - 1);
    result = uint8(img * 255);
endfunction
input_file = cfg.inputs.ex01;
output_dir = cfg.outputs.ex01;
fprintf('Exercise 1 input: %s\n', input_file);
img = imresize(imread(input_file), [256, 256]);
img = ToGray(img);
img = uint8(img);
% Spacial compression
for i = [256, 128, 64, 32]
    img_c = imresize(img, [i, i]);
    out = fullfile(output_dir, sprintf("spacial_compr_%dx%d.png", i, i));
    imwrite(img_c, out);
end
% Intensity compression
for i = [256, 64, 16, 4]
    img_c = Quantize(img, i);
    out = fullfile(output_dir, sprintf("intensity_quantz_%d.png", i));
    imwrite(img_c, out);
end




%% Exercise 2 - Image interpolation
input_file = cfg.inputs.ex02;
output_dir = cfg.outputs.ex02;
% TODO: downsample, then enlarge with nearest-neighbor, bilinear, and bicubic.
% Keep the final dimensions identical so the methods can be compared fairly.
fprintf('Exercise 2 input: %s\n', input_file);
img = imresize(imread(input_file), [256, 256]);
imwrite(img, fullfile(output_dir, "ex02_base_256x256.png"));
img_c = imresize(img, [64, 64]);
imwrite(img_c, fullfile(output_dir, "ex02_compr_64x64.png"));

img_e = imresize(img_c, 4, 'nearest');
imwrite(img_e, fullfile(output_dir, "ex02_enlarged_4x_nearest.png"));
img_e = imresize(img_c, 4, 'bilinear');
imwrite(img_e, fullfile(output_dir, "ex02_enlarged_4x_bilinear.png"));
img_e = imresize(img_c, 4, 'bicubic');
imwrite(img_e, fullfile(output_dir, "ex02_enlarged_4x_bicubic.png"));

% From scratch: map every output pixel back onto the input grid
% (same pixel-center convention as imresize) and compare with the builtin.
function Compare(name, mine, builtin, t_mine, t_builtin)
    d = abs(double(mine) - double(builtin));
    fprintf('%-24s max|diff| = %3d  mean|diff| = %.4f  time: manual %.3f s, builtin %.3f s\n', ...
            name, max(d(:)), mean(d(:)), t_mine, t_builtin);
endfunction
s = 4;
[H, W] = size(img_c);
y = ((1:H * s) - 0.5) / s + 0.5;
x = ((1:W * s) - 0.5) / s + 0.5;

tic;
img_n = img_c(min(max(round(y), 1), H), min(max(round(x), 1), W));
t_mine = toc;
tic; img_e = imresize(img_c, 4, 'nearest'); t_builtin = toc;
Compare('ex02 nearest', img_n, img_e, t_mine, t_builtin);
imwrite(img_n, fullfile(output_dir, "ex02_enlarged_4x_nearest_manual.png"));

tic;
f = double(img_c);
y = min(max(y, 1), H);
x = min(max(x, 1), W);
y0 = min(floor(y), H - 1);
x0 = min(floor(x), W - 1);
dy = (y - y0)';   % column: weight along rows
dx = x - x0;      % row: weight along columns
img_b = (1 - dy) .* ((1 - dx) .* f(y0, x0) + dx .* f(y0, x0 + 1)) + ...
        dy .* ((1 - dx) .* f(y0 + 1, x0) + dx .* f(y0 + 1, x0 + 1));
img_b = uint8(img_b);
t_mine = toc;
tic; img_e = imresize(img_c, 4, 'bilinear'); t_builtin = toc;
Compare('ex02 bilinear', img_b, img_e, t_mine, t_builtin);
imwrite(img_b, fullfile(output_dir, "ex02_enlarged_4x_bilinear_manual.png"));


%% Exercise 3 - Contrast stretching
input_file = cfg.inputs.ex03;
output_dir = cfg.outputs.ex03;
fprintf('Exercise 3 input: %s\n', input_file);
img = imresize(imread(input_file), [256, 256]);
imwrite(img, fullfile(output_dir, "ex03_base_256x256.png"));
imax = max(img(:)); imin = min(img(:));
fprintf("min = %d, max = %d\n", imin, imax);
lmin = 0; lmax = 255;
img_s = (double(img) - double(imin)) / (double(imax) - double(imin)) * (lmax - lmin) + lmin;
img_s = uint8(img_s);
imwrite(img_s, fullfile(output_dir, "ex03_contrast_stretched_0-255.png"));
fprintf("min = %d, max = %d\n", min(img_s(:)), max(img_s(:)));


%% Exercise 4 - Gray-level slicing
input_file = cfg.inputs.ex04;
output_dir = cfg.outputs.ex04;
% TODO: choose [A,B], produce binary-highlight and background-preserving forms.
fprintf('Exercise 4 input: %s\n', input_file);
img = imresize(imread(input_file), [256, 256]);
imwrite(img, fullfile(output_dir, "ex04_base.png"));
A = 170;
B = 255;
in_range = img >= A & img <= B;
highlighted = img;
highlighted(in_range) = 255;
imwrite(in_range, fullfile(output_dir, "ex04_binary.png"));
imwrite(highlighted, fullfile(output_dir, "ex04_preserve_background.png"));


%% Exercise 5 - Bit-plane slicing
img = imread(cfg.inputs.ex05);
output_dir = cfg.outputs.ex05;
for k = 1:8   % bitget: k = 1 is the LSB (b0), k = 8 is the MSB (b7)
    imwrite(bitget(img, k) * 255, fullfile(output_dir, sprintf('plane_b%d.png', k - 1)));
end
imwrite(img, fullfile(output_dir, 'original.png'));
imwrite(bitand(img, 240), fullfile(output_dir, 'upper4_reconstruction.png'));  % 240 = 11110000b

%% Exercise 6 - Histogram processing
% The prepared file names do not match their content (checked by histogram),
% so the outputs are labeled by what each image really is.
names = {'light', 'low_contrast', 'high_contrast', 'dark'};
output_dir = cfg.outputs.ex06;
fig = figure('visible', 'off', 'position', [0, 0, 1200, 500]);
for i = 1:4
    img = imread(cfg.inputs.ex06{i});
    tic; eq = uint8(255 * histeq(img, 256)); t_builtin = toc;
    % From scratch: s_k = 255 * sum_{j<=k} n_j / (M N)
    tic;
    counts = zeros(256, 1);
    for k = 0:255
        counts(k + 1) = sum(img(:) == k);
    end
    cdf = cumsum(counts) / numel(img);
    eq_manual = uint8(round(255 * cdf(double(img) + 1)));
    t_mine = toc;
    Compare(['ex06 histeq ' names{i}], eq_manual, eq, t_mine, t_builtin);
    imwrite(img, fullfile(output_dir, [names{i} '.png']));
    imwrite(eq, fullfile(output_dir, [names{i} '_equalized.png']));
    imwrite(eq_manual, fullfile(output_dir, [names{i} '_equalized_manual.png']));
    subplot(2, 4, i);
    bar(0:255, imhist(img) / numel(img), 1);
    xlim([0, 255]);
    title(strrep(names{i}, '_', ' '));
    subplot(2, 4, i + 4);
    bar(0:255, imhist(eq) / numel(eq), 1);
    xlim([0, 255]);
    title('equalized');
end
print(fig, fullfile(output_dir, 'histograms.png'), '-dpng', '-r120');
close(fig);

%% Exercise 7 - Local enhancement with neighborhood statistics
img = imread(cfg.inputs.ex07);
output_dir = cfg.outputs.ex07;
f = double(img);
w = ones(3) / 9;
local_mean = imfilter(f, w, 'replicate');
local_std = sqrt(max(imfilter(f .^ 2, w, 'replicate') - local_mean .^ 2, 0));
% Gonzalez & Woods: enhance dark, low-variance pixels by a constant gain C.
mG = mean(f(:));
sG = std(f(:));
C = 22.8;
dark = local_mean <= 0.1 * mG & local_std <= 0.1 * sG;
g = f;
g(dark) = C * f(dark);
imwrite(img, fullfile(output_dir, 'original.png'));
imwrite(uint8(255 * histeq(img, 256)), fullfile(output_dir, 'global_equalization.png'));
imwrite(uint8(g), fullfile(output_dir, 'local_statistics.png'));

%% Exercise 8 - Arithmetic and logic operations
img = imread(cfg.inputs.ex08);
output_dir = cfg.outputs.ex08;
mask = zeros(size(img), 'uint8');
mask(100:200, 60:190) = 255;
imwrite(img, fullfile(output_dir, 'original.png'));
imwrite(mask, fullfile(output_dir, 'and_mask.png'));
imwrite(bitand(img, mask), fullfile(output_dir, 'and_result.png'));
imwrite(255 - mask, fullfile(output_dir, 'or_mask.png'));
imwrite(bitor(img, 255 - mask), fullfile(output_dir, 'or_result.png'));
% Arithmetic: brighten the ROI. uint8 addition saturates, so add in double and clip.
added = min(double(img) + 0.15 * double(mask), 255);
imwrite(uint8(added), fullfile(output_dir, 'add_result.png'));

%% Exercise 9 - Smoothing with different mask sizes
img = imread(cfg.inputs.ex09);
output_dir = cfg.outputs.ex09;
imwrite(img, fullfile(output_dir, 'original.png'));
% From scratch: stack the m*m shifted copies of the image (edge pixels repeated,
% like 'replicate'). A mean over the stack is the box filter, a median is the
% median filter (Exercise 11).
function stack = Neighbors(img, m)
    [H, W] = size(img);
    r = (m - 1) / 2;
    stack = zeros(H, W, m * m);
    k = 0;
    for dr = -r:r
        for dc = -r:r
            k = k + 1;
            stack(:, :, k) = img(min(max((1:H) + dr, 1), H), min(max((1:W) + dc, 1), W));
        end
    end
endfunction
for m = [3, 5, 9, 15, 35]
    tic; smooth = imfilter(img, ones(m) / m ^ 2, 'replicate'); t_builtin = toc;
    imwrite(smooth, fullfile(output_dir, sprintf('mean_%d.png', m)));
    if m <= 15   % a 35x35 stack of a 500x500 image would need about 2.4 GB
        tic; smooth_manual = uint8(mean(Neighbors(double(img), m), 3)); t_mine = toc;
        Compare(sprintf('ex09 mean %dx%d', m, m), smooth_manual, smooth, t_mine, t_builtin);
        imwrite(smooth_manual, fullfile(output_dir, sprintf('mean_%d_manual.png', m)));
    end
end

%% Exercise 10 - Averaging to keep only large objects
img = imread(cfg.inputs.ex10);
output_dir = cfg.outputs.ex10;
imwrite(img, fullfile(output_dir, 'original.png'));
for m = [15, 25]
    smooth = imfilter(img, ones(m) / m ^ 2, 'replicate');
    imwrite(smooth, fullfile(output_dir, sprintf('mean_%d.png', m)));
    imwrite(smooth > 0.25 * max(smooth(:)), fullfile(output_dir, sprintf('mean_%d_threshold.png', m)));
end

%% Exercise 11 - Median filter
img = imread(cfg.inputs.ex11);
output_dir = cfg.outputs.ex11;
imwrite(img, fullfile(output_dir, 'original.png'));
imwrite(imfilter(img, ones(3) / 9, 'replicate'), fullfile(output_dir, 'mean_3.png'));
for m = [3, 5]
    tic; med = medfilt2(img, [m, m], 'symmetric'); t_builtin = toc;
    tic; med_manual = uint8(median(Neighbors(double(img), m), 3)); t_mine = toc;
    Compare(sprintf('ex11 median %dx%d', m, m), med_manual, med, t_mine, t_builtin);
    imwrite(med, fullfile(output_dir, sprintf('median_%d.png', m)));
    imwrite(med_manual, fullfile(output_dir, sprintf('median_%d_manual.png', m)));
end

%% Exercise 12 - Laplacian sharpening
img = imread(cfg.inputs.ex12);
output_dir = cfg.outputs.ex12;
f = double(img);
lap = imfilter(f, [0 1 0; 1 -4 1; 0 1 0], 'replicate');  % center -4  =>  g = f - lap
imwrite(img, fullfile(output_dir, 'original.png'));
imwrite(mat2gray(lap), fullfile(output_dir, 'laplacian.png'));
imwrite(uint8(f - lap), fullfile(output_dir, 'sharpened.png'));

%% Exercise 13 - Unsharp masking and high-boost filtering
img = imread(cfg.inputs.ex13);
output_dir = cfg.outputs.ex13;
f = double(img);
blurred = imfilter(f, fspecial('gaussian', 5, 3), 'replicate');
unsharp = f - blurred;
imwrite(img, fullfile(output_dir, 'original.png'));
imwrite(uint8(blurred), fullfile(output_dir, 'blurred.png'));
imwrite(mat2gray(unsharp), fullfile(output_dir, 'mask.png'));
for k = [1, 2, 4.5]
    imwrite(uint8(f + k * unsharp), fullfile(output_dir, sprintf('k_%g.png', k)));
end

%% Exercise 14 - Combining spatial enhancement methods
img = imread(cfg.inputs.ex14);
output_dir = cfg.outputs.ex14;
f = double(img);
lap = imfilter(f, [1 1 1; 1 -8 1; 1 1 1], 'replicate');
sharp = f - lap;
sobel = [-1 -2 -1; 0 0 0; 1 2 1];
grad = abs(imfilter(f, sobel, 'replicate')) + abs(imfilter(f, sobel', 'replicate'));
grad_smooth = imfilter(grad, ones(5) / 25, 'replicate');
product = sharp .* mat2gray(grad_smooth);  % Laplacian detail kept only near strong edges
combined = f + product;
final = 255 * mat2gray(combined) .^ 0.5;    % power-law (gamma = 0.5) to widen dark range
stages = {f, lap, sharp, grad, grad_smooth, product, combined, final};
stage_names = {'a_original', 'b_laplacian', 'c_sharpened', 'd_sobel', ...
               'e_sobel_smoothed', 'f_product', 'g_combined', 'h_final'};
for i = 1:numel(stages)
    imwrite(mat2gray(stages{i}), fullfile(output_dir, [stage_names{i} '.png']));
end

%% Exercise 15 - Notch reject filter
img = imread(cfg.inputs.ex15);
output_dir = cfg.outputs.ex15;
f = double(img);
[M, N] = size(f);
F = fftshift(fft2(f));
[v, u] = ndgrid(1:M, 1:N);
v = v - floor(M / 2) - 1;   % frequency offsets from the centered DC term
u = u - floor(N / 2) - 1;
peaks = [-38, -29; -42, 27; -79, -30; -83, 27];  % (row, col) offsets read from the spectrum
sigma = 8;
H = ones(M, N);
for p = peaks'
    % Gaussian notch at the peak and at its conjugate-symmetric partner.
    H = H .* (1 - exp(-((v - p(1)) .^ 2 + (u - p(2)) .^ 2) / (2 * sigma ^ 2)));
    H = H .* (1 - exp(-((v + p(1)) .^ 2 + (u + p(2)) .^ 2) / (2 * sigma ^ 2)));
end
G = H .* F;
g = real(ifft2(ifftshift(G)));
imwrite(img, fullfile(output_dir, 'original.png'));
imwrite(mat2gray(log(1 + abs(F))), fullfile(output_dir, 'spectrum.png'));
imwrite(H, fullfile(output_dir, 'notch_mask.png'));
imwrite(mat2gray(log(1 + abs(G))), fullfile(output_dir, 'filtered_spectrum.png'));
imwrite(uint8(g), fullfile(output_dir, 'filtered.png'));

fprintf('All results written to %s\n', cfg.output_dir);
