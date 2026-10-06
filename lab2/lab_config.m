function cfg = lab_config()
  root = fileparts(mfilename('fullpath'));

  cfg.root = root;
  cfg.input_dir = fullfile(root, 'input', 'selected');
  cfg.output_dir = fullfile(root, 'output', 'results');

  cfg.inputs.ex01 = fullfile(cfg.input_dir, 'ex01_resolution.png');
  cfg.inputs.ex02 = fullfile(cfg.input_dir, 'ex02_interpolation.png');
  cfg.inputs.ex03 = fullfile(cfg.input_dir, 'ex03_contrast_stretching.png');
  cfg.inputs.ex04 = fullfile(cfg.input_dir, 'ex04_gray_level_slicing.png');
  cfg.inputs.ex05 = fullfile(cfg.input_dir, 'ex05_bit_plane_slicing.png');
  cfg.inputs.ex06 = {
    fullfile(cfg.input_dir, 'ex06_histogram_dark.png'), ...
    fullfile(cfg.input_dir, 'ex06_histogram_light.png'), ...
    fullfile(cfg.input_dir, 'ex06_histogram_low_contrast.png'), ...
    fullfile(cfg.input_dir, 'ex06_histogram_high_contrast.png')
  };
  cfg.inputs.ex07 = fullfile(cfg.input_dir, 'ex07_local_enhancement.png');
  cfg.inputs.ex08 = fullfile(cfg.input_dir, 'ex08_arithmetic_logic.png');
  cfg.inputs.ex09 = fullfile(cfg.input_dir, 'ex09_smoothing_sizes.png');
  cfg.inputs.ex10 = fullfile(cfg.input_dir, 'ex10_averaging.png');
  cfg.inputs.ex11 = fullfile(cfg.input_dir, 'ex11_median.png');
  cfg.inputs.ex12 = fullfile(cfg.input_dir, 'ex12_laplacian.png');
  cfg.inputs.ex13 = fullfile(cfg.input_dir, 'ex13_unsharp_highboost.png');
  cfg.inputs.ex14 = fullfile(cfg.input_dir, 'ex14_combined_enhancement.png');
  cfg.inputs.ex15 = fullfile(cfg.input_dir, 'ex15_notch_filter.png');

  for number = 1:15
    field_name = sprintf('ex%02d', number);
    cfg.outputs.(field_name) = fullfile(cfg.output_dir, field_name);
    if ~exist(cfg.outputs.(field_name), 'dir')
      mkdir(cfg.outputs.(field_name));
    end
  end
end
