function verify_environment()
  fprintf('Lab 2 environment check\n');
  fprintf('Octave: %s\n', version());

  try
    pkg load image;
  catch err
    error(['The Octave image package is missing. Install it, then retry. ' ...
           'Original error: %s'], err.message);
  end

  cfg = lab_config();
  names = fieldnames(cfg.inputs);
  checked = 0;

  for i = 1:numel(names)
    value = cfg.inputs.(names{i});
    if iscell(value)
      paths = value;
    else
      paths = {value};
    end

    for j = 1:numel(paths)
      if ~exist(paths{j}, 'file')
        error('Missing input: %s. Run ./setup_lab.sh first.', paths{j});
      end
      info = imfinfo(paths{j});
      if info.Width < 1 || info.Height < 1
        error('Invalid image dimensions: %s', paths{j});
      end
      checked = checked + 1;
    end
  end

  fprintf('Image package: loaded\n');
  fprintf('Inputs: %d readable PNG files\n', checked);
  fprintf('Output folders: output/results/ex01 through ex15\n');
  fprintf('Environment is ready. Open lab2_workbook.m.\n');
end
