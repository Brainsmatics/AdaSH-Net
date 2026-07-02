function batch_swc_to_tck(swc_dir, tck_dir, scale)
% Batch-convert SWC reconstructions to MRtrix .tck files.
%
% Example:
%   addpath(genpath('../utils/mrtrix'));
%   batch_swc_to_tck('path/to/swc', 'path/to/tck', 1/1000);

if nargin < 3
    scale = 1 / 1000;
end
if nargin < 2
    error('Usage: batch_swc_to_tck(swc_dir, tck_dir, scale)');
end
if ~exist(tck_dir, 'dir')
    mkdir(tck_dir);
end

swc_files = dir(fullfile(swc_dir, '*.swc'));
fprintf('Start SWC->TCK conversion: %d files.\n', numel(swc_files));

for idx = 1:numel(swc_files)
    swc_path = fullfile(swc_dir, swc_files(idx).name);
    [~, name, ~] = fileparts(swc_files(idx).name);
    output_tck = fullfile(tck_dir, [name, '.tck']);
    fprintf('[%d/%d] %s -> %s\n', idx, numel(swc_files), swc_files(idx).name, [name, '.tck']);
    swc_to_tck(swc_path, output_tck, scale);
end
end
