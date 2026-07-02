function batch_json_to_tck(json_dir, tck_dir)
% Batch-convert Allen/AMBCA JSON streamline files to MRtrix .tck files.
%
% Requirements:
%   - parse_json_to_streamlines.m
%   - matlab/utils/mrtrix on MATLAB path
%
% Example:
%   addpath(genpath('../utils/mrtrix'));
%   batch_json_to_tck('path/to/json', 'path/to/tck');

if nargin < 2
    error('Usage: batch_json_to_tck(json_dir, tck_dir)');
end
if ~exist(tck_dir, 'dir')
    mkdir(tck_dir);
end

json_files = dir(fullfile(json_dir, '*.json'));
fprintf('Start JSON->TCK conversion: %d files.\n', numel(json_files));

for idx = 1:numel(json_files)
    json_path = fullfile(json_dir, json_files(idx).name);
    [~, name, ~] = fileparts(json_files(idx).name);
    output_tck = fullfile(tck_dir, [name, '.tck']);
    fprintf('[%d/%d] %s -> %s\n', idx, numel(json_files), json_files(idx).name, [name, '.tck']);
    parse_json_to_streamlines(json_path, output_tck);
end
end
