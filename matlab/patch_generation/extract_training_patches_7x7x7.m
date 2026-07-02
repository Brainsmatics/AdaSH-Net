% Extract paired 7x7x7 CSD-FOD / reference-TOD patches for AdaSH-Net.
%
% Dependencies:
%   - NIfTI toolbox: load_untouch_nii
%   - npy-matlab: writeNPY
%
% Output layout after permute: [N, 28, 7, 7, 7].
% The resulting .npy files can be converted to HDF5 by:
%   python -m adash_net.data.npy_patches_to_hdf5 --input_npy input.npy --target_npy target.npy --output_h5 patches.h5

clear; close all;

% ----------------------- USER CONFIG -----------------------
folder_dwi = 'PATH/TO/DWI/train/';          % contains subject folders with wm_fod_norm.nii.gz and dwi_mask1.nii.gz
folder_tod = 'PATH/TO/DWI-TOD/train/';      % contains subject folders with label_tod_norm.nii.gz
output_input_npy = 'input_patches_7x7x7.npy';
output_target_npy = 'target_patches_7x7x7.npy';
patch_size = 7;
stride = 2;
num_coeffs = 28;
threshold = 1e-7;
% -----------------------------------------------------------

half_size = floor(patch_size / 2);
files = dir(folder_dwi);
folder_list = files([files.isdir]);
folder_list(1:2) = [];

count = 0;
data = [];
label = [];

for sample_idx = 1:length(folder_list)
    subject_id = folder_list(sample_idx).name;
    fprintf('Processing subject %s (%d/%d)\n', subject_id, sample_idx, length(folder_list));

    fod_img = load_untouch_nii(fullfile(folder_dwi, subject_id, 'wm_fod_norm.nii.gz'));
    tod_img = load_untouch_nii(fullfile(folder_tod, subject_id, 'label_tod_norm.nii.gz'));
    mask_img = load_untouch_nii(fullfile(folder_dwi, subject_id, 'dwi_mask1.nii.gz'));

    fod_data = double(fod_img.img(:, :, :, 1:num_coeffs));
    tod_data = double(tod_img.img(:, :, :, 1:num_coeffs));
    mask_data = logical(mask_img.img);

    fod_data(isnan(fod_data)) = 0;
    tod_data(isnan(tod_data)) = 0;
    for c = 1:num_coeffs
        tmp = fod_data(:, :, :, c); tmp(~mask_data) = 0; fod_data(:, :, :, c) = tmp;
        tmp = tod_data(:, :, :, c); tmp(~mask_data) = 0; tod_data(:, :, :, c) = tmp;
    end

    [height, width, depth, ~] = size(fod_data);
    for z = 1 + half_size : stride : depth - half_size
        for x = 1 + half_size : stride : height - half_size
            for y = 1 + half_size : stride : width - half_size
                if ~mask_data(x, y, z)
                    continue;
                end
                xr = x - half_size : x + half_size;
                yr = y - half_size : y + half_size;
                zr = z - half_size : z + half_size;
                data_patch = fod_data(xr, yr, zr, :);
                label_patch = tod_data(xr, yr, zr, :);

                data_signal = squeeze(sum(abs(data_patch), 4)) > threshold;
                label_signal = squeeze(sum(abs(label_patch), 4)) > threshold;
                if any(data_signal(:) ~= label_signal(:))
                    continue;
                end

                count = count + 1;
                data(:, :, :, :, count) = data_patch; %#ok<SAGROW>
                label(:, :, :, :, count) = label_patch; %#ok<SAGROW>
            end
        end
    end
end

order = randperm(count);
data = data(:, :, :, :, order);
label = label(:, :, :, :, order);

% MATLAB stores [X,Y,Z,C,N]. Convert to PyTorch layout [N,C,X,Y,Z].
data = permute(data, [5, 4, 1, 2, 3]);
label = permute(label, [5, 4, 1, 2, 3]);
data(isnan(data)) = 0;
label(isnan(label)) = 0;

writeNPY(data, output_input_npy);
writeNPY(label, output_target_npy);
fprintf('Saved %d paired patches.\n', count);
