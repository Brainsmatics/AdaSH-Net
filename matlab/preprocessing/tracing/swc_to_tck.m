function swc_to_tck(swc_path, output_tck, scale)
% Convert an SWC reconstruction into a simple MRtrix .tck file.
%
% This generic converter writes each parent-child SWC edge as one two-point
% streamline. It keeps the SWC coordinate axes unchanged except for a scalar
% unit conversion. Check and adapt coordinate transforms before using the TCK
% for atlas/MRI-space analysis.
%
% Inputs:
%   swc_path   - input .swc file
%   output_tck - output .tck file
%   scale      - coordinate scale factor, default 1/1000 for um -> mm

if nargin < 3
    scale = 1 / 1000;
end

nodes = read_swc(swc_path);
if isempty(nodes)
    error('No SWC nodes were loaded from %s', swc_path);
end

ids = nodes(:, 1);
xyz = nodes(:, 3:5) * scale;
parents = nodes(:, 7);

tracks = struct();
tracks.data = {};
for i = 1:size(nodes, 1)
    parent_id = parents(i);
    if parent_id < 0
        continue;
    end
    parent_idx = find(ids == parent_id, 1);
    if isempty(parent_idx)
        continue;
    end
    tracks.data{end + 1} = [xyz(parent_idx, :); xyz(i, :)]; %#ok<AGROW>
end
tracks.count = numel(tracks.data);
write_mrtrix_tracks(tracks, output_tck);
end
