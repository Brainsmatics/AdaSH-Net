function parse_json_to_streamlines(json_file_path, output_path)
    % 解析 JSON 文件并提取轴突的坐标点，保存为 MATLAB .mat 文件
    % 使用 parfor 进行并行处理
    % 参数:
    %   json_file_path (str): JSON 文件的路径
    %   output_mat_path (str): 输出 .mat 文件的路径

    json_data = jsondecode(fileread(json_file_path));
    
    % 检查是否有 lines 字段
    if ~isfield(json_data, 'lines') || isempty(json_data.lines)
        error('JSON 文件中未找到 ''lines'' 键或其为空。');
    end
    
    lines = json_data.lines;
    lines_num = length(lines);
    
    % 预分配 cell 数组存储流束
    streamlines_cell = cell(lines_num, 1);
    
    % 使用 parfor 进行并行处理
    fprintf('开始并行处理 %d 个流束...\n', lines_num);
    
    % 创建并行池（如果尚未存在）
    if isempty(gcp('nocreate'))
        parpool; % 使用默认配置创建并行池
    end
    
    % 使用 parfor 并行处理每个流束
    parfor i = 1:lines_num
        axon_data = lines(i).path;
        num_points = length(axon_data);
        streamline = zeros(num_points, 3);
        
        % 提取坐标并转换为毫米
        for j = 1:num_points
            coord = axon_data(j).coord;
            streamline(j, :) = coord; % 从微米转换为毫米
        end
        
        streamlines_cell{i} = streamline;
        
        fprintf('Worker processed streamline %d...\n', i);
    end
   
    track_example = read_mrtrix_tracks('tck_first_1.tck');
    output_struct = track_example; % 创建一个新的结构体，复制原始数据
    output_struct.data = {};  % 用来存储所有的轨迹
    output_struct.count = lines_num;
    output_struct.data = streamlines_cell;
    
    output_struct.data = cellfun(@(seg) seg / 1000, output_struct.data, 'UniformOutput', false);  % 转换为毫米
    sum = length(output_struct.data);
    % 进行坐标轴的交换和翻转
    for num = 1:sum
        segment = output_struct.data{num};
        output_struct.data{num}(:,1) = segment(:,3) - 5.695;  % x轴调整
        output_struct.data{num}(:,2) = -segment(:,1) + 5.35;  % y轴调整
        output_struct.data{num}(:,3) = -segment(:,2) + 5.220;  % z轴调整
        fprintf('计算进度: %.2f%%，当前处理第 %d 个文件，共有 %d 个文件。\n', (num / sum) * 100, num, sum);
    end
    
        % 保存为新的 tck 文件
    write_mrtrix_tracks(output_struct, output_path);
    
end