clc;clear; close all;

tck_dir= 'Z:\image_group_data\luzk\keti\aggregated_AMBCA\liangzifei\osfstorage-archive\TCKs_fromAllenExp\streamlines_479673174.tck';
output_dir = 'Z:\image_group_data\luzk\keti\aggregated_AMBCA\liangzifei\osfstorage-archive\TCKs_fromAllenExp\streamlines_479673174_2.tck';
output_struct = read_mrtrix_tracks(tck_dir);

output_struct.data = cellfun(@(seg) seg / 80, output_struct.data, 'UniformOutput', false);  % 转换为毫米
% sum = length(output_struct.data);
%     % 进行坐标轴的交换和翻转
% for num = 1:sum
%      segment = output_struct.data{num};
% %    output_struct.data{num}(:,1) =  segment(:,3) - 11.39 ;  % x轴调整
%      output_struct.data{num}(:,1) =  - segment(:,3);  % tck镜像
%      output_struct.data{num}(:,2) = -segment(:,1) + 13.375;  % y轴调整
%      output_struct.data{num}(:,3) = -segment(:,2) + 7.83 ;  % z轴调整
% %         fprintf('计算进度: %.2f%%，当前处理第 %d 个文件，共有 %d 个文件。\n', (num / sum) * 100, num, sum);
% end
    
        % 保存为新的 tck 文件
write_mrtrix_tracks(output_struct, output_dir);
