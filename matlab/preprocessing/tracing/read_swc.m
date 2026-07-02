function data = read_swc(filename)
    % 打开文件
    fid = fopen(filename, 'r');
    if fid == -1
        error('无法打开文件');
    end
    
    % 初始化数据存储
    data = [];
    
    % 按行读取文件
    tline = fgetl(fid);
    while ischar(tline)
        % 忽略注释行（以#开头的行）
        if tline(1) == '#'
            tline = fgetl(fid);
            continue;
        end
        
        % 将每行数据按空格分隔，并转换为数值
        line_data = str2double(strsplit(tline));
        
        if length(line_data) == 7
            % 存储节点数据：ID, Type, X, Y, Z, Radius, Parent ID
            data = [data; line_data];
        end
        
        tline = fgetl(fid);
    end
    
    % 关闭文件
    fclose(fid);
end