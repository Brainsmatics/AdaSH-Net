% generate test diffusin MRI data for TOD prediction uisng trained neural network
clc;
clear;
% because of the memory limitation, we segment the data into several slabs to run.
% Users can update the code to remove the slab segmentation. 
repeat = 1; %repeat is the slab number
%%
%loop several times for the data generate.
%%
% Get a logical vector that tells which is a directory.
% Extract only those that are directories.
folder_dwi ='Z:\Public\ProcGroup\luzk\luzk\keti\dMRI\keti_exvivo_dwi\DWI\test\slice340\';
files = dir(folder_dwi);
dirFlags = [files.isdir];
folder_list = files(dirFlags); 
folder_list(1:2) = [];
%% start loop %%%%%%%%%%%%%%%%
halfsize_input = 3;
stride = 1;
%%
for sample_img = 1:length(folder_list)
    count=0;
%     dwi5000 = read_mrtrix([folder_dwi, folder_list(sample_img).name,'\dwi_filter.mif']);
    dwi5000 = load_untouch_nii([folder_dwi, folder_list(sample_img).name,'\ras_rawdata1_filter.nii.gz']);
    %% dwi data preprocess S/S0 DATA
%     dwi_data = double(dwi5000.data(:,:,:,1:62));
    dwi_data = double(dwi5000.img(:,:,:,1:62)); 
    clear dwi5000;
    % fa_img = load_untouch_nii([folder_dwi,folder_list(sample_img).name,'\FA.nii']);
%     mask_img = read_mrtrix([folder_dwi,folder_list(sample_img).name,'\dwi_mask1.mif']);
    mask_img = load_untouch_nii([folder_dwi,folder_list(sample_img).name,'\dwi_mask1.nii.gz']);
    norm = mean(dwi_data(:,:,:,1:2),4);
    %     for num =1:60
    %         dwi_data1(:,:,:,num) = dwi_data(:,:,:,num+2)./norm;
    %     end
    dwi_data1 = dwi_data(:,:,:,3:end);
    dwi_data = dwi_data1./norm;
    
    clear dwi_data1;
    
    mask_data = logical(mask_img.img); 
    mask_data(isnan(mask_data))=0;
    %%
    [hei,C,wid,channel]=size(dwi_data);
    slice0 = 200;
    slice1 = 340; % 下一个左边界要减去1开始 例如 1-101 ; 100-151 ; 150-201 ; 200-320/340 ;
    %% loop count samples %%%%%%%%%%%%%%%%%%%%%%%%%
%     for slice= 1+halfsize_input : stride : C-halfsize_input
     for slice= slice0+halfsize_input : stride : slice1-halfsize_input
        for x = 1+halfsize_input : stride : hei-halfsize_input
            for y = 1+halfsize_input :stride : wid-halfsize_input
%                 if mask_data(x,slice,y)
                if mask_data(x,slice,y)
                    subim_input = dwi_data(x-halfsize_input : x+halfsize_input,...
                        slice-halfsize_input : slice+halfsize_input, y-halfsize_input : y+halfsize_input, 1:60 );
                    %% only diffusion MRI %%%%%%%%%%%%%%%%%%%%%%%%%
                    subim_input(isnan(subim_input)) = 0;
                    subim_input = subim_input./max(subim_input(:));
                    count=count+1;
                    data(:, :, :, :, count) = subim_input;
                    disp(['...',num2str(x),'...',num2str(slice),'...',num2str(y),'...']);
                end
            end
        end
    end
    if (exist('data')==1)
        data= permute(data,[5,4,1,2,3]);
        writeNPY(data,[folder_dwi,folder_list(sample_img).name,'\test_4.npy']);
    end
    clear data;
end
