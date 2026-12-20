%% Clear workspace and command window
clear; clc;

%% Read file information

folder = "2024101102 T1"; % relative to the repo folder
fileNames = ["2022101102_T101.h5", "2022101102_T106.h5"]; % edit this list

%% Import Images
% Need image processing toolbox to run this code

volumes = zeros(256, 256, 18, numel(fileNames), "single"); % rows x cols x slice x file
for k = 1:numel(fileNames)
    volumes(:,:,:,k) = h5read(fullfile(folder, fileNames(k)), "/reconstruction_rss");
end

original_image = volumes(:,:,1,1); % first slice of the first file
second_image = volumes(:,:,1,2); % first slice of the second file

%% Image Registration
% Aligns the second image to the original image using intensity-based image registration.

[optimizer, metric] = imregconfig('monomodal'); % configure optimizer and metric for monomodal images

registered_image = imregister(second_image, original_image, "rigid", optimizer, metric); % perform rigid registration

%% Mean Squared Error
% Compares pixel intensities of the original and registered images to calculate the mean squared error (MSE) and normalized root mean squared error (NRMSE).
% I think this is a good metric considering we are lining up two images that are near identical

mse_unregistered = immse(original_image, second_image);
mse_registered = immse(original_image, registered_image);

pixRange = max(original_image(:)) - min(original_image(:)); % actual intensity range of the data
nrmse_registered = (sqrt(mse_registered) / pixRange)*100; % Normalized Root Mean Squared Error in percentage
nrmse_unregistered = (sqrt(mse_unregistered) / pixRange)*100; % Normalized Root Mean Squared Error in percentage

fprintf('Mean Squared Error (MSE) before registration: %g\n', mse_unregistered);
fprintf('Normalized Root Mean Squared Error (NRMSE) before registration: %.2f%%\n', nrmse_unregistered);
fprintf('\nMean Squared Error (MSE): %g\n', mse_registered);
fprintf('Normalized Root Mean Squared Error (NRMSE): %.2f%%\n', nrmse_registered);

%% Normalized Cross-Correlation
% Compares the pattern of pixel intensities between the original and registered images to calculate the normalized cross-correlation (NCC).

ncc_registered = corr2(original_image, registered_image);
ncc_unregistered = corr2(original_image, second_image);

fprintf('\nNormalized Cross-Correlation (NCC) before registration [-1,1]: %.4f\n', ncc_unregistered);
fprintf('Normalized Cross-Correlation (NCC) after registration [-1,1]: %.4f\n', ncc_registered);

%% Normalized Mutual Information
% Measures how much knowing one image's intensities tells you about the other's, using a joint histogram (see nmi.m).
% Ranges from 1 (unrelated) to 2 (identical).

nmi_registered = nmi(original_image, registered_image);
nmi_unregistered = nmi(original_image, second_image);

fprintf('\nNormalized Mutual Information (NMI) before registration [1,2]: %.4f\n', nmi_unregistered);
fprintf('Normalized Mutual Information (NMI) after registration [1,2]: %.4f\n', nmi_registered);

%% Display the original, unregistered, and registered images for visual comparison

resultsFig = figure("Name", "Image Registration Results","NumberTitle", "off");
tiledlayout(1, 3, 'TileSpacing', 'compact');
nexttile;
imshow(original_image, []);
title('Original Image');

nexttile;
imshow(second_image, []);
title('Unregistered Image');

nexttile;
imshow(registered_image, []);
title('Registered Image');

%% Table of Error Metrics
% Create a table to summarize the error metrics before and after registration.

errorMetrics = table({'Before Registration'; 'After Registration'}, ...
    [mse_unregistered; mse_registered], ...
    [nrmse_unregistered; nrmse_registered], ...
    [ncc_unregistered; ncc_registered], ...
    [nmi_unregistered; nmi_registered], ...
    'VariableNames', {'Registration_Status', 'MSE', 'NRMSE_Percentage', 'NCC', 'NMI'});

metricsFig = figure("Name", "Error Metrics", "NumberTitle", "off", ...
    "MenuBar", "none", "ToolBar", "none", "Position", [100 100 700 90]); % just big enough for the table
uitable(metricsFig, 'Data', errorMetrics, ...
    'ColumnName', errorMetrics.Properties.VariableNames, ...
    'RowName', [], ...
    'Units', 'normalized', ...
    'Position', [0, 0, 1, 1]);

%% Export Figures

exportgraphics(resultsFig, 'registration_results.png', 'Resolution', 300); % Save the figure as a PNG file with 300 DPI
exportapp(metricsFig, 'error_metrics.png'); % exportgraphics skips UI components such as uitable