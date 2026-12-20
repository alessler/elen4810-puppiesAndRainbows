%% Clear workspace and command window
clear; clc;

%% Read file information

folder = "2024101102 T1"; % relative to the repo folder
fileNames = ["2022101102_T101.h5", "2022101102_T106.h5"]; % edit this list

%% Import Images
% Need image processing toolbox to run this code

% Load every file into one array so any slice from any scan can be picked
volumes = zeros(256, 256, 18, numel(fileNames), "single"); % rows x cols x slice x file
for k = 1:numel(fileNames)
    volumes(:,:,:,k) = h5read(fullfile(folder, fileNames(k)), "/reconstruction_rss");
end

% The original image is the fixed reference; the second image is the one that gets moved
original_image = volumes(:,:,9,1); % ninth slice of the first file
second_image = volumes(:,:,9,2); % ninth slice of the second file

%% Synthetic Test Settings
% A copy of the original image is rotated and then shifted by these known amounts to test registration methods.

syntheticRotation = 7.3;        % degrees, counterclockwise about the image center
syntheticShift = [5.6, -3.4];   % [x y] pixels, positive is right and down

% Rotate first, then shift; "crop" keeps the image the same size as the original
synthetic_image = imtranslate(imrotate(original_image, syntheticRotation, "bicubic", "crop"), syntheticShift);

%% Image Registration
% Aligns a moving image to the original image two ways: intensity-based registration (imregtform) and phase correlation (see phase_corr.m).
% Both are run on the real second image and on the synthetic one.

[optimizer, metric] = imregconfig('monomodal'); % configure optimizer and metric for monomodal images
% Keep the registered images on the same pixel grid as the original
outputView = imref2d(size(original_image));

% Real pair
% imregtform returns the transform itself, and imwarp applies it to the moving image
% phase_corr takes the fixed image first and the moving image second
tform_real = imregtform(second_image, original_image, "rigid", optimizer, metric); % rigid registration
registered_image = imwarp(second_image, tform_real, "OutputView", outputView);
phase_image = cast(phase_corr(original_image, second_image), "like", original_image);

% Synthetic pair
% Also save the transforms here so they can be compared with the known rotation and shift
% phaseRotation and phaseShift are the correction that phase_corr applied
tform_synthetic = imregtform(synthetic_image, original_image, "rigid", optimizer, metric);
synthetic_registered = imwarp(synthetic_image, tform_synthetic, "OutputView", outputView);
[synthetic_phase, phaseRotation, phaseShift, phaseSteps] = phase_corr(original_image, synthetic_image);
synthetic_phase = cast(synthetic_phase, "like", original_image);

%% Image Error Metrics
% MSE and NRMSE compare pixel intensities (lower is better). I think these are good metrics considering we are lining up two images that are near identical.
% NCC compares the pattern of intensities, from -1 to 1 (higher is better).
% NMI measures how much knowing one image's intensities tells you about the other's (see nmi.m), from 1 (unrelated) to 2 (identical).

% One row per method, in the same order as the images passed to imageMetrics
methodNames = ["Before Registration"; "imregister"; "Phase Correlation"];

realMetrics = imageMetrics(original_image, {second_image, registered_image, phase_image});
syntheticMetrics = imageMetrics(original_image, {synthetic_image, synthetic_registered, synthetic_phase});

%% Rotation and Shift Errors (synthetic pair only)
% The true transform is known, so a perfect registration undoes it exactly.

center = (fliplr(size(original_image)) + 1) / 2; % [x y]

% imregtform: read the angle from its matrix and follow the center through both transforms
% M is a 3x3 matrix: the top left 2x2 block is the rotation and the last column is the shift
M = tform_synthetic.A;
imregRotation = atan2d(M(1,2), M(1,1));
imregCenter = M(1:2,1:2) * (center + syntheticShift).' + M(1:2,3);

% Phase correlation: rotate the synthetic shift by the correcting angle, then add the correcting shift
R = [cosd(phaseRotation), sind(phaseRotation); -sind(phaseRotation), cosd(phaseRotation)];
phaseCenterError = R * syntheticShift.' + phaseShift.';

% The correction should be the negative of the synthetic rotation, so their sum is zero when perfect
% The first entry of each column is the error before any registration
rotationError = abs(syntheticRotation + [0; imregRotation; phaseRotation]);
shiftError = [norm(syntheticShift); norm(imregCenter - center.'); norm(phaseCenterError)];

%% Tables of Error Metrics

% Put the method names next to the metrics, then print both tables to the command window
realErrors = [table(methodNames, 'VariableNames', {'Method'}), realMetrics];
syntheticErrors = [table(methodNames, rotationError, shiftError, ...
    'VariableNames', {'Method', 'Rotation_Error_deg', 'Shift_Error_px'}), syntheticMetrics];

fprintf('Real pair (%s aligned to %s)\n', fileNames(2), fileNames(1));
disp(realErrors);
fprintf('Synthetic pair (rotation %g deg, shift [%g %g] px)\n', syntheticRotation, syntheticShift);
disp(syntheticErrors);

%% Display the images for visual comparison
% Top row is the real pair, bottom row is the synthetic pair.

resultsFig = figure("Name", "Image Registration Results", "NumberTitle", "off", "Position", [100 100 1000 550]);
tiledlayout(2, 4, 'TileSpacing', 'compact');
% Images and titles are listed in the order the tiles are filled, left to right
images = {original_image, second_image, registered_image, phase_image, ...
    original_image, synthetic_image, synthetic_registered, synthetic_phase};
titles = ["Original", "Unregistered", "imregister", "Phase Correlation", ...
    "Original", "Synthetic", "imregister", "Phase Correlation"];
for k = 1:numel(images)
    nexttile;
    imshow(images{k}, [0, max(original_image(:))]); % same intensity scale for every panel
    title(titles(k));
end

% Show both tables in their own window, each with a label above it
metricsFig = figure("Name", "Error Metrics", "NumberTitle", "off", ...
    "MenuBar", "none", "ToolBar", "none", "Position", [100 100 900 340]);
layout = uigridlayout(metricsFig, [4 1], "RowHeight", {22, '1x', 22, '1x'});
uilabel(layout, "Text", "Real pair", "FontWeight", "bold");
uitable(layout, 'Data', realErrors, 'RowName', []);
uilabel(layout, "Text", "Synthetic pair", "FontWeight", "bold");
uitable(layout, 'Data', syntheticErrors, 'RowName', []);

%% Phase Correlation Steps
% Shows the inside of phase_corr.m on the synthetic pair, in the order the steps happen.

stepsFig = figure("Name", "Phase Correlation Steps", "NumberTitle", "off", "Position", [100 100 1200 600]);
tiledlayout(2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');

% 1 and 2: log magnitude spectra, which rotate with the image but ignore its shift
nexttile;
imshow(phaseSteps.spectrumA, []);
title('1. Original spectrum');
nexttile;
imshow(phaseSteps.spectrumB, []);
title('2. Synthetic spectrum');

% 3 and 4: in polar coordinates the rotation becomes a sideways shift
polarImages = {phaseSteps.polarA, phaseSteps.polarB};
polarTitles = ["3. Original in polar", "4. Synthetic in polar"];
for k = 1:2
    nexttile;
    imagesc([0 180], [1 size(polarImages{k}, 1)], polarImages{k});
    colormap(gca, gray);
    title(polarTitles(k));
    xlabel('Angle (deg)');
    ylabel('Radius (px)');
end

% 5: the peak of the polar phase correlation gives the rotation
nexttile;
[~, peak] = max(phaseSteps.rotationCorr(:));
[peakRow, ~] = ind2sub(size(phaseSteps.rotationCorr), peak);
nAngles = size(phaseSteps.rotationCorr, 2);
angles = (-nAngles/2 : nAngles/2 - 1) * 180 / nAngles;
plot(angles, fftshift(phaseSteps.rotationCorr(peakRow, :)));
xline(-phaseRotation, '--', sprintf('%.1f deg', -phaseRotation));
xlim([-30 30]);
title('5. Rotation peak');
xlabel('Angle (deg)');
ylabel('Correlation');

% 6: rotate the synthetic image back by that angle
nexttile;
imshow(phaseSteps.rotated, [0, max(original_image(:))]);
title('6. Rotation removed');

% 7: a second phase correlation gives the shift, zoomed in around zero
nexttile;
[rows, cols] = size(phaseSteps.translationCorr);
imagesc((0:cols-1) - floor(cols/2), (0:rows-1) - floor(rows/2), fftshift(phaseSteps.translationCorr));
hold on;
plot(phaseShift(1), phaseShift(2), 'ro', 'MarkerSize', 12);
axis image;
xlim([-20 20]);
ylim([-20 20]);
colormap(gca, parula);
title(sprintf('7. Shift peak [%d, %d] px', phaseShift));
xlabel('x shift (px)');
ylabel('y shift (px)');

% 8: overlay on the original; gray means the two agree, color shows a mismatch
nexttile;
imshowpair(original_image, synthetic_phase, 'Scaling', 'joint');
title('8. Result over original');

%% Export Figures

exportgraphics(resultsFig, 'registration_results.png', 'Resolution', 300); % Save the figure as a PNG file with 300 DPI
exportapp(metricsFig, 'error_metrics.png'); % exportgraphics skips UI components such as uitable
exportgraphics(stepsFig, 'phase_corr_steps.png', 'Resolution', 300);

%% Local Functions

function T = imageMetrics(reference, images)
% One row of MSE, NRMSE, NCC and NMI for each image compared with the reference.
    pixRange = max(reference(:)) - min(reference(:)); % actual intensity range of the data
    MSE = cellfun(@(I) immse(reference, I), images(:));
    NRMSE_Percentage = sqrt(MSE) / pixRange * 100;
    NCC = cellfun(@(I) corr2(reference, I), images(:));
    NMI = cellfun(@(I) nmi(reference, I), images(:));
    T = table(MSE, NRMSE_Percentage, NCC, NMI);
end
