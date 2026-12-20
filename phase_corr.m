function [imgRegistered, rotation, translation, steps] = phase_corr(A, B)
% PHASE_CORR Phase correlation between two images of the same size.
%   imgRegistered = phase_corr(A, B) returns the registered image B aligned to A
%   [imgRegistered, rotation, translation] = phase_corr(A, B) also returns the
%   correction applied to B: rotation in degrees counterclockwise about the
%   center, followed by translation [x y] in pixels. A fourth output, steps,
%   holds the intermediate results for plotting.

% Start by converting the images to double precision for accurate calculations
A = double(A);
B = double(B);

% Fourier transforms of the two images
FA = fft2(A);
FB = fft2(B);

% Shift the center of the Fourier transforms to the center of the image
FA_shifted = fftshift(FA);
FB_shifted = fftshift(FB);

% Flatten the spectra a bit to avoid large low frequency components dominating the correlation
FA_flat = log(1 + abs(FA_shifted));
FB_flat = log(1 + abs(FB_shifted));

% Convert the shifted Fourier transforms to polar coordinates
PA = to_polar(FA_flat);
PB = to_polar(FB_flat);

% Take the transform of the polar coordinates and compute the cross-power spectrum to find the rotation between the two images
FPA = fft2(PA);
FPB = fft2(PB);

PQ = FPA .* conj(FPB);

% Compute the inverse Fourier transform of the cross-power spectrum to find the rotation angle
c = real(ifft2(PQ ./ (abs(PQ) + eps)));
[~, i] = max(c(:));
[~, col] = ind2sub(size(c), i);
% The column of the peak is the shift along the angle axis (MATLAB indices start at 1)
% Peaks past the halfway point are negative shifts that wrapped around
shift = col - 1;
if shift >= size(c,2)/2, shift = shift - size(c,2); end
angle = shift * 180 / size(c,2);      % degrees

% Rotate B back by the measured angle to undo the rotation
rotation = -angle;
RotB = imrotate(B, rotation, 'bicubic', 'crop');

% Take the transform of the rotation-corrected image to correct for cartesian shifts
FRotB = fft2(RotB);

% Now that the images are aligned in rotation, we can use phase correlation to find the translation between them
Q = FA .* conj(FRotB);
q = real(ifft2(Q ./ (abs(Q) + eps)));
[~, i] = max(q(:));
[row, col] = ind2sub(size(q), i);
% Convert the peak location into a row and column shift, wrapping negative values the same way
dy = row - 1;  if dy >= size(q,1)/2, dy = dy - size(q,1); end
dx = col - 1;  if dx >= size(q,2)/2, dx = dx - size(q,2); end
% imtranslate expects [x y], so the column shift goes first
translation = [dx dy];
imgRegistered = imtranslate(RotB, translation);

% Save the intermediate results so they can be plotted
steps = struct('spectrumA', FA_flat, 'spectrumB', FB_flat, 'polarA', PA, 'polarB', PB, ...
    'rotationCorr', c, 'rotated', RotB, 'translationCorr', q);
end