function P = to_polar(F, nTheta, nR)
% TO_POLAR Resample a centered (fftshifted) magnitude spectrum onto a polar grid.
%   P = to_polar(F) returns a matrix whose rows are radius and whose columns
%   are angle over [0, 180) degrees, so rotating the image circularly shifts
%   the columns of P. nTheta (default 360) and nR set the grid size.

if nargin < 2, nTheta = 360; end          % 0.5 degree per column
[rows, cols] = size(F);
cx = floor(cols/2) + 1;                   % DC location after fftshift
cy = floor(rows/2) + 1;
maxR = min(rows - cy, cols - cx);         % largest circle that fits
if nargin < 3, nR = maxR; end

% Build the grid of angles and radii to sample
theta = (0:nTheta-1) * pi / nTheta;       % half circle: |F| is symmetric for real images
r = linspace(1, maxR, nR).';
% Radius 0 is skipped because every angle there is the same point
[T, R] = meshgrid(theta, r);
% Convert each (radius, angle) back to (x, y) and interpolate the spectrum there
P = interp2(F, cx + R.*cos(T), cy + R.*sin(T), 'linear', 0);
end
