import os
import h5py
import fastmri
from fastmri.data import transforms as T
from matplotlib import pyplot as plt


file_name1 = '2022101102_T101.h5'
file_name2 = '2022101102_T106.h5'

def load_mri_slice(file_path, slice_idx=8):
    with h5py.File(file_path, 'r') as hf:
        slice_kspace = hf['kspace'][slice_idx]
    slice_kspace2 = T.to_tensor(slice_kspace)
    slice_image = fastmri.ifft2c(slice_kspace2)
    slice_image_abs = fastmri.complex_abs(slice_image)
    return fastmri.rss(slice_image_abs, dim=0)

image1 = load_mri_slice(file_name1, slice_idx=8)
image2 = load_mri_slice(file_name2, slice_idx=8)

# Display side by side
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(image1, cmap='gray')
axes[0].set_title('image1')
axes[0].axis('off')

axes[1].imshow(image2, cmap='gray')
axes[1].set_title('image2')
axes[1].axis('off')

plt.tight_layout()
plt.show()

file_name1 = '2022101102_T101.h5'
file_name2 = '2022101102_T106.h5'  # replace with your second file

photo1 = load_mri_slice(file_name1, slice_idx=8)
photo2 = load_mri_slice(file_name2, slice_idx=8)

import numpy as np
np.bool = bool

import imreg_dft as ird

img1 = image1.numpy() if hasattr(image1, "numpy") else image1
img2 = image2.numpy() if hasattr(image2, "numpy") else image2

# Performs Fourier-Mellin (rotation + scale) + phase correlation (shift)
result = ird.similarity(img1, img2, numiter=3)

print("Angle (deg):", result["angle"])
print("Scale:      ", result["scale"])
print("Shift (y,x):", result["tvec"])
print("Success score:", result["success"])  # Higher is better
registered_img = result["timg"]

import numpy as np
from skimage.metrics import mean_squared_error, normalized_mutual_information

# Make sure all three are float64 NumPy arrays
original = img1.astype(np.float64)
unregistered = img2.astype(np.float64)
registered = registered_img.astype(np.float64)

# 1. MSE & NRMSE (%)
mse_unreg = mean_squared_error(original, unregistered)
mse_reg = mean_squared_error(original, registered)

pix_range = original.max() - original.min()
nrmse_unreg = (np.sqrt(mse_unreg) / pix_range) * 100
nrmse_reg = (np.sqrt(mse_reg) / pix_range) * 100

print(f"Mean Squared Error (MSE) before registration: {mse_unreg:g}")
print(f"Normalized Root Mean Squared Error (NRMSE) before registration: {nrmse_unreg:.2f}%")
print(f"\nMean Squared Error (MSE) after registration: {mse_reg:g}")
print(f"Normalized Root Mean Squared Error (NRMSE) after registration: {nrmse_reg:.2f}%")

# 2. Normalized Cross-Correlation (NCC) — equivalent to MATLAB's corr2 [-1, 1]
ncc_unreg = np.corrcoef(original.ravel(), unregistered.ravel())[0, 1]
ncc_reg = np.corrcoef(original.ravel(), registered.ravel())[0, 1]

print(f"\nNormalized Cross-Correlation (NCC) before registration [-1, 1]: {ncc_unreg:.4f}")
print(f"Normalized Cross-Correlation (NCC) after registration [-1, 1]: {ncc_reg:.4f}")

# 3. Normalized Mutual Information (NMI) [1, 2]
nmi_unreg = normalized_mutual_information(original, unregistered)
nmi_reg = normalized_mutual_information(original, registered)

print(f"\nNormalized Mutual Information (NMI) before registration [1, 2]: {nmi_unreg:.4f}")
print(f"Normalized Mutual Information (NMI) after registration [1, 2]: {nmi_reg:.4f}")

# 4. MSE, NCC and NMI for each k-space filter with the same synthetic shift
# The filters, noise level, shift and metrics come from kspace_filter_registration.py.
# Each filter is only used to FIND the transform from the noisy images. That transform is then
# applied to the clean unfiltered image, so the metrics measure alignment and not smoothing.
from kspace_filter_registration import (NOISE, N_TRIALS, SYNTH_SHIFT, add_noise, apply_filter,
                                        make_filters, mse, ncc, nmi, print_metrics, shift_kspace)


def load_kspace(file_path, slice_idx=8):
    with h5py.File(file_path, 'r') as hf:
        return hf['kspace'][slice_idx]


k_fixed = load_kspace(file_name1)
k_synth = shift_kspace(load_kspace(file_name2), SYNTH_SHIFT)  # second scan, shifted
sd = NOISE * np.abs(load_kspace(file_name2)).std()
clean_fixed = apply_filter(k_fixed, 1.0)
moved = apply_filter(k_synth, 1.0)

print(f"\nsynthetic shift (y, x) = {SYNTH_SHIFT} px, averaged over {N_TRIALS} noise trials\n")
print(f"{'filter':12s} {'MSE':>12s} {'NCC':>8s} {'NMI':>8s}")
print_metrics("unregistered", [[mse(clean_fixed, moved), ncc(clean_fixed, moved), nmi(clean_fixed, moved)]])
for name, H in make_filters(k_fixed.shape[-2:]).items():
    rows = []
    for t in range(N_TRIALS):
        rng = np.random.default_rng(100 + t)   # same noise for every filter
        fixed = apply_filter(add_noise(k_fixed, sd, rng), H)
        found = ird.similarity(fixed, apply_filter(add_noise(k_synth, sd, rng), H), numiter=3)
        aligned = ird.transform_img(moved, scale=found["scale"], angle=found["angle"], tvec=found["tvec"])
        rows.append([mse(clean_fixed, aligned), ncc(clean_fixed, aligned), nmi(clean_fixed, aligned)])
    print_metrics(name, rows)
