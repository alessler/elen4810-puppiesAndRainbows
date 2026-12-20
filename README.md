# Puppies and Rainbows: MRI Image Registration

ELEN 4810 project.

We are embarking on a journey to attempt to test image registration with various methods, with and without image denoising on MRI images. May the odds ever be in our favor.

## What's here

| File | What it does |
|---|---|
| `registration_accuracy.m` | Main MATLAB script. Compares `imregister` and our phase correlation on two real scans and on a synthetic rotation and shift |
| `phase_corr.m` | Rotation and translation registration by phase correlation, written from scratch |
| `to_polar.m` | Resamples a spectrum into polar coordinates, used to find rotation |
| `nmi.m` | Normalized mutual information |
| `kspace_filter_registration.py` | Tests how k-space filters (Gaussian, moving average, Butterworth) affect shift registration when noise is added |
| `imreg_dft_PC.py` | Registers the same scans with the `imreg_dft` library (rotation, scale and shift), then repeats the filter and noise test |
| `PalitRegisterMultimodalImagesV1.mlx` | MATLAB live script with denoising in real space |

The figures `registration_results.png`, `error_metrics.png` and `phase_corr_steps.png` are saved by `registration_accuracy.m`.

## Data

We use T1 brain scans from the M4Raw dataset (`.h5` files). The data is not included in the repo, so put the folders next to the scripts:

- `2024101102 T1/` for the MATLAB scripts and `imreg_dft_PC.py`
- `2022101101 T1 (6 images)/` for `kspace_filter_registration.py`, or edit `DATA`, `FIXED` and `MOVING` at the top of that file to use the other folder

All scripts use the ninth slice. Python counts from 0, so it appears as `8` in the Python code.

## Running it

**MATLAB** (needs the Image Processing Toolbox): from the repo folder, run

    registration_accuracy

It prints a table of MSE, NRMSE, NCC and NMI for the real pair and for the synthetic pair. The synthetic pair also gets rotation and shift errors, since the true transform is known.

**Python** (needs `numpy`, `h5py` and `scikit-image`):

    python kspace_filter_registration.py

It prints the shift error for each filter, then MSE, NCC and NMI for each filter with one fixed synthetic shift. Each filter is only used to find the shift. The metrics are measured on the clean images, so they show alignment and not how much a filter smooths.

**`imreg_dft`** (also needs `fastmri`, `imreg_dft`, `matplotlib` and `requests`): the script reads the `.h5` files from the folder you run it in, so run it from inside the data folder:

    cd "2024101102 T1"
    python ../imreg_dft_PC.py

It prints the same metrics as the MATLAB script, then the filter table. With heavy added noise `imreg_dft` often fails to find the rotation, so only the moving average filter works reliably.
