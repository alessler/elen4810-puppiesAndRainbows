# Puppies and Rainbows: MRI Image Registration

ELEN 4810 project.

We are embarking on a journey to attempt to test image registration with various methods, with and without image denoising on MRI images. May the odds ever be in our favor.

## What's here

| File | What it does |
|---|---|
| `registration_accuracy.m` | Main script. Compares `imregister` and phase correlation on two real scans and on a synthetic rotation and shift |
| `phase_corr.m` | Rotation and translation registration by phase correlation |
| `to_polar.m` | Resamples a spectrum into polar coordinates, used to find rotation |
| `nmi.m` | Normalized mutual information |
| `kspace_filter_registration.py` | Tests how k-space filtering affects registration when noise is added |

## Data

We use T1 brain scans from the M4Raw dataset (`.h5` files). The data is not included in the repo, so put the folders next to the scripts:

- `2024101102 T1/` for the MATLAB script
- `2022101101 T1 (6 images)/` for the Python script

## Running it

**MATLAB** (needs the Image Processing Toolbox): from the repo folder, run

    registration_accuracy

It prints the error tables and saves `registration_results.png`, `error_metrics.png` and `phase_corr_steps.png`.

**Python** (needs `numpy`, `h5py` and `scikit-image`):

    python kspace_filter_registration.py
