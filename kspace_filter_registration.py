

import os
import h5py
import numpy as np
from skimage.registration import phase_cross_correlation

# ============================ SETTINGS ============================
DATA = "2022101101 T1 (6 images)"   # folder with the M4Raw .h5 files
FIXED, MOVING = "2022101101_T102", "2022101101_T101"
SLICE = 8          # Python counts from 0, so this is slice 9 in MATLAB

NOISE = 2.0        # added noise SD = NOISE * std(|k|); 0 = no added noise
N_TRIALS = 8       # number of random known shifts
MAX_SHIFT = 3      # shifts are random in [-MAX_SHIFT, MAX_SHIFT] pixels
SYNTH_SHIFT = (-3.4, 5.6)  # (y, x) pixels, the one shift used for the MSE/NCC/NMI table

GAUSS_SIGMA = 0.255           # cycles/pixel
BOX_W = 3                     # moving average width, odd
BUTTER_KC, BUTTER_N = 0.3, 4  # butterworth cutoff and order
# ==================================================================


def ifft2c(k):
    k = np.fft.ifftshift(k, axes=(-2, -1))
    img = np.fft.ifft2(k, axes=(-2, -1), norm="ortho")
    return np.fft.fftshift(img, axes=(-2, -1))


def rss(coil_imgs):
    return np.sqrt(np.sum(np.abs(coil_imgs) ** 2, axis=0))


def freq_grid(shape):
    fy = np.fft.fftshift(np.fft.fftfreq(shape[0]))
    fx = np.fft.fftshift(np.fft.fftfreq(shape[1]))
    return np.meshgrid(fy, fx, indexing="ij")


def apply_filter(k, H):
    return rss(ifft2c(k * H)).astype(np.float32)


def gaussian_H(shape, sigma):
    ky, kx = freq_grid(shape)
    return np.exp(-(kx**2 + ky**2) / (2 * sigma**2))


def dirichlet(f, w):
    num = np.sin(np.pi * f * w)
    den = w * np.sin(np.pi * f)
    out = np.ones_like(f)
    ok = np.abs(den) > 1e-12
    out[ok] = num[ok] / den[ok]
    return out


def moving_avg_H(shape, w):
    ky, kx = freq_grid(shape)
    return dirichlet(ky, w) * dirichlet(kx, w)


def butterworth_H(shape, kc, n):
    ky, kx = freq_grid(shape)
    return 1 / (1 + (np.sqrt(kx**2 + ky**2) / kc) ** (2 * n))


def load_slice(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), DATA, name + ".h5")
    with h5py.File(path, "r") as f:
        return f["kspace"][SLICE]   # (coils, ky, kx)


# exact sub-pixel shift: linear phase ramp in k-space
def shift_kspace(k, d):
    ky, kx = freq_grid(k.shape[-2:])
    return k * np.exp(-2j * np.pi * (ky * d[0] + kx * d[1]))


def add_noise(k, sd, rng):
    return k + sd * (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape)) / np.sqrt(2)


def register(fixed, moving):
    return phase_cross_correlation(fixed, moving, upsample_factor=100)[0]


def mse(a, b):
    return np.mean((a.astype(float) - b.astype(float)) ** 2)


def ncc(a, b):
    return np.corrcoef(a.ravel(), b.ravel())[0, 1]


# same definition as nmi.m: (H(a) + H(b)) / H(a,b) with 64 bins
def nmi(a, b, bins=64):
    p = np.histogram2d(a.ravel(), b.ravel(), bins=bins)[0]
    p /= p.sum()
    entropy = lambda q: -np.sum(q[q > 0] * np.log2(q[q > 0]))
    return (entropy(p.sum(axis=1)) + entropy(p.sum(axis=0))) / entropy(p)


def print_metrics(name, rows):
    m, c, n = np.mean(rows, axis=0)   # average over the noise trials
    print(f"{name:12s} {m:12.5g} {c:8.4f} {n:8.4f}")


def make_filters(shape):
    return {"unfiltered": 1.0,
            "gaussian": gaussian_H(shape, GAUSS_SIGMA),
            "moving_avg": moving_avg_H(shape, BOX_W),
            "butterworth": butterworth_H(shape, BUTTER_KC, BUTTER_N)}


if __name__ == "__main__":
    k_fixed, k_moving = load_slice(FIXED), load_slice(MOVING)
    shape = k_fixed.shape[-2:]
    filters = make_filters(shape)

    sd = NOISE * np.abs(k_moving).std()
    shifts = np.random.default_rng(0).uniform(-MAX_SHIFT, MAX_SHIFT, (N_TRIALS, 2))

    print(f"added noise = {NOISE} x std(|k|), {N_TRIALS} known shifts\n")
    print(f"{'filter':12s} {'RMS error (px)':>15s} {'vs unfiltered':>15s}")
    results = {}
    for name, H in filters.items():
        errors = []
        for t, d in enumerate(shifts):
            rng = np.random.default_rng(100 + t)   # same noise for every filter
            fixed = apply_filter(add_noise(k_fixed, sd, rng), H)
            offset = register(fixed, apply_filter(add_noise(k_moving, sd, rng), H))   # scans' own misalignment
            found = register(fixed, apply_filter(add_noise(shift_kspace(k_moving, d), sd, rng), H))
            errors.append(found - offset + d)
        results[name] = np.sqrt(np.mean(np.square(errors)))
        change = (results[name] / results["unfiltered"] - 1) * 100
        print(f"{name:12s} {results[name]:15.3f} {change:+14.0f}%")


    # MSE, NCC and NMI for every filter with the same synthetic shift.
    # Each filter is only used to FIND the shift from the noisy images. That shift is then applied to
    # the clean unfiltered image, so the metrics measure alignment and not how much a filter smooths.
    clean_fixed = apply_filter(k_fixed, 1.0)
    k_synth = shift_kspace(k_moving, SYNTH_SHIFT)


    print(f"\nsynthetic shift (y, x) = {SYNTH_SHIFT} px, averaged over {N_TRIALS} noise trials\n")
    print(f"{'filter':12s} {'MSE':>12s} {'NCC':>8s} {'NMI':>8s}")
    moved = apply_filter(k_synth, 1.0)
    print_metrics("unregistered", [[mse(clean_fixed, moved), ncc(clean_fixed, moved), nmi(clean_fixed, moved)]])
    for name, H in filters.items():
        rows = []
        for t in range(N_TRIALS):
            rng = np.random.default_rng(100 + t)   # same noise for every filter
            fixed = apply_filter(add_noise(k_fixed, sd, rng), H)
            found = register(fixed, apply_filter(add_noise(k_synth, sd, rng), H))
            aligned = apply_filter(shift_kspace(k_synth, found), 1.0)
            rows.append([mse(clean_fixed, aligned), ncc(clean_fixed, aligned), nmi(clean_fixed, aligned)])
        print_metrics(name, rows)

# k-space filtering + registration with added noise
# kspace -> add noise -> multiply by H(k) -> ifft per coil -> rss -> register by phase correlation
#
# T101 is shifted by known amounts and registered to T102 (same brain, different scan).
# The error between the true and recovered shift is reported for each filter.
# A second table reports MSE, NCC and NMI after registration for one fixed synthetic shift.
#
# run:  python kspace_filter_registration.py
# Honor Code: This file was made with Claude Code but the idea and equations came from me. -Yoel
