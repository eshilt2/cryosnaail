"""cryosnaail: refine cryo-ET tilt-series alignments using gold nanoparticles (AuNPs)."""

# Selecting AuNPs
from cryosnaail._select_aunps import select_aunps
from cryosnaail._napari_widgets import adj_rel_threshold, load_previous_session

# Refining positions
from cryosnaail._fit_gaussians import find_3d_gaussian_peaks
from cryosnaail._plots import plot_sigmas, plot_xcorrs

# Alignment I/O and conversion
from cryosnaail._fix_alpha_offset import find_alpha_offset_etomo, fix_alpha_offset
from cryosnaail._aretomo_imod import aretomo_to_imod, imod_to_aretomo, reconstruction
from cryosnaail._make_IMOD_model import make_tomo_IMOD_model

# Model building and cross-correlation (CPU and GPU variants are user-selected)
from cryosnaail._create_model_layer import (
    align_to_tilt_series,
    make_model_layer_components,
    fourier_conv,
    fourier_conv_cpu,
    fourier_conv_gpu,
)
from cryosnaail._cross_correlations import xcorr_cpu, xcorr_gpu

# Progress bars
from cryosnaail._snail_bar import SnailBar, SnailBarStaysInTerminal

__all__ = [
    "select_aunps",
    "adj_rel_threshold",
    "load_previous_session",
    "find_3d_gaussian_peaks",
    "plot_sigmas",
    "plot_xcorrs",
    "find_alpha_offset_etomo",
    "fix_alpha_offset",
    "aretomo_to_imod",
    "imod_to_aretomo",
    "reconstruction",
    "make_tomo_IMOD_model",
    "align_to_tilt_series",
    "make_model_layer_components",
    "fourier_conv",
    "fourier_conv_cpu",
    "fourier_conv_gpu",
    "xcorr_cpu",
    "xcorr_gpu",
    "SnailBar",
    "SnailBarStaysInTerminal",
    "main",
]


def main() -> None:
    from cryosnaail._napari_widgets import app
    app()
