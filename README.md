<p align="center"><img src="docs/assets/logo.png" alt="cryoSNAAIL logo" width="200"></p>

# cryoSNAAIL

**Specialized, Nifty AuNP Alignment Localization** Method: a Python toolkit for focused cryo-ET alignment using small gold nanoparticles (AuNPs, 1-5 nm) as fiducials.

AuNPs picked in an initial tomogram are projected onto every tilt image to make a model of their positions. Cross-correlating the model with each tilt image gives a refined x and y shift, which is added to the alignment. The result is a *focused* alignment: it sharpens the region around the selected AuNPs, at the expense of regions far from them.

The Python package is called `cryosnaail`.

Documentation: <https://eshilt2.github.io/cryosnaail>

## Requirements

- An initial tomogram reconstructed with IMOD (Etomo) or AreTomo, with a region containing several visible AuNPs
- The corresponding alignment file
- The raw tilt series
- The approximate AuNP diameter

The region to realign should contain at least 9-12 AuNPs and be small enough to deform uniformly (~ 240 nm x 240 nm) however this will depend on sample type.

## Workflow

1. **Pick** AuNPs in a tomogram, automatically ([`select_aunps`](https://eshilt2.github.io/cryosnaail/api/#cryosnaail.select_aunps)), interactively in napari (`cryosnaail pick-aunps`), or provide your own.
2. **Refine** each position by fitting a 3D Gaussian ([`find_3d_gaussian_peaks`](https://eshilt2.github.io/cryosnaail/api/#cryosnaail.find_3d_gaussian_peaks)).
3. **Project** the AuNPs into the tilt series and build a model image of AuNP-sized discs.
4. **Cross-correlate** the model with each tilt to measure its x and y shift, and apply the shifts to the alignment.
5. **Write** the new alignment (IMOD `.xf` and AreTomo `.aln`) and reconstruct with either package.
6. **Mark** monomeric and dimeric AuNPs by hand in the realigned tomogram, for dual-labeled samples (`cryosnaail manual-monomer-dimer`).

A complete example of all the steps is in [`examples/tutorial.py`](examples/tutorial.py).

## Installation

```bash
pip install git+https://github.com/eshilt2/cryosnaail.git
```
