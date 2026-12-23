# cryoSNAAIL

**Specialized, Nifty AuNP Alignment Localization**: a Python toolkit for focused cryo-ET alignment using small gold nanoparticles (AuNPs, 1-5 nm) as fiducials.

AuNPs picked in an initial tomogram are projected onto every tilt image to make a model of their positions. Cross-correlating the model with each tilt image gives a refined x and y shift, which is added to the alignment. The result is a focused alignment: it sharpens the region around the selected AuNPs, at the expense of regions farther away.


## Requirements

- An initial tomogram reconstructed with IMOD (Etomo) or AreTomo, with a region containing several visible AuNPs
- The corresponding alignment file
- The raw tilt series
- The approximate AuNP diameter

The region to realign should contain at least 9-12 AuNPs and be small enough to deform uniformly (~240 nm x 240 nm), although this depends on the sample.

## Workflow

![cryoSNAAIL workflow](assets/workflow.png)

1. **Pick** AuNPs in a tomogram, automatically ([`select_aunps`][cryosnaail.select_aunps]) or interactively in napari ([`adj_rel_threshold`][cryosnaail.adj_rel_threshold]).
2. **Refine** each position by fitting a 3D Gaussian ([`find_3d_gaussian_peaks`][cryosnaail.find_3d_gaussian_peaks]).
3. **Project** the AuNPs into the tilt series and build a model image of AuNP-sized discs.
4. **Cross-correlate** the model with each tilt to measure its x and y shift, and apply the shifts to the alignment.
5. **Write** the new alignment (IMOD `.xf` and AreTomo `.aln`) and reconstruct with either package.

## Installation

cryosnaail needs Python 3.12 or newer. It depends on PyTorch and napari.

```bash
pip install git+https://github.com/eshilt2/cryosnaail.git
```

## Quickstart

The easiest way to start is to copy [`examples/tutorial.py`](https://github.com/eshilt2/cryosnaail/blob/master/examples/tutorial.py), which runs the full workflow, and replace the file paths and parameters with your own.

See the [API reference](api.md) for every function.
