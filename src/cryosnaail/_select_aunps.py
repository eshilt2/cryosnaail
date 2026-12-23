import torch
from skimage.feature import peak_local_max

def select_aunps(
    inverted_tomo,
    rel_threshold,
    border_cutoff = (70,50,50),
    center=None,
    radius=None,
):
    """Pick candidate AuNPs as local maxima of an inverted tomogram.

    Parameters
    ----------
    inverted_tomo : numpy.ndarray or torch.Tensor
        Tomogram with inverted contrast (AuNPs bright), shape (z, y, x).
    rel_threshold : float
        Minimum peak intensity as a fraction of the maximum, between 0 and 1.
    border_cutoff : tuple of int, default (70, 50, 50)
        Voxels to exclude at the border, as (z, y, x).
    center : sequence of float, optional
        (x, y, z) center of the region to keep.
    radius : int, optional
        Half-width in voxels of the region in x and y. Needed with ``center``.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Peaks, shape (N, 3), as (x, y, z). A tensor if ``center`` is given.
    """
    if torch.is_tensor(inverted_tomo):
        inverted_tomo = inverted_tomo.cpu().numpy()
    peaks = peak_local_max(
        inverted_tomo,
        min_distance=3,
        threshold_rel=rel_threshold,
        exclude_border=border_cutoff,
    )
    peaks = peaks[:, [2, 1, 0]]

    if center is not None:
        peaks = torch.as_tensor(peaks)

        center = torch.tensor(center, dtype=peaks.dtype)

        mask = (
            (peaks[:, :2] > center[:2] - radius)
            & (peaks[:, :2] < center[:2] + radius)
        ).all(dim=1)

        peaks = peaks[mask]#.tolist()
    else:
        peaks = peaks#.tolist()

    return peaks