import torch
from skimage.feature import peak_local_max

def select_aunps(
    inverted_tomo,
    rel_threshold,
    border_cutoff = (70,50,50),
    center=None,
    radius=None,
):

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