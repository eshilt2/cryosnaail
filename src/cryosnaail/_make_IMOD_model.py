import numpy as np
import pandas as pd
import torch
import imodmodel


def make_tomo_IMOD_model(
    selected_points,        # array, df, tensor : points to be converted
    path_and_name         #
):
    """Write 3D points to an IMOD model file as a single contour.

    Parameters
    ----------
    selected_points : pandas.DataFrame, numpy.ndarray or torch.Tensor
        Points, shape (N, 3) or wider, with x, y, z in the first three columns. A DataFrame can instead use columns ``x``, ``y`` and ``z``.
    path_and_name : str
        Output path without extension. Writes ``{path_and_name}_imodmodel.mod``.
    """
    if isinstance(selected_points, pd.DataFrame):
        df = selected_points.copy()
        # Ensure expected coordinate columns exist
        if not {'x', 'y', 'z'}.issubset(df.columns):
            df = df.iloc[:, :3].copy()
            df.columns = ['x', 'y', 'z']
    else:
        if isinstance(selected_points, torch.Tensor):
            selected_points = (
                selected_points
                .detach()
                .cpu()
                .numpy()
            )
        pts = np.asarray(selected_points)
        if pts.ndim != 2 or pts.shape[1] < 3:
            raise ValueError(
                f"Expected (N,3+) array, got {pts.shape}"
            )
        df = pd.DataFrame(
            pts[:, :3],
            columns=['x', 'y', 'z']
        )
    df['object_id'] = 0
    df['contour_id'] = 0

    imodmodel.write(df, f"{path_and_name}_imodmodel.mod")

