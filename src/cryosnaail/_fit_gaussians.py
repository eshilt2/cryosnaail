import numpy as np
from scipy.optimize import curve_fit


def find_3d_gaussian_peaks(invert_tomo,                     # array : initially aligned data from tomogram.mrc * -1 
                           peak_coords,                     # list  : list of coordinate list [x,y,z]
                           aunp_size,                       # int   : 
                           min_cutoff = 0,                      # int   : disregaurds points with sigmas below certain percentile or sigma size
                           max_cutoff = 100,                      # int   : disregaurd points with sigmas above certain percentile or sigma size
                           cutoff_type = 'percentile',       # str    : determines cutoff type, 'percentile' or 'size'
                           maxfev = 500
                           ):
    """Refine AuNP positions by fitting a 3D Gaussian to a cube around each pick.

    Parameters
    ----------
    invert_tomo : numpy.ndarray
        Tomogram with inverted contrast (AuNPs bright), shape (z, y, x).
    peak_coords : numpy.ndarray
        Initial picks, shape (N, 3), as (x, y, z), at least ``2 * aunp_size`` voxels from every edge.
    aunp_size : int
        AuNP diameter in voxels. Sets the crop size (``4 * aunp_size``) and the bounds on the fitted sigmas.
    min_cutoff : float, default 0
        Lower cutoff on the fitted sigmas, a percentile or a size depending on ``cutoff_type``.
    max_cutoff : float, default 100
        Upper cutoff on the fitted sigmas.
    cutoff_type : {"percentile", "size"}, default "percentile"
        Whether the cutoffs are percentiles of the fitted sigmas or absolute z sigma value in voxels.
    maxfev : int, default 500
        Maximum number of function evaluations per fit.

    Returns
    -------
    peak_coords_OI : numpy.ndarray
        Refined coordinates of the kept picks, shape (M, 3), as (x, y, z).
    arr_fits : numpy.ndarray
        Fitted Gaussians of the kept picks, shape (M, 4 * aunp_size, 4 * aunp_size, 4 * aunp_size).
    arr_sigmas : numpy.ndarray
        Fitted sigmas of the kept picks, shape (M, 3), as (x, y, z).
    discarded_sigmas : numpy.ndarray
        Sigmas of the removed picks, shape (K, 3). NaN for failed fits.
    """
    n = len(peak_coords)
    
    area_shape = (aunp_size*4, aunp_size*4, aunp_size*4)


    new_point_coords = np.full((n, 3), np.nan)
    arr_sigmas = np.full((n, 3), np.nan)
    arr_fits = np.full((n, *area_shape), np.nan)

    failed = []

    x = np.arange(area_shape[2])
    y = np.arange(area_shape[1])
    z = np.arange(area_shape[0])
    z, y, x = np.meshgrid(z, y, x, indexing='ij')
    coords = (x, y, z)
    for i,entry in enumerate(peak_coords):
        # crops area around each point
        entry_rounded = entry.astype(int)
        selected_area = invert_tomo[entry_rounded[2]-(aunp_size*2):entry_rounded[2]+(aunp_size*2),entry_rounded[1]-(aunp_size*2):entry_rounded[1]+(aunp_size*2), entry_rounded[0]-(aunp_size*2):entry_rounded[0]+(aunp_size*2)]
        raw_selected_area = selected_area.copy() # used for figure making
        selected_area = selected_area - selected_area.min()


        guess = [area_shape[0]/2, area_shape[1]/2, area_shape[2]/2, selected_area.max(), aunp_size/2, aunp_size/2, aunp_size, selected_area.min()]
        bounds = ([.01, .01, .01, 0, 0.01, 0.01, 0.01, -np.inf], [area_shape[0], area_shape[1], area_shape[2], np.inf, aunp_size, aunp_size, aunp_size*2, np.inf])
        try:
            fit, _ = curve_fit(get_3d_gaussian, coords, selected_area.ravel(), p0=guess, bounds = bounds, method = 'trf', maxfev = maxfev) # added maxfev = 50000 on 02/09/2026
        except RuntimeError:
            try:
                fit, _ = curve_fit(get_3d_gaussian, coords, selected_area.ravel(), p0=guess, bounds = bounds, method = 'dogbox', maxfev = maxfev) # added maxfev = 50000 on 02/09/2026
            except RuntimeError:
                failed.append(i)
                continue
        x0, y0, z0, amp, sigx, sigy, sigz, back = fit
        arr_fits[i] = get_3d_gaussian((x,y,z),*fit).reshape(area_shape)
        # recenter relative to entry_rounded, since that's what the crop window
        # was actually positioned on -- using the raw (possibly fractional) entry
        # here would offset the result by entry's fractional part
        x_c = x0-aunp_size*2 + entry_rounded[0]
        y_c = y0-aunp_size*2 + entry_rounded[1]
        z_c = z0-aunp_size*2 + entry_rounded[2]
        new_point_coords[i] = [x_c, y_c, z_c]
        arr_sigmas[i] = [sigx, sigy, sigz]

            
    # new_point_coords = np.array(new_point_coords)
    if cutoff_type == "percentile":
        # keep a pick only if every sigma is within the percentile limits;
        # failed fits (NaN) fail every comparison, so they are removed too
        mask = np.ones(len(arr_sigmas), dtype=bool)
        for dim in range(3):
            lower = np.nanpercentile(arr_sigmas[:, dim], min_cutoff)
            upper = np.nanpercentile(arr_sigmas[:, dim], max_cutoff)
            mask &= (
                (arr_sigmas[:, dim] >= lower) &
                (arr_sigmas[:, dim] <= upper)
            )

        peak_coords_OI = new_point_coords[mask]
        discarded_sigmas = arr_sigmas[~mask]
        arr_sigmas = arr_sigmas[mask]
        arr_fits = arr_fits[mask]

    elif cutoff_type == "size":
        for dim in range(3):
            mask = (arr_sigmas[:,dim] >= min_cutoff) & (arr_sigmas[:,dim] <= max_cutoff)
        peak_coords_OI = new_point_coords[mask]
        arr_fits = arr_fits[mask]
        discarded_sigmas = arr_sigmas[~mask]
        arr_sigmas = arr_sigmas[mask]


    return peak_coords_OI, arr_fits, arr_sigmas, discarded_sigmas 

def get_3d_gaussian(xyz, x0, y0, z0, amp, sigma_x, sigma_y, sigma_z, background): 
    """3D Gaussian plus a constant background, flattened for ``curve_fit``.

    Parameters
    ----------
    xyz : tuple of numpy.ndarray
        Coordinate grids (x, y, z).
    x0, y0, z0, amp, sigma_x, sigma_y, sigma_z, background : float
        Gaussian parameters.

    Returns
    -------
    numpy.ndarray
        The values at all coordinates, as a 1D array.
    """
    x, y, z = xyz
    g_3d = amp * np.exp(
        -(((x - x0)**2) / (2 * sigma_x**2) + 
          ((y - y0)**2) / (2 * sigma_y**2) + 
          ((z - z0)**2) / (2 * sigma_z**2))
    ) + background
    return g_3d.ravel()

def find_2d_gaussian_peak(image,        # array : initially aligned data from tomogram.mrc * -1 
                          peak_coords,   # tuple : coords for initial guess
                          search_radius,
                          sigma = None
                          ): 
    """Fit a 2D Gaussian to the peak of an image to get a sub-pixel position.

    Parameters
    ----------
    image : numpy.ndarray
        2D image with one peak.
    peak_coords : tuple of int
        Initial guess for the peak, as (row, column).
    search_radius : int
        Upper bound for the fitted position, in pixels.
    sigma : tuple of float, optional
        Fixed widths (sigma_x, sigma_y), allowed to vary by 10%.

    Returns
    -------
    raw_shift : tuple of float
        Peak position (x, y). NaN if the image is flat.
    fitted_gauss : numpy.ndarray or None
        Fitted Gaussian, same shape as ``image``.
    sigmas : tuple of float or None
        Fitted widths (sigma_x, sigma_y).
    """
    if image[tuple(peak_coords)] < 0:
        image = image - image.min()
    if image.min() == image.max():
        raw_shift = (np.nan, np.nan)
        fitted_gauss = None
        sigmas = None
        return raw_shift, fitted_gauss, sigmas
    shape_img = image.shape
    x = np.arange(shape_img[1]) # x = 0 would be the first column 
    y = np.arange(shape_img[0]) # y = 0 would be the first row

    x,y = np.meshgrid(x,y)
    coords = (x, y)
    if sigma == None:
        guess = [peak_coords[1], peak_coords[0], image.max(), shape_img[0]/20, shape_img[1]/20, image.min()] # [peak_coords[1], peak_coords[0], image.max(), shape_img[0]/10, shape_img[1]/10, image.min()]
        bounds = ([0, 0, 0, 0.1, 0.1, -np.inf], [search_radius, search_radius, np.inf, np.inf, np.inf, np.inf])
    else:
        guess = [peak_coords[1], peak_coords[0], image.max(), sigma[0], sigma[1], image.min()]
        bounds = ([0, 0, 0, sigma[0]-(sigma[0]*.1), sigma[1]-(sigma[1]*.1), -np.inf], [search_radius, search_radius, image.max(), sigma[0]+(sigma[0]*.1), sigma[1]+(sigma[1]*.1), np.inf])
    try:
        fit, _ = curve_fit(get_2d_gaussian, coords, image.ravel(), p0=guess, bounds = bounds, method = 'trf', maxfev = 5000)
    except RuntimeError:
        fit, _ = curve_fit(get_2d_gaussian, coords, image.ravel(), p0=guess, bounds = bounds, method = 'dogbox', maxfev = 5000)
    x0, y0, amp, sigx, sigy, back = fit
    fitted_gauss = get_2d_gaussian((x,y),*fit).reshape(shape_img)
    raw_shift = (x0, y0) 
    sigmas = (sigx, sigy)

    return raw_shift, fitted_gauss, sigmas

def get_2d_gaussian(xy, x0, y0, amp, sigma_x, sigma_y, background):
    """2D Gaussian plus a constant background, flattened for ``curve_fit``.

    Parameters
    ----------
    xy : tuple of numpy.ndarray
        Coordinate grids (x, y).
    x0, y0, amp, sigma_x, sigma_y, background : float
        Gaussian parameters.

    Returns
    -------
    numpy.ndarray
        The values at all coordinates, as a 1D array.
    """
    x, y = xy
    g_2d = amp * np.exp(
        -(((x - x0)**2) / (2 * sigma_x**2) + 
          ((y - y0)**2) / (2 * sigma_y**2)) 
    ) + background
    return g_2d.ravel()
