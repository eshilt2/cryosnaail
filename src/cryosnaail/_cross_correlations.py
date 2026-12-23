import numpy as np
import torch
from numpy.fft import rfft2, irfft2, fftshift
from cryosnaail._fit_gaussians import find_2d_gaussian_peak


def cross_corr(tilt,            # array : numpy a 
               conv_image,
               search_radius = 50,
               sigma = None 
               ):
        """Older version of [`xcorr_cpu`][cryosnaail.xcorr_cpu]. Not public."""
        raw_shift = np.zeros([tilt.shape[0],2])
        shift = np.zeros([tilt.shape[0],2])
        saved_cropped_phase = np.zeros([conv_image.shape[0],100,100])


        y_shape = int(conv_image.shape[2]/2)
        x_shape = int(conv_image.shape[1]/2)
        for i, slice in enumerate(conv_image):
            tilt_fft = rfft2(tilt[i])
            conv_img_fft = rfft2(conv_image[i])
            cross = tilt_fft*conv_img_fft.conj()
            phase = fftshift(irfft2(cross))
            cropped_phase = phase[x_shape-search_radius:x_shape+search_radius, y_shape-search_radius:y_shape+search_radius]
            raw_shift[i] = np.unravel_index(np.argmax(cropped_phase, axis=None), cropped_phase.shape)
            raw_shift[i], _, sigmas = find_2d_gaussian_peak(cropped_phase, raw_shift[i].astype('int'), sigma)
            shift[i] = raw_shift[i][0] - search_radius, raw_shift[i][1] - search_radius
            saved_cropped_phase[i] = cropped_phase
        return sigmas, shift, saved_cropped_phase


def xcorr_cpu(tilt,            # array : numpy a 
               conv_image,
               search_radius = 50,
               sigma = None 
               ):
        """Cross-correlate each tilt with the model layer using NumPy FFTs, and fit the peak with a 2D Gaussian.

        Parameters
        ----------
        tilt : numpy.ndarray
            Tilt series, shape (number of tilts, y, x).
        conv_image : numpy.ndarray
            Model layer, same shape as ``tilt``, from [`fourier_conv`][cryosnaail.fourier_conv].
        search_radius : int, default 50
            Half-width in pixels of the window searched for the peak.
        sigma : tuple of float, optional
            Fixed Gaussian widths (sigma_x, sigma_y) for the fit, allowed to vary by 10%. Fitted freely if None.

        Returns
        -------
        sigmas : tuple of float or None
            Fitted widths (sigma_x, sigma_y) of the last tilt.
        shift : numpy.ndarray
            Peak offset from the window center, shape (number of tilts, 2), as (x, y) in pixels. NaN for flat windows.
        saved_cropped_phase : numpy.ndarray
            Correlation windows, shape (number of tilts, 2 * search_radius, 2 * search_radius).
        """
        raw_shift = np.zeros([tilt.shape[0],2])
        shift = np.zeros([tilt.shape[0],2])
        saved_cropped_phase = np.zeros([conv_image.shape[0],search_radius*2,search_radius*2])


        y_shape = int(conv_image.shape[2]/2)
        x_shape = int(conv_image.shape[1]/2)
        tilt_fft = rfft2(tilt, axes = (1,2))
        conv_img_fft = rfft2(conv_image, axes = (1,2))
        cross = tilt_fft*conv_img_fft.conj()
        phase = fftshift(irfft2(cross, axes = (1,2)), axes = (1,2))
        for i, slice in enumerate(phase):
            cropped_phase = slice[x_shape-search_radius:x_shape+search_radius, y_shape-search_radius:y_shape+search_radius]
            raw_shift[i] = np.unravel_index(np.argmax(cropped_phase, axis=None), cropped_phase.shape)
            raw_shift[i], _, sigmas = find_2d_gaussian_peak(cropped_phase, raw_shift[i].astype('int'), search_radius*2, sigma)
            shift[i] = raw_shift[i][0] - search_radius, raw_shift[i][1] - search_radius
            saved_cropped_phase[i] = cropped_phase
        return sigmas, shift, saved_cropped_phase

def xcorr_gpu(tilt,            # array : numpy a 
               conv_image,
               search_radius = 50,
               sigma = None 
               ):
        """Cross-correlate each tilt with the model layer using PyTorch FFTs, and fit the peak with a 2D Gaussian.

        Parameters
        ----------
        tilt : numpy.ndarray
            Tilt series, shape (number of tilts, y, x).
        conv_image : numpy.ndarray
            Model layer, same shape as ``tilt``, from [`fourier_conv`][cryosnaail.fourier_conv].
        search_radius : int, default 50
            Half-width in pixels of the window searched for the peak.
        sigma : tuple of float, optional
            Fixed Gaussian widths (sigma_x, sigma_y) for the fit, allowed to vary by 10%. Fitted freely if None.

        Returns
        -------
        sigmas : tuple of float or None
            Fitted widths (sigma_x, sigma_y) of the last tilt.
        shift : numpy.ndarray
            Peak offset from the window center, shape (number of tilts, 2), as (x, y) in pixels. NaN for flat windows.
        saved_cropped_phase : numpy.ndarray
            Correlation windows, shape (number of tilts, 2 * search_radius, 2 * search_radius).
        """
        raw_shift = np.zeros([tilt.shape[0],2])
        shift = np.zeros([tilt.shape[0],2])
        saved_cropped_phase = np.zeros([conv_image.shape[0],search_radius*2,search_radius*2])
        tilt = torch.tensor(tilt, dtype=torch.float32)
        conv_image = torch.tensor(conv_image, dtype=torch.float32)

        y_shape = int(conv_image.shape[2]/2)
        x_shape = int(conv_image.shape[1]/2)
        tilt_fft = torch.fft.rfft2(tilt, dim = (1,2))
        conv_img_fft = torch.fft.rfft2(conv_image, dim = (1,2))
        cross = tilt_fft*conv_img_fft.conj()
        phase = torch.fft.fftshift(torch.fft.irfft2(cross, dim = (1,2)), dim = (1,2)).cpu().numpy()
        for i, slice in enumerate(phase):
            cropped_phase = slice[x_shape-search_radius:x_shape+search_radius, y_shape-search_radius:y_shape+search_radius]
            raw_shift[i] = np.unravel_index(np.argmax(cropped_phase, axis=None), cropped_phase.shape)
            raw_shift[i], _, sigmas = find_2d_gaussian_peak(cropped_phase, raw_shift[i].astype('int'), search_radius*2, sigma)
            shift[i] = raw_shift[i][0] - search_radius, raw_shift[i][1] - search_radius
            if np.isnan(shift[i]).any():
                print(f"xcorr_gpu: tilt index {i} had a flat/uninformative correlation window; "
                      f"shift[{i}] is NaN, not a real measurement -- check this tilt before applying its shift.")
            saved_cropped_phase[i] = cropped_phase
        return sigmas, shift, saved_cropped_phase
