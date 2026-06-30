""" Takes points in 3D and aligns down to tilt series"""

import torch
import numpy as np
from torch_affine_utils.transforms_3d import Rx, Ry, Rz, T, S
from torch_affine_utils import homogenise_coordinates
import matplotlib.pyplot as plt
from torch_image_interpolation.image_interpolation_2d import insert_into_image_2d
from numpy.fft import rfft2, irfft2, fftshift
from scipy.ndimage import rotate

def align_to_tilt_series(tomo_shape,        # tuple : shape of tomogram array
                         tilt_shape,        # tuple : shape of tilt series array
                         peak_coords_OI,    # array : coordinates of AuNPs (x,y,z)
                         bin,               # flt   : binning used in original aretomo3 tomogram reconstruction
                         aretomo3_alignment # class : alignment file created by aretomo3 when aligning tomogram
                         ):
    # move tomogram AU points' origin to (0,0,0)
    translation = T(torch.tensor([[-tomo_shape[2]/2, -tomo_shape[1]/2, -tomo_shape[0]/2]]))
    homogenise_coords = homogenise_coordinates(peak_coords_OI.tolist()).float()
    translated_points = translation @ homogenise_coords.T

    # transform from 3D -> 2D
    t_coords = []
    final_coords = []
    t_coords = []
    

    for z, algnmt in enumerate(aretomo3_alignment.GlobalAlignments):
        rot_z = Rz(torch.tensor([algnmt.rot]))
        rot_y = Ry(torch.tensor([algnmt.tilt]))
        translation = T(torch.tensor([algnmt.tx, algnmt.ty, 0]))
        scaling = S(torch.tensor([[bin, bin, bin]]))
        transform =  translation @ rot_z @ rot_y @ scaling # note: matrix multplx in python is from left to right
        t_points = np.array((transform @ translated_points)[0])
        for i in range(len(t_points[0])):
            t_coords.append([t_points[0][i],t_points[1][i], z])

    
    # translate back to 0,0 corner of tilt series
    translation = T(torch.tensor([tilt_shape[2]/2, tilt_shape[1]/2, 0]))
    coords_h = homogenise_coordinates(t_coords).float()
    t_coords_h = np.array(translation @ coords_h.T)
    final_coords = np.array(list(zip(t_coords_h[0], t_coords_h[1], t_coords_h[2])))
    return final_coords

def make_circle(conv_radius     # int : radius in pixels of circle
                ):
    # creating circle array
    circle_img = np.zeros([conv_radius*2, conv_radius*2])
    center_point = (conv_radius, conv_radius)
    for x in range(conv_radius*2):
        for y in range(conv_radius*2):
            r = (x-center_point[0])**2 + (y-center_point[1])**2
            if round(np.sqrt(r)) < conv_radius:
                circle_img[x][y] = 1
    return circle_img

def make_model_layer_components(tilt,               # array : tilt series array
                                aln,                # 
                                conv_radius,        # int   : radius of sphere/circle
                                final_coords,       # array : coordinates of points
                                ):
    
    base_img = np.zeros_like(tilt)
    
    shape_img = make_circle(conv_radius)

    for i, slice in enumerate(base_img):
        adj_coords = np.array([np.array([coords[1]+1, coords[0]+1]) for coords in final_coords[np.where(final_coords[:,2] == i)]])
        layer, _ = insert_into_image_2d(
        values = torch.ones(len(adj_coords), dtype=torch.float32),
        image=torch.tensor(slice, dtype=torch.float32),
        coordinates=torch.tensor(adj_coords.copy(), dtype=torch.float32))
        base_img[i] = layer
    return base_img, shape_img 


def fourier_conv_cpu(circle_img, base_img, model=False):
    """
    Convolve circle_img with each Z-slice of base_img via FFT.
    
    Args:
        circle_img : 2D array  — the kernel (circle)
        base_img   : 3D array  — (Z, H, W) volume with peaks
        model      : bool      — if True, also return coordinate list
    Returns:
        conv_image     : 3D convolved volume
        rev_conv_coords: list of [x, y, z] coords where result >= 1 (if model=True)
    """
    H, W = base_img.shape[1], base_img.shape[2]

    # Pad kernel to match base_img spatial dims
    if circle_img.shape != (H, W):
        ph = H - circle_img.shape[0]
        pw = W - circle_img.shape[1]
        circle_img = np.pad(
            circle_img,
            [(ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)]
        )

    kernel = circle_img.astype(np.float64)
    image  = base_img.astype(np.float64)

    # Batched FFT over all Z slices at once
    kernel_fft = rfft2(kernel[None], axes=(-2, -1))          # (1, H, W//2+1)
    image_fft  = rfft2(image, axes=(-2, -1))                 # (Z, H, W//2+1)

    conv_image = fftshift(
        irfft2(kernel_fft * image_fft, axes=(-2, -1)),
        axes=(-2, -1)
    )
    conv_image = np.roll(conv_image, shift=(-1, -1), axis=(-2, -1))

    # Coordinate extraction (only if needed)
    rev_conv_coords = []
    if model:
        zz, yy, xx = np.where(conv_image >= 1)
        # Reverse to [x, y, z] order
        rev_conv_coords = np.stack([xx, yy, zz], axis=1).tolist()

    return conv_image, rev_conv_coords


def fourier_conv_gpu(circle_img, base_img, model=False):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Pad kernel if needed
    H, W = base_img.shape[1], base_img.shape[2]
    if circle_img.shape != (H, W):
        ph = H - circle_img.shape[0]
        pw = W - circle_img.shape[1]
        circle_img = np.pad(circle_img, [(ph//2, ph - ph//2), (pw//2, pw - pw//2)])

    kernel = torch.tensor(circle_img, dtype=torch.float32).unsqueeze(0).to(device)  # (1, H, W)
    image  = torch.tensor(base_img,   dtype=torch.float32).to(device)               # (Z, H, W)

    kernel_fft = torch.fft.rfft2(kernel)
    image_fft  = torch.fft.rfft2(image)

    conv = torch.fft.fftshift(
        torch.fft.irfft2(kernel_fft * image_fft),
        dim=(-2, -1)
    )
    conv = torch.roll(conv, shifts=(-1, -1), dims=(-2, -1))

    conv_image = conv.cpu().numpy()

    rev_conv_coords = []
    if model:
        zz, yy, xx = np.where(conv_image >= 1)
        rev_conv_coords = np.stack([xx, yy, zz], axis=1).tolist()

    return conv_image, rev_conv_coords