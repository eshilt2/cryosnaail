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
    # NOTE: must be the true geometric center (N-1)/2, not N//2 -- IMOD's tilt
    # program centers its reconstructed volume there, not at N//2 (verified
    # empirically against an actual IMOD newstack+tilt+clip rotx reconstruction;
    # the two only coincide when N is odd, which is why this was masked before)
    translation = T(torch.tensor([[-(tomo_shape[2]-1)/2, -(tomo_shape[1]-1)/2, -(tomo_shape[0]-1)/2]]))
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
    # same (N-1)/2 true-center convention as above
    translation = T(torch.tensor([(tilt_shape[2]-1)/2, (tilt_shape[1]-1)/2, 0]))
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


def pad_kernel_to_shape(kernel_img, target_shape):
    """
    Zero-pad `kernel_img` (assumed even-sized, e.g. from make_circle) up to
    `target_shape` = (H, W), and return the (roll_y, roll_x) shift that must
    be applied to a convolution result computed with this padded kernel in
    order to exactly re-center it on the original input coordinates.

    Padding an even-sized kernel into an axis of odd length is inherently
    asymmetric (the two pad amounts differ by one pixel: `ph // 2` vs
    `ph - ph // 2`), which shifts the kernel's effective center by one extra
    pixel compared to the even-length case. A single hard-coded roll
    (e.g. always -1) only corrects the even case and leaves a residual
    1-pixel error whenever H or W is odd. Returning a roll that depends on
    the parity of each axis keeps the net correction consistent regardless
    of image shape.
    """
    H, W = target_shape
    kh, kw = kernel_img.shape
    ph, pw = H - kh, W - kw
    if (ph, pw) != (0, 0):
        kernel_img = np.pad(
            kernel_img,
            [(ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)]
        )
    roll_y = -1 if H % 2 == 0 else 0
    roll_x = -1 if W % 2 == 0 else 0
    return kernel_img, (roll_y, roll_x)


def fourier_conv_fixed(circle_img, base_img, model=False, use_cpu=False):
    """
    Convolve circle_img with each Z-slice of base_img via FFT, using
    pad_kernel_to_shape so the result is correctly centered whether
    base_img's H/W are even or odd (see pad_kernel_to_shape / the old
    fourier_conv_cpu / fourier_conv_gpu, which always assumed even).

    Runs on GPU via torch when available. Pass use_cpu=True to force the
    plain numpy implementation instead; it's also used automatically as a
    fallback if the torch path raises at runtime (e.g. a CUDA error).
    """
    if not use_cpu:
        try:
            return _fourier_conv_torch(circle_img, base_img, model)
        except RuntimeError as exc:
            print(f"fourier_conv_fixed: GPU path failed ({exc}); falling back to CPU")
    return _fourier_conv_numpy(circle_img, base_img, model)


def _fourier_conv_numpy(circle_img, base_img, model=False):
    H, W = base_img.shape[1], base_img.shape[2]
    circle_img, (roll_y, roll_x) = pad_kernel_to_shape(circle_img, (H, W))

    kernel = circle_img.astype(np.float64)
    image  = base_img.astype(np.float64)

    kernel_fft = rfft2(kernel[None], axes=(-2, -1))
    image_fft  = rfft2(image, axes=(-2, -1))

    # s=(H, W) is required: irfft2 assumes an even-length last axis when s
    # isn't given explicitly, silently dropping one column whenever W is odd
    conv_image = fftshift(
        irfft2(kernel_fft * image_fft, s=(H, W), axes=(-2, -1)),
        axes=(-2, -1)
    )
    conv_image = np.roll(conv_image, shift=(roll_y, roll_x), axis=(-2, -1))

    rev_conv_coords = []
    if model:
        zz, yy, xx = np.where(conv_image >= 1)
        rev_conv_coords = np.stack([xx, yy, zz], axis=1).tolist()

    return conv_image, rev_conv_coords


def _fourier_conv_torch(circle_img, base_img, model=False):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    H, W = base_img.shape[1], base_img.shape[2]
    circle_img, (roll_y, roll_x) = pad_kernel_to_shape(circle_img, (H, W))

    kernel = torch.tensor(circle_img, dtype=torch.float32).unsqueeze(0).to(device)
    image  = torch.tensor(base_img,   dtype=torch.float32).to(device)

    kernel_fft = torch.fft.rfft2(kernel)
    image_fft  = torch.fft.rfft2(image)

    # s=(H, W) is required: irfft2 assumes an even-length last axis when s
    # isn't given explicitly, silently dropping one column whenever W is odd
    conv = torch.fft.fftshift(
        torch.fft.irfft2(kernel_fft * image_fft, s=(H, W)),
        dim=(-2, -1)
    )
    conv = torch.roll(conv, shifts=(roll_y, roll_x), dims=(-2, -1))

    conv_image = conv.cpu().numpy()

    rev_conv_coords = []
    if model:
        zz, yy, xx = np.where(conv_image >= 1)
        rev_conv_coords = np.stack([xx, yy, zz], axis=1).tolist()

    return conv_image, rev_conv_coords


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