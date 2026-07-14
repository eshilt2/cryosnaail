from cryosnaail._make_IMOD_model import *
from cryosnaail._fix_alpha_offset import *
from cryosnaail._select_aunps import *
from cryosnaail._napari_widgets import *
from cryosnaail._fit_gaussians import *
from cryosnaail._plots import *
from cryosnaail._create_model_layer import *
from cryosnaail._cross_correlations import *
from cryosnaail._aretomo_imod import *

import re

import torch
import mrcfile
import matplotlib.pyplot as plt
import starfile
from cryoet_alignment import read, write
from cryoet_alignment.io.cryoet_data_portal import Alignment

### USER INPUTS — edit these as you see fit for your analyis ###

name            = "20230509_CryoProDexSucB_95"
az_center       = np.array((401, 683, 201))
radius          = 120
aunp_diameter_A = 30
tilt_px_size    = 2.5
tomo_vox_size   = 10
output_dir_path = "/nrs/liza/cathy_tomos/ddw/imod_alignments/test/test_cryosnaail_package/"
tilt_path       = "/groups/liza/temp_for_transfer/potential_tomos_for_pub/20230509_CryoProDexSucB_95/patch_tracking/20230509_CryoProDexSucB_95.mrc"
aln_path        = "/groups/liza/temp_for_transfer/potential_tomos_for_pub/20230509_CryoProDexSucB_95/patch_tracking/20230509_CryoProDexSucB_95"
tomo_path       = "/groups/liza/temp_for_transfer/potential_tomos_for_pub/20230509_CryoProDexSucB_95/patch_tracking/20230509_CryoProDexSucB_95_full_rec_BP_3DCTF_BIN4.mrc"
aunp_picks_path = "/groups/liza/temp_for_transfer/potential_tomos_for_pub/20230509_CryoProDexSucB_95/patch_tracking/aunps/aunps_picked.star"
tilt_com_path   = "/groups/liza/temp_for_transfer/potential_tomos_for_pub/20230509_CryoProDexSucB_95/patch_tracking/tilt.com"
#


### Loading in data ###
tomo_name = re.findall(r".*/(.*)",aln_path)[0]

# Opening tomogram
with mrcfile.open(tomo_path) as mrctomo:
    # Load tomo data directly into a PyTorch tensor
    reg_tomo = mrctomo.data ## Have this if running napari picker
    invert_tomo = mrctomo.data * -1  # flip black and white
    tomo_shape = invert_tomo.shape

# Reading alignment file
read_alignment = read(aln_path)
if hasattr(read_alignment, 'xf'):
    aretomo3_alignment = Alignment.from_imod(read_alignment)
    with mrcfile.open(tilt_path) as mrctilt:
        tilt = mrctilt.data
    tilt_shape_init = tilt.shape
    init_invert_shape = tilt_shape_init[::-1]
    aretomo3_alignment = aretomo3_alignment.to_aretomo(ts_size=init_invert_shape)
else:
    with mrcfile.open(tilt_path) as mrctilt:
        tilt = mrctilt.data
        init_invert_shape = tilt.shape[::-1]
    aretomo3_alignment = read_alignment

# Opening tilt series
with mrcfile.open(tilt_path) as mrctilt:
    if aretomo3_alignment.DarkFrames == []:
        tilt = mrctilt.data
        tilt_shape = tilt.shape
    else:
        tilt = mrctilt.data
        dark_slices = [frame.section_idx for frame in aretomo3_alignment.DarkFrames]
        tilt = np.delete(tilt, dark_slices, axis = 0)
        tilt_shape = tilt.shape 

invert_shape = tilt_shape[::-1]
print('loaded files')

#example of how to load aunps - loads in self picked aunp positions
aunps_meta = starfile.read(aunp_picks_path)
aunps = aunps_meta[["positionX", "positionY", "positionZ"]].to_numpy(dtype=np.float32)
make_tomo_IMOD_model(aunps, output_dir_path + 'init_peaks')

alpha_offset = find_alpha_offset_etomo(tilt_com_path)
if alpha_offset != aretomo3_alignment.AlphaOffset and alpha_offset is not None:
    aretomo3_alignment = fix_alpha_offset(aretomo3_alignment, alpha_offset)

bin = tomo_vox_size/tilt_px_size
aunp_radius = int(aunp_diameter_A/2/tilt_px_size)
search_radius = int(100/tilt_px_size) #maximum square search radius in A converted to pixels 
###############################
lower = az_center[:2] - radius
upper = az_center[:2] + radius

mask = ((aunps[:, :2] > lower) & (aunps[:, :2] < upper)).all(axis=1)
peaks = aunps[mask]

#this will override above self entered picks here just for an example of local peak max selection
aunps = select_aunps(invert_tomo, .6, (70,50,50), az_center, radius) 
points_selected = len(aunps)
print(f'number of aunps selected: {points_selected}')

#this will override above peak selection, this is just to show napari integration
meta = adj_rel_threshold(reg_tomo, '/nrs/liza/cathy_tomos/ddw/imod_alignments/test/test_cryosnaail_package/', 3)
arr = np.load(output_dir_path +'napari_selected_metadata.npy', allow_pickle = True).item()
peaks = arr["all_picks"]
peaks = peaks[:, [2, 1, 0]]

peak_coords_rounded = peaks.astype(int)
peak_coords_OI, fits, list_of_sigmas, discarded_points = find_3d_gaussian_peaks(invert_tomo, peak_coords_rounded, 3, 5, 95, "percentile") # maybe make it so just entering "size" makes it restrict based on aunp size? so not manual?

make_tomo_IMOD_model(peak_coords_OI, output_dir_path + 'centered')
plot_3d_sigmas_test(list_of_sigmas, tomo_name, output_dir_path, discarded_points)

final_coords = align_to_tilt_series(tomo_shape, tilt_shape, peak_coords_OI, bin, aretomo3_alignment)
z, y, x = final_coords.T
rev_conv_coords = np.stack((z, y, x.astype(int)), axis=1)
make_tomo_IMOD_model(rev_conv_coords, output_dir_path + 'tilt')
base_img, circle_img = make_model_layer_components(tilt, aretomo3_alignment, aunp_radius, final_coords)

conv_image, rev_conv_coords_test = fourier_conv_gpu(circle_img, base_img, True)

print('made model')


_, shift, saved_cropped_phase_gpu = xcorr_gpu(tilt*-1, conv_image, search_radius)
plot_xcorrs(saved_cropped_phase_gpu, shift, search_radius, name, output_dir_path + 'modelxtilt_xcorr_gpu')

#use CPU version if GPU fails
# _, shift, saved_cropped_phase = xcorr_cpu(tilt*-1, conv_image, search_radius)
# plot_xcorrs(saved_cropped_phase, shift, search_radius, name, output_dir_path + 'modelxtilt_xcorr_cpu')

ideal_sigma, auto_shift, auto_cropped_phase = xcorr_gpu(conv_image, conv_image, search_radius)
plot_xcorrs(auto_cropped_phase, auto_shift, search_radius, name, output_dir_path + 'modelxmodel_xcorr')

_, sigma_fixed_shift, sigma_fixed_phase = xcorr_gpu(tilt*-1, conv_image, search_radius, ideal_sigma)
plot_xcorrs(sigma_fixed_phase, sigma_fixed_shift, search_radius, name, output_dir_path + 'modelxtilt_ideal_sigma_xcorr')

for i, algnmt in enumerate(aretomo3_alignment.GlobalAlignments):
    algnmt.tx = algnmt.tx + shift[i][0] 
    algnmt.ty = algnmt.ty + shift[i][1]

aretomo3_alignment.LocalAlignments = [] # if this was run w local patch correction, this removes that 
aretomo3_alignment.NumPatches = 0 # also to revert from initial local patch correction to global only

imod_aln = aretomo_to_imod(aretomo3_alignment, init_invert_shape, tilt_px_size)
write(imod_aln, output_dir_path + '/' + name)
write(aretomo3_alignment, output_dir_path+ name +".aln")




print('')
### Save results to df at the end ###
df = pd.DataFrame([{
    "name":             name,
    "az_center":        az_center.tolist(),   # .tolist() so it's csv-friendly
    "radius":           radius,
    "shift":            shift,
    "points_selected":  len(peak_coords_OI),
    "aunp_size_A":      aunp_diameter_A,
    "tilt_px_size":     tilt_px_size,
    "tomo_vox_size":    tomo_vox_size,
    "alpha_offset":     alpha_offset,
    "output_path":      output_dir_path,
    "tilt_path":        tilt_path,
    "aln_path":         aln_path,
    "tomo_path":        tomo_path,
    "aunp_picks_path":  aunp_picks_path,
}])

df.to_csv(output_dir_path + name + "_results.csv", index=False)

reconstruction('/nrs/liza/AreTomo3/AreTomo3', output_dir_path, '.mrc', serial = 1, wbp = 1, flipvol = 1, volz = 1500, atbin = 4, gpu =0, cs = 0.01)

