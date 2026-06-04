import cryosnaail as snaail
import re
import torch
import mrcfile
import matplotlib.pyplot as plt
import starfile
from cryoet_alignment import read, write
from cryoet_alignment.io.cryoet_data_portal import Alignment


tilt_series_path = ''
tilt_Apx_size = 2.5
aln_path = ''
tomo_path = ''
tomo_Apx_size = 10

aunp_diameter_A = 30
alpha_offset = 0
output_dir = ''

aunp_coordinates_path = ''
output_sigmas = True
output_xcorrs = True
output_error = True

#testing
tilt_series_path = '/groups/liza/temp_for_transfer/potential_tomos_for_pub/20230509_CryoProDexSucB_95/patch_tracking/20230509_CryoProDexSucB_95.mrc'
tilt_Apx_size = 2.5
aunp_coordinates_path = '/groups/liza/temp_for_transfer/potential_tomos_for_pub/20230509_CryoProDexSucB_95/patch_tracking/aunps/aunps_picked.star'
aln_path = '/groups/liza/temp_for_transfer/potential_tomos_for_pub/20230509_CryoProDexSucB_95/patch_tracking/20230509_CryoProDexSucB_95'
tomo_path = '/groups/liza/temp_for_transfer/potential_tomos_for_pub/20230509_CryoProDexSucB_95/patch_tracking/20230509_CryoProDexSucB_95_full_rec_BP_3DCTF_BIN4.mrc'
tomo_Apx_size = 10
output_dir = '/nrs/liza/cathy_tomos/ddw/imod_alignments/test/test_cryosnaail_package'
#


### Loading in data ###
# Opening tomogram
with mrcfile.open(tomo_path) as mrctomo:
    # Load tomo data directly into a PyTorch tensor
    invert_tomo = torch.from_numpy(mrctomo.data.copy()) * -1  # flip black and white
tomo_shape = invert_tomo.shape

# Reading alignment file
read_alignment = read(aln_path)
if hasattr(read_alignment, 'xf'):
    aretomo3_alignment = Alignment.from_imod(read_alignment)
    with mrcfile.open(tilt_series_path) as mrctilt:
        tilt = torch.from_numpy(mrctilt.data.copy())
    tilt_shape_init = tilt.shape
    invert_shape = tilt_shape_init[::-1]
    aretomo3_alignment = aretomo3_alignment.to_aretomo(ts_size=invert_shape)
else:
    aretomo3_alignment = read_alignment

# Opening tilt series
with mrcfile.open(tilt_series_path) as mrctilt:
    if aretomo3_alignment.DarkFrames == []:
        tilt = torch.from_numpy(mrctilt.data.copy())
        tilt_shape = tilt.shape
    else:
        tilt = torch.from_numpy(mrctilt.data.copy())
        dark_slices = [frame.section_idx for frame in aretomo3_alignment.DarkFrames]
        # Use torch index selection to keep all slices EXCEPT dark ones
        all_indices = torch.arange(tilt.shape[0])
        keep_indices = all_indices[~torch.isin(all_indices, torch.tensor(dark_slices))]
        tilt = tilt[keep_indices]
        tilt_shape = tilt.shape

invert_shape = tilt_shape[::-1]  # tuple reversal, no change needed
print('loaded files')

aunps = starfile.read(f"{aunp_coordinates_path}")
snaail._make_IMOD_model.make_tomo_IMOD_model(aunps, output_dir)


if alpha_offset != aretomo3_alignment.AlphaOffset and alpha_offset is not None:
    aretomo3_alignment = snaail.fix_alpha_offset(aretomo3_alignment, alpha_offset)



tomo_num = re.findall(r"(._\d*_*)",aln_path)[0] # gets tomo number for im
tomo_name = re.findall(r".*/(.*)",aln_path)[0]

###############################
# peaks = [ent for ent in picks if center_OI[0]+radius_OI > ent[0] and ent[0] >center_OI[0]-radius_OI and center_OI[1]+radius_OI > ent[1] and ent[1] >center_OI[1]-radius_OI]
# if len(peaks) < 12:
#     print(f"{tomo_name} number:{number} picked failed attempting voxel")
#     invert_tomo = invert_tomo.astype(np.float32)
#     _,picks = select_aunps(invert_tomo, .6, (70,50,50), center_OI.tolist(), radius_OI) 

#     peaks = [ent for ent in picks if center_OI[0]+radius_OI > ent[0] and ent[0] >center_OI[0]-radius_OI and center_OI[1]+radius_OI > ent[1] and ent[1] >center_OI[1]-radius_OI]
#     if len(peaks) < 12:
#         print(f"{tomo_name} number:{number} failed")
#         return 'fail'
#     return 'fail'