import numpy as np
from datetime import datetime
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from utility_functions import lesion_operations as lops
import data_preparation.feature_generation.advanced_feature_generation as fegen

segmentation_map, mni_affine = lops.load_nifti('/Users/giovanni/Data Repositories/stroke_aphasia_prediction/raw_data_sets/templates/brain_masks/ch2_brain_seg.nii.gz')

grey_matter = segmentation_map == 2
white_matter = segmentation_map == 3

shaefer1000, shaefer1000_affine = lops.load_nifti('/Users/giovanni/Data Repositories/stroke_aphasia_prediction/raw_data_sets/templates/brain_masks/Schaefer2018_1000Parcels_7Networks_order_FSLMNI152_1mm.nii.gz')
# shift and flip to bring into the same dimensions/orientation
shaefer1000 = shaefer1000[1:,1:,1:]
shaefer1000 = np.flip(shaefer1000, axis=0)

aal_atlas, aal_affine = lops.load_nifti('/Users/giovanni/Data Repositories/stroke_aphasia_prediction/raw_data_sets/templates/brain_masks/aal.nii.gz')

aal_areas = []
for roi in np.unique(aal_atlas):
    roi_area = aal_atlas == roi
    roi_gm_area = np.logical_and(grey_matter, roi_area)
    aal_areas.append(roi_gm_area)

# density of parcels relative to the voxel resolution
seed_point_densities = [0.05]#, 0.067 0.1, 0.2]
# percent threshold under which parcels are merged to the next bigger one
small_parcel_merge_threshold = 0.2
# threshold for ratio of std to mean centering algorithm to stop early
size_distribution_target = 0.3

n_reshuffles = 3

parcellations = {}

for seed_point_density in seed_point_densities:
    for i in range(n_reshuffles):
        rng = np.random.default_rng(0)
        seed_points = fegen.generate_seed_points(seed_point_density, segmentation_map.shape, 1, rng=rng)

        gm_seed_areas = fegen.merge_small_parcels(fegen.remove_empty_parcels(fegen.centroidal_parcel_generation(seed_points, grey_matter, size_distribution_target=size_distribution_target)), small_parcel_merge_threshold)
        wm_seed_areas = fegen.merge_small_parcels(fegen.remove_empty_parcels(fegen.centroidal_parcel_generation(seed_points, white_matter, size_distribution_target=size_distribution_target)), small_parcel_merge_threshold)

        shifted_wm_seed_areas_gm = np.copy(wm_seed_areas)
        shifted_wm_seed_areas_gm[wm_seed_areas != 0] += gm_seed_areas.max()

        seed_areas_gm = gm_seed_areas + shifted_wm_seed_areas_gm

        seed_areas_gm = fegen.scramble_parcels(seed_areas_gm)

        parcellation_name_gm = f"gmwm_randomdensity{seed_point_density*100}_parcelation_{i+1}"
        parcellations[parcellation_name_gm] = seed_areas_gm

        shifted_wm_seed_areas_shaefer = np.copy(wm_seed_areas)
        shifted_wm_seed_areas_shaefer[wm_seed_areas != 0] += shaefer1000.max()
        shifted_wm_seed_areas_shaefer[shaefer1000 !=0 ] = 0

        seed_areas_shaefer = shaefer1000 + shifted_wm_seed_areas_shaefer

        seed_areas_shaefer = fegen.scramble_parcels(seed_areas_shaefer)
        
        parcellation_name_shaefer = f"shaefer1000_randomdensity{seed_point_density*100}_parcelation_{i+1}"
        parcellations[parcellation_name_shaefer] = seed_areas_shaefer


parcellation_name_shaefer = f"shaefer1000_nowm_parcelation"
parcellations[parcellation_name_shaefer] = fegen.scramble_parcels(shaefer1000)



for parcellation_name, parcellation in parcellations.items():

    folder_path = f"/Users/giovanni/Data Repositories/stroke_aphasia_prediction/raw_data_sets/templates/{parcellation_name}"
    if not os.path.isdir(folder_path):
        os.mkdir(folder_path)
    lops.save_as_nifti(parcellation.astype(float), mni_affine, os.path.join(folder_path, f'{parcellation_name}_parcelation_{datetime.now().strftime("%Y%m%d")}.nii.gz'))


