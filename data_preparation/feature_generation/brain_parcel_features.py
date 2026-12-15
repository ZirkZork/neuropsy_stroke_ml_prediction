import data_preparation.feature_generation.advanced_feature_generation as fegen
import numpy as np
from datetime import datetime
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utility_functions import lesion_operations as lops

segmentation_map, mni_affine = lops.load_nifti('/Users/giovanni/Data Repositories/stroke_aphasia_prediction/raw_data_sets/transformations/ch2_brain_seg.nii.gz')

grey_matter = segmentation_map == 2
white_matter = segmentation_map == 3

# density of parcels relative to the voxel resolution
seed_point_density = 0.1
# percent threshold under which parcels are merged to the next bigger one
small_parcel_merge_threshold = 0.2
# threshold for ratio of std to mean centering algorithm to stop early
size_distribution_target = 0.3

seed_points = fegen.generate_seed_points(seed_point_density, segmentation_map.shape, 1)

gm_seed_areas = fegen.merge_small_parcels(fegen.remove_empty_parcels(fegen.centroidal_parcel_generation(seed_points, grey_matter, size_distribution_target=size_distribution_target)), small_parcel_merge_threshold)
wm_seed_areas = fegen.merge_small_parcels(fegen.remove_empty_parcels(fegen.centroidal_parcel_generation(seed_points, white_matter, size_distribution_target=size_distribution_target)), small_parcel_merge_threshold)

shifted_wm_seed_areas = np.copy(wm_seed_areas)
shifted_wm_seed_areas[wm_seed_areas!=-1] += gm_seed_areas.max() + 1
shifted_wm_seed_areas[wm_seed_areas==-1] = 0

seed_areas = gm_seed_areas + shifted_wm_seed_areas

seed_areas = fegen.scramble_parcels(seed_areas)

parcel_sizes = [(seed_areas == i).sum() for i in np.unique(seed_areas) if i >= 0]
gm_parcel_sizes = parcel_sizes[:int(gm_seed_areas.max()) + 1]
wm_parcel_sizes = parcel_sizes[int(gm_seed_areas.max()) + 1:]

lops.save_as_nifti(seed_areas.astype(float), mni_affine, f'/Users/giovanni/Data Repositories/stroke_aphasia_prediction/raw_data_sets/transformations/ch2_brain_parcels_{datetime.now().strftime("%Y%m%d")}.nii.gz')


