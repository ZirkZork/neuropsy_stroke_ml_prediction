 
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
from datetime import datetime
import time
sys.path.append(os.path.join(os.path.dirname(__file__), "../..")) 
import data_preparation.feature_generation.advanced_feature_generation as feta
from utility_functions import UI_windows as uiiai
from utility_functions import lesion_operations as lops

import numpy as np
import pandas as pd
import pickle as pkl

filepath_dict = {
    "training_setup": "file",
    "feature_template": "file",
    "lesion_map_folder": "dir",
}

filepath_dict = uiiai.data_choose_file_paths(filepath_dict)

with open(filepath_dict["training_setup"], "rb") as f:
    training_setup = pkl.load(f)
feature_template_map, feature_affine = lops.load_nifti(filepath_dict["feature_template"])
parcel_sizes = np.asarray([(feature_template_map == i).sum() for i in np.unique(feature_template_map) if i > 0])
lesion_maps, map_dimensions, map_affine, found_map_ids = lops.load_lesion_maps(list(training_setup["subject_ids"]), filepath_dict["lesion_map_folder"], 1, 0)

assert(np.all(map_affine == feature_affine))

n_subjects = len(found_map_ids)
max_n_features = int(feature_template_map.max())
new_full_brain_feature_vectors = np.zeros((n_subjects, max_n_features))

for i in range(n_subjects):
    print(f"Getting parcel coverage for subject {i + 1} of {n_subjects}.")
    new_full_brain_feature_vectors[i] = feta.get_seed_region_coverage_w_bounding_box(feature_template_map.astype(int), (lesion_maps[i]>0.45).astype(int))

feature_overlap = (new_full_brain_feature_vectors > 0).sum(axis=0) / n_subjects
nonzero_features = feature_overlap > 0.05
subject_volume = new_full_brain_feature_vectors[:, nonzero_features].sum(axis=1)
included_subjects = subject_volume > 0.1

training_setup["features"] = new_full_brain_feature_vectors[included_subjects][:,nonzero_features] * parcel_sizes[nonzero_features]
training_setup["targets"] = training_setup["targets"][included_subjects]
training_setup["subject_ids"] = training_setup["subject_ids"][included_subjects]

with open(filepath_dict["training_setup"].replace(".pkl", f"_volumetric_{datetime.now().strftime("%Y%m%d")}.pkl"), "wb") as f:
    pkl.dump(training_setup, f)

inclusion_map = feta.apply_parcel_values(np.arange(nonzero_features.sum()), feature_template_map, np.flatnonzero(nonzero_features))
inclusion_map_deprecated = np.zeros(feature_template_map.shape)
for i, j in enumerate(np.flatnonzero(nonzero_features)):
    inclusion_map_deprecated[feature_template_map==j]=i
lops.save_as_nifti(inclusion_map, feature_affine, os.path.join(os.path.dirname(filepath_dict["training_setup"]), f"included_features_{datetime.now().strftime("%Y%m%d")}.nii"))

overlap_map = feta.apply_parcel_values(feature_overlap, feature_template_map)
overlap_map_deprecated = np.zeros(feature_template_map.shape)
for i in range (max_n_features):
    overlap_map_deprecated[feature_template_map==i]=feature_overlap[i]
lops.save_as_nifti(overlap_map, feature_affine, os.path.join(os.path.dirname(filepath_dict["training_setup"]), f"overlap_{datetime.now().strftime("%Y%m%d")}.nii"))
