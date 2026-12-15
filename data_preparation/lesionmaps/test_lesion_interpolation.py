import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utility_functions import settings_handler as seth
from utility_functions import UI_windows as uiiai
from utility_functions import lesion_operations as lops
import numpy as np
import pandas as pd
import pickle as pkl
import nibabel as nibs

filename = "/Users/giovanni/Data Repositories/stroke_aphasia_prediction/raw_data_sets/transformations/wima0605w.nii.gz"
lesion_map, affine = lops.load_nifti(filename)

interpolated_lesion_map = lops.interpolate_lesion_map(lesion_map, debug=True)
interpolated_lesion_map = lops.interpolate_lesion_map(lesion_map, max_gaussian_width=5, cutoff=0.45, debug=True)

lops.save_as_nifti(interpolated_lesion_map, affine, filename.replace(".nii.gz", "_interpolation.nii.gz"))

