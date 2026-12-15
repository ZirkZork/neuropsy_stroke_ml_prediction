import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utility_functions import settings_handler as seth
from utility_functions import UI_windows as uiiai
from utility_functions import lesion_operations as lops
import numpy as np
import re
import pandas as pd
import pickle as pkl
import nibabel as nibs
from tkinter.filedialog import askdirectory

lesion_map_folder = askdirectory()
interpolations_folder = lesion_map_folder.replace(os.path.basename(lesion_map_folder), "lesion_map_interpolations")

if(not os.path.isdir(interpolations_folder)):
     os.mkdir(interpolations_folder)

voi_file_re = re.compile(r".*(?P<subject_id>\w{4}\d{4}(m|w)).*(?P<file_extension>\.nii(\.gz)?|\.voi)")

for path, subdirs, files in os.walk(lesion_map_folder):
        for file_name in files:
            file_re_match = voi_file_re.fullmatch(file_name)
            if file_re_match is None:
                continue

            file_subject_id = file_re_match.group("subject_id")
            file_extension = file_re_match.group("file_extension")

            if not file_subject_id:
                continue
            
            lesion_map, affine = lops.load_nifti (os.path.join(path, file_name))

            interpolated_lesion_map = lops.interpolate_lesion_map(lesion_map, max_gaussian_width=5, cutoff=0.45)

            lops.save_as_nifti(interpolated_lesion_map, affine, os.path.join(interpolations_folder, file_name.replace(file_extension, "_interpolation" + file_extension)))

