#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
import scipy
import math
import os
import re
import nibabel as nib

from matplotlib import pyplot as plt

def check_overlap(map_a:np.ndarray, map_b:np.ndarray):
    binary_map_a = abs(np.sign(map_a.astype(float)))
    binary_map_b = abs(np.sign(map_b.astype(float)))
    overlap_map = binary_map_a * binary_map_b

    map_a_size = np.sum(binary_map_a)
    map_b_size = np.sum(binary_map_b)

    overlap_size = np.sum(overlap_map)

    return overlap_size, overlap_size/map_a_size, overlap_size/map_b_size

def load_lesion_maps(subject_ids, data_folder:str, slice_spacing:int = 5, slice_offset_from_center:int = -2):
    
    ## load files

    n_subjects = len(subject_ids)

    found_lesion_maps = []
    found_subject_ids = []

    map_affine = None
    map_dimensions = None

    for id in subject_ids:
        lesion_map, affine = _read_voi_file(id, data_folder)

        if lesion_map is None:
            print(f"No lesion map found for {id}.")
            continue

        found_lesion_maps.append(lesion_map)
        found_subject_ids.append(id)

        if map_affine is None:
            map_affine = affine
        if not np.all(affine == map_affine):
            print(f"\"{id}\" - non matching affines - got: {affine} and expected: {map_affine}")

        if map_dimensions is None:
            map_dimensions = lesion_map.shape
        if not np.all(lesion_map.shape == map_dimensions):
            print(f"\"{id}\" - non matching dimensions - got: {lesion_map.shape} and expected: {map_dimensions}")
    
    n_subjects_found = len(found_lesion_maps)

    print (f"{n_subjects_found} out of {n_subjects:d} lesion map{"s" if n_subjects > 1 else ""} loaded.")

    lesion_maps = np.asarray(found_lesion_maps)

    if slice_spacing == map_affine[2, 2]:
        return lesion_maps, map_dimensions, map_affine, found_subject_ids

    ## extract lesion information
    n_slices = math.ceil(map_dimensions[2] / slice_spacing)
    slice_dimensions = map_dimensions[:2] + (n_slices,)

    slice_lesion_maps = np.zeros((n_subjects_found,) + slice_dimensions)

    affine_z_offset = map_affine[2,3]

    slice_affine = np.copy(map_affine)
    slice_affine[2,2] = slice_spacing
    slice_affine[2,3] = affine_z_offset - (affine_z_offset - slice_offset_from_center)%slice_spacing

    center_slice = apply_inverse_affine(np.asarray([[0, 0, slice_offset_from_center]]), map_affine)[0, 2]

    lesion_layers_sub, lesion_layers = np.nonzero(lesion_maps.any(axis=(1,2)))

    for sub, layer in zip(lesion_layers_sub, lesion_layers):
        on_correct_slice = (layer - center_slice) % slice_spacing == 0
        mni_z = apply_affine(np.asarray([[0, 0, layer]]), map_affine)[0, 2]

        if not on_correct_slice:
            n_voxels = lesion_maps[sub, :, :, layer].sum()
            print(f"\"{subject_ids[sub]}\"({sub}) - {n_voxels} voxels mapped on incorrect layer {layer} (mni z: {mni_z})")
            continue

        layer_slice_space = int(apply_inverse_affine(np.asarray([[0, 0, mni_z]]), slice_affine)[0, 2])
        slice_lesion_maps[sub, :, :, layer_slice_space] = lesion_maps[sub, :, :, layer]


    return slice_lesion_maps, slice_dimensions, slice_affine, found_subject_ids

def _read_voi_file (subject_id:str, data_folder:str):
    # dataset specific subject labels: first 2 letters of last name + first 2 letters of first name + day and month of birth (4 digits) + "w" or "m" for gender
    voi_file_re = re.compile(r".*(?P<subject_id>\w{4}\d{4}(m|w)).*(?P<file_extension>\.nii(\.gz)?|\.voi)")
    file_subject_id = None
    file_extension = None

    for path, subdirs, files in os.walk(data_folder):
        for file_name in files:
            file_re_match = voi_file_re.fullmatch(file_name)
            if file_re_match is None:
                continue

            file_subject_id = file_re_match.group("subject_id")
            file_extension = file_re_match.group("file_extension")

            if file_subject_id.capitalize() != subject_id.capitalize():
                continue

            if file_extension == ".voi":

                old_file_name = file_name
                file_name = re.sub(r"\.voi", ".nii.gz", file_name)
                os.rename(os.path.join(path, old_file_name), os.path.join(path, file_name))
            
            return load_nifti (os.path.join(path, file_name))
                
    return None, None

def load_nifti (file_apth):
    nifti = nib.load(file_apth)

    affine = nifti.affine
    voxel_matrix = nifti.get_fdata()
    
    return voxel_matrix, affine

def save_as_nifti (voxel_matrix, affine, filepath):
    nifti = nib.nifti1.Nifti1Image(voxel_matrix, affine)
    
    nib.save(nifti, filepath)

def interpolate_lesion_map (lesion_map:np.ndarray, slice_gap:int = 5, slice_axis:int = 2, max_gaussian_width = 3, cutoff:float = 0.45, debug:bool=False):

    kernel_size = slice_gap * 2 - 1
    kernel_width = max_gaussian_width * 5
    if kernel_width % 2 == 0:
        kernel_width += 1
    size_tuple = [kernel_width, kernel_width, kernel_width]
    size_tuple[slice_axis] = kernel_size
    interpolation_kernel = np.zeros(tuple(size_tuple))

    for i in range(kernel_size):
 
        dist_from_center = abs(slice_gap - i - 1) / (slice_gap - 1)
        gaussian_c = dist_from_center * max_gaussian_width
        for j in range(kernel_width):
            for k in range(kernel_width):
                coordinate_tuple = [j, k]
                coordinate_tuple.insert(slice_axis, i)
                coordinate_tuple = tuple(coordinate_tuple)

                point_dist_from_slice_center = np.linalg.norm(np.asarray([slice_gap - j - 1, slice_gap - k - 1]))
                point_dist_from_slice_center = math.sqrt(((kernel_width - 1) / 2 - j) ** 2 + ((kernel_width - 1) / 2 - k) ** 2)

                if dist_from_center == 0:
                    if point_dist_from_slice_center == 0:
                        interpolation_kernel[coordinate_tuple] = 1
                    continue

                gaussian_value = math.exp(- (point_dist_from_slice_center ** 2)/ (gaussian_c ** 2) / 2) / (gaussian_c * math.sqrt(2 * math.pi)) ** 2

                interpolation_kernel[coordinate_tuple] = gaussian_value / 2
        if dist_from_center != 0:
            interpolation_kernel[:,:,i] /= interpolation_kernel[:,:,i].sum() * 2
        if debug:
            print (f"center dist: {dist_from_center}, gaussian: {gaussian_c}, sum: {interpolation_kernel[:,:,i].sum()}")
            plt.imshow(interpolation_kernel[:,:,i])
            plt.axis('off')
            plt.show()
    lesion_map_interpolated = scipy.signal.convolve(lesion_map, interpolation_kernel, mode="same")
    lesion_map_interpolated_threshholded = (lesion_map_interpolated >= cutoff).astype(float)

    return lesion_map_interpolated
    return lesion_map_interpolated_threshholded


def transform_feature_space_to_brain (feature_space_map, feature_coordinates, dimensions):
    brain_map = np.zeros(dimensions)
    for i, coordinate in enumerate (feature_coordinates):
        brain_map[tuple(coordinate)] = feature_space_map[i]
    return brain_map

def apply_affine (coordinates:np.ndarray, affine:np.ndarray):

    n_coordinates = coordinates.shape[0]
    n_dimensions = coordinates.shape[1]

    assert(affine.shape[0] == n_dimensions + 1 and affine.shape[1] == n_dimensions + 1)

    coordinates_expanded = np.append(coordinates, np.ones((n_coordinates, 1)), axis=1)
    coordinates_transformed = (affine.astype(float) @ coordinates_expanded.T).T

    return coordinates_transformed[:,:3]

def apply_inverse_affine (coordinates:np.ndarray, affine:np.ndarray):

    h = affine.shape[0] - 1
    w = affine.shape[1] - 1

    M = affine[:h, :w]
    b = affine[:h, w]

    invM = np.linalg.inv(M)
    invb = -invM.dot(b)

    inverse_affine = np.copy(affine.astype(float))
    inverse_affine[:h,:w] = invM
    inverse_affine[:h, w] = invb

    return apply_affine(coordinates, inverse_affine)
