import numpy as np
import math
import copy

def generate_seed_points (seed_point_density, map_dimensions, jitter=0, rng:np.random.default_rng = None):

    seed_points = []
    
    seed_point_distances = 1/seed_point_density
    coord_offset = (np.asarray(map_dimensions) % seed_point_distances) / 2
    coord_offset[coord_offset==0] = seed_point_distances / 2
    for x in range (math.ceil(map_dimensions[0] * seed_point_density)):
        for y in range (math.ceil(map_dimensions[1] * seed_point_density)):
            for z in range (math.ceil(map_dimensions[2] * seed_point_density)):
                coord = coord_offset + np.asarray([x,y,z]) * seed_point_distances
                seed_points.append(coord)

    jittered_seed_points = jitter_points(seed_points, seed_point_distances * jitter / 2, rng)

    return np.asarray(jittered_seed_points)

def jitter_points(points, jitter, rng:np.random.default_rng = None):
    jittered_points = copy.deepcopy(points)
    for point in jittered_points:
        if rng == None:
            rng = np.random.default_rng()
        point += (rng.random(3) * 2 - 1) * jitter
    return jittered_points


def get_closest_seedpoints (seed_points:np.ndarray, mask:np.ndarray):
    closest_seed_points = np.zeros(mask.shape)
    iterable = np.nditer(mask, flags=['multi_index'])
    for map_val in iterable:
        if map_val != 1:
            continue

        coord = iterable.multi_index

        squared_seed_point_distances = np.sum(np.pow(seed_points - coord, 2), axis=1)
        closest_seed_points[tuple(coord)] = np.argmin(squared_seed_point_distances) + 1

    return closest_seed_points

def centroidal_parcel_generation(initial_seed_points:np.ndarray, mask:np.ndarray, max_iteratons:int = 10, size_distribution_target:float = 0.3):
    seed_points = initial_seed_points
    for i in range (max_iteratons):
        vornoi_map = get_closest_seedpoints (seed_points, mask)
        parcels = np.unique(vornoi_map)
        parcels = parcels[parcels!=0]
        parcel_sizes = np.asarray([(vornoi_map == parcel).sum() for parcel in parcels])

        size_distribution_ratio = parcel_sizes.std() / parcel_sizes.mean()
        print(f"Mean parcel size for step {i+1}: {parcel_sizes.mean()}({parcel_sizes.std()})")
        if size_distribution_ratio <= size_distribution_target:
            print("exiting because parcel size distribution is even enough")
            break

        n_parcels = len(parcels)
        seed_points = np.zeros((n_parcels, 3))
        for i in range(n_parcels):
            parcel_area = vornoi_map == parcels[i]
            parcel_coordinates = np.asarray(np.nonzero(parcel_area)).T
            centroid = np.mean(parcel_coordinates, axis=0)
            seed_points[i] = centroid
    return vornoi_map

def remove_empty_parcels (parcels:np.ndarray):
    trimmed_parcels = np.zeros(parcels.shape)
    existing_parcels = np.unique(parcels)
    existing_parcels = existing_parcels[existing_parcels > 0]

    for i, parcel in enumerate (existing_parcels):
        parcel_area = parcels == parcel
        trimmed_parcels[parcel_area] = i + 1

    return trimmed_parcels


def scramble_parcels (parcels:np.ndarray):
    scrambled_parcels = np.zeros(parcels.shape)
    existing_parcels = np.unique(parcels)
    existing_parcels = existing_parcels[existing_parcels > 0]
    n_parcels = len(existing_parcels)

    permutation = np.random.permutation(n_parcels) + 1

    for i, parcel in enumerate (existing_parcels):
        parcel_area = parcels == parcel
        scrambled_parcels[parcel_area] = permutation[i]

    return scrambled_parcels


def merge_small_parcels(parcels:np.ndarray, merge_threshold:float):
    parcel_sizes = np.asarray([(parcels == i).sum() for i in np.unique(parcels) if i > 0])
    max_parcel_size = parcel_sizes.max()
    threshhold = math.floor(max_parcel_size * merge_threshold)
    parcels_to_merge = np.flatnonzero(parcel_sizes <= threshhold)
    parcels_not_to_merge = np.flatnonzero(parcel_sizes > threshhold)

    n_parcels = int(parcels.max())
    centers_of_mass = np.zeros((n_parcels, 3))

    print(f"removing {len(parcels_to_merge)} of {n_parcels} parcels that are smaller than {threshhold} voxels")

    for i in range(n_parcels):
        coordinates = np.transpose(np.nonzero(parcels==i+1))
        centers_of_mass [i] = coordinates.mean(axis=0)

    closest_parcels = np.zeros(n_parcels)
    for i in parcels_to_merge:
        distance_vectors = centers_of_mass[parcels_not_to_merge] - centers_of_mass [i]
        distances = np.sqrt(np.pow(distance_vectors, 2).sum(axis=1))
        closest_parcels[i] = parcels_not_to_merge[np.argmin(distances)]

    merged_parcels = np.zeros(parcels.shape)
    for i, j in enumerate(closest_parcels):
        new_parcel=j
        if j == 0:
            new_parcel=i+1
        merged_parcels[parcels == i+1] = new_parcel

    return remove_empty_parcels(merged_parcels)


def get_seed_region_coverage(parcels, feature_map):
    assert(parcels.shape == feature_map.shape)
    
    n_seed_regions = np.max(parcels)
    coverage = np.zeros(n_seed_regions)

    for i in range(n_seed_regions):
        parcel_area = parcels == i + 1
        parcel_coverage = feature_map[parcel_area]
        
        parcel_area_covered = (parcel_coverage > 0).sum()
        parcel_area_size = parcel_area.sum()

        coverage[i] = parcel_area_covered/parcel_area_size

    return coverage

def get_seed_region_coverage_w_bounding_box(parcels, feature_map):
    assert(parcels.shape == feature_map.shape)

    n_seed_regions = np.max(parcels)
    coverage = np.zeros(n_seed_regions)

    lesion_space = np.argwhere(feature_map)
    bounding_box_x = slice(lesion_space[:,0].min(), lesion_space[:,0].max() + 1)
    bounding_box_y = slice(lesion_space[:,1].min(), lesion_space[:,1].max() + 1)
    bounding_box_z = slice(lesion_space[:,2].min(), lesion_space[:,2].max() + 1)

    bounding_box = (bounding_box_x, bounding_box_y, bounding_box_z)

    bounded_parcels = parcels[bounding_box]
    bounded_feature_map = feature_map[bounding_box]

    included_parcels = np.unique(bounded_parcels)

    for i in included_parcels:
        parcel_area = bounded_parcels == i
        parcel_coverage = bounded_feature_map[parcel_area]

        parcel_area_covered = (parcel_coverage > 0).sum()
        parcel_area_size = (parcels == i).sum()

        coverage[i - 1] = parcel_area_covered/parcel_area_size

    return coverage

def apply_parcel_values (values:np.ndarray, parcels:np.ndarray, included_parcels:np.ndarray|None = None):
    if included_parcels is None:
        existing_parcels = np.unique(parcels)
        included_parcels = existing_parcels[existing_parcels > 0]

    assert len(included_parcels) == len(values)

    if np.all(values >= 0):
        value_map = -np.ones(parcels.shape)
    else:
        value_map = np.zeros(parcels.shape)
    
    for parcel, value in zip(included_parcels, values):
        parcel_area = parcels == parcel
        value_map[parcel_area] = value
    return value_map

