# import trimesh
# import numpy as np
# import os
# from tqdm import tqdm
# import multiprocessing
# from mesh_to_sdf import sample_sdf_near_surface 

# OBJ_DIR = "./Objects"
# SDF_DIR = "./SDF_Data_Final"
# NUM_POINTS = 16384     

# FOLDERS = [
#     # 'airplane', 'bathtub', 'bed', 'bench', 'bookshelf', 'bottle', 'bowl', 'car', 'chair',
#     # 'cone', 'cup', 'curtain', 'desk', 'door', 'dresser', 'flower_pot', 
#     'glass_box','guitar', 'keyboard', 'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
#     'person', 'piano', 'plant', 'radio', 'range_hood', 'sink', 'sofa', 'stairs',
#     'stool', 'table', 'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox'
# ]

# def process_single_file(obj_full_path):
#     try:
#         parts = obj_full_path.split(os.sep)
#         folder, split, obj_file = parts[-3], parts[-2], parts[-1]
#         output_dir = os.path.join(SDF_DIR, folder, split)
#         os.makedirs(output_dir, exist_ok=True)
#         output_filename = os.path.splitext(obj_file)[0] + '.npz'
#         output_path = os.path.join(output_dir, output_filename)

#         mesh = trimesh.load(obj_full_path, force='mesh')

#         points, sdf = sample_sdf_near_surface(mesh, number_of_points=NUM_POINTS)
        
#         np.savez(output_path, points=points.astype(np.float32), sdf=sdf.astype(np.float32))

#         return f"Processed: {os.path.basename(obj_full_path)}"
        
#     except Exception as e:
#         return f"Error processing {obj_full_path}: {e}"

# if __name__ == "__main__":
#     all_obj_files = []
#     for folder in FOLDERS:
#         for split in ("train", "test"):
#             input_dir = os.path.join(OBJ_DIR, folder, split)
#             if os.path.exists(input_dir):
#                 for obj_file in os.listdir(input_dir):
#                     if obj_file.endswith('.obj'):
#                         all_obj_files.append(os.path.join(input_dir, obj_file))
    
#     print(f"Found {len(all_obj_files)} .obj files to process using mesh-to-sdf.")
    
#     with multiprocessing.Pool(processes=6) as pool:
#         for result in tqdm(pool.imap_unordered(process_single_file, all_obj_files, chunksize=10), total=len(all_obj_files)):
#             if "Error" in result:
#                 print(result)
    
#     print("SDF data generation complete.")


import os
import numpy as np
import trimesh
from tqdm import tqdm
import multiprocessing

# Optional: faster, higher-quality SDF sampling if you have mesh_to_sdf
try:
    from mesh_to_sdf import mesh_to_sdf
    HAS_M2S = True
except Exception:
    HAS_M2S = False

OBJ_DIR = "./Datasets/Objects"
SDF_DIR = "./Datasets/SDF_Data"
FOLDERS = [
    #'airplane', 'bathtub', 'bed', 
    'bench', 
    #'bookshelf',
    # 'bottle', 'bowl', 'car', 'chair', 'cone',
    # 'cup', 'curtain', 'desk', 'door', 'dresser',
    # 'flower_pot', 'glass_box', 'guitar', 'keyboard',
    # 'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
    # 'person', 'piano', 'plant', 'radio', 'range_hood',
    # 'sink', 'sofa', 'stairs', 'stool', 'table',
    # 'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox'
]
# =====================================================
# Sampling + SDF calculation
# =====================================================
def compute_signed_distances(mesh, points):
    if HAS_M2S:
        return mesh_to_sdf(mesh, points, sign_method='normal')
    else:
        closest_points, distances, triangle_id = trimesh.proximity.closest_point(mesh, points)
        inside = mesh.contains(points)
        sdf_vals = distances
        sdf_vals[inside] *= -1.0
        return sdf_vals

def sample_points_for_mesh(mesh, N_near=120000, N_uniform=40000, surface_sigma=0.005):
    bbox_min = mesh.bounds[0]
    bbox_max = mesh.bounds[1]
    center = (bbox_min + bbox_max) / 2.0
    scale = np.max(bbox_max - bbox_min) / 2.0
    verts = (mesh.vertices - center) / scale
    mesh_scaled = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)

    face_points, face_idx = trimesh.sample.sample_surface(mesh_scaled, N_near)
    jitter = np.random.normal(scale=surface_sigma, size=face_points.shape)
    near_points = face_points + jitter

    pad = 0.1
    low, high = -1.0 - pad, 1.0 + pad
    uniform_points = np.random.uniform(low=low, high=high, size=(N_uniform, 3))

    all_points = np.vstack([near_points, uniform_points])
    sdfs = compute_signed_distances(mesh_scaled, all_points)

    face_normals = mesh_scaled.face_normals[face_idx]
    normals = face_normals

    meta = dict(center=center, scale=scale)
    return all_points, sdfs, normals, meta
 
# =====================================================
# Processing wrapper for multiprocessing
# =====================================================
def process_single_file(obj_full_path):
    try:
        parts = obj_full_path.split(os.sep)
        folder, split, obj_file = parts[-3], parts[-2], parts[-1]
        output_dir = os.path.join(SDF_DIR, folder, split)
        os.makedirs(output_dir, exist_ok=True)
        output_filename = os.path.splitext(obj_file)[0] + '.npz'
        output_path = os.path.join(output_dir, output_filename)

        mesh = trimesh.load(obj_full_path, process=True)
        if not isinstance(mesh, trimesh.Trimesh):
            mesh = mesh.dump().sum()

        points, sdfs, normals, meta = sample_points_for_mesh(
            mesh,
            N_near=120000,
            N_uniform=40000,
            surface_sigma=0.004
        )

        np.savez_compressed(output_path,
                            points=points.astype(np.float32),
                            sdf=sdfs.astype(np.float32),
                            normals=normals.astype(np.float32),
                            center=meta['center'].astype(np.float32),
                            scale=np.float32(meta['scale']))

        return f"Processed: {os.path.basename(obj_full_path)}"

    except Exception as e:
        return f"Error processing {obj_full_path}: {e}"

# =====================================================
# Main execution
# =====================================================
if __name__ == "__main__":
    all_obj_files = []
    for folder in FOLDERS:
        for split in ("train", "test"):
            input_dir = os.path.join(OBJ_DIR, folder, split)
            if os.path.exists(input_dir):
                for obj_file in os.listdir(input_dir):
                    if obj_file.endswith('.obj'):
                        all_obj_files.append(os.path.join(input_dir, obj_file))

    print(f"Found {len(all_obj_files)} .obj files to process using high-quality SDF sampling.")

    with multiprocessing.Pool(processes=6) as pool:
        for result in tqdm(pool.imap_unordered(process_single_file, all_obj_files, chunksize=10),
                           total=len(all_obj_files)):
            if "Error" in result:
                print(result)

    print("SDF data generation complete.")
