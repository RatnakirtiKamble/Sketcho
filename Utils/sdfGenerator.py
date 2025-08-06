import trimesh
import numpy as np
import os
from tqdm import tqdm
import multiprocessing
from mesh_to_sdf import sample_sdf_near_surface 

OBJ_DIR = "./Objects"
SDF_DIR = "./SDF_Data_Final"
NUM_POINTS = 16384     

FOLDERS = [
    # 'airplane', 'bathtub', 'bed', 'bench', 'bookshelf', 'bottle', 'bowl', 'car', 'chair',
    # 'cone', 'cup', 'curtain', 'desk', 'door', 'dresser', 'flower_pot', 
    'glass_box','guitar', 'keyboard', 'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
    'person', 'piano', 'plant', 'radio', 'range_hood', 'sink', 'sofa', 'stairs',
    'stool', 'table', 'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox'
]

def process_single_file(obj_full_path):
    try:
        parts = obj_full_path.split(os.sep)
        folder, split, obj_file = parts[-3], parts[-2], parts[-1]
        output_dir = os.path.join(SDF_DIR, folder, split)
        os.makedirs(output_dir, exist_ok=True)
        output_filename = os.path.splitext(obj_file)[0] + '.npz'
        output_path = os.path.join(output_dir, output_filename)

        mesh = trimesh.load(obj_full_path, force='mesh')

        points, sdf = sample_sdf_near_surface(mesh, number_of_points=NUM_POINTS)
        
        np.savez(output_path, points=points.astype(np.float32), sdf=sdf.astype(np.float32))

        return f"Processed: {os.path.basename(obj_full_path)}"
        
    except Exception as e:
        return f"Error processing {obj_full_path}: {e}"

if __name__ == "__main__":
    all_obj_files = []
    for folder in FOLDERS:
        for split in ("train", "test"):
            input_dir = os.path.join(OBJ_DIR, folder, split)
            if os.path.exists(input_dir):
                for obj_file in os.listdir(input_dir):
                    if obj_file.endswith('.obj'):
                        all_obj_files.append(os.path.join(input_dir, obj_file))
    
    print(f"Found {len(all_obj_files)} .obj files to process using mesh-to-sdf.")
    
    with multiprocessing.Pool(processes=6) as pool:
        for result in tqdm(pool.imap_unordered(process_single_file, all_obj_files, chunksize=10), total=len(all_obj_files)):
            if "Error" in result:
                print(result)
    
    print("SDF data generation complete.")