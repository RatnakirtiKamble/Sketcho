import torch
import kaolin as kal
import os
from tqdm import tqdm
import numpy as np

# --- Configuration ---
OBJ_DIR = "./Objects"
VOXEL_DIR = "./Voxels_128_GPU" # Use a new directory
RESOLUTION = 128
FOLDERS = [ # Add all your folders here
    'airplane', 'bathtub', 'bed', 'bench', 'bookshelf', 'bottle', 'bowl', 'car', 'chair',
    'cone', 'cup', 'curtain', 'desk', 'door', 'dresser', 'flower_pot', 'glass_box',
    'guitar', 'keyboard', 'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
    'person', 'piano', 'plant', 'radio', 'range_hood', 'sink', 'sofa', 'stairs',
    'stool', 'table', 'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox'
]

# --- Main Logic ---
if __name__ == "__main__":
    # 1. Collect a list of all .obj files to process
    all_obj_files = []
    for folder in FOLDERS:
        for split in ("train", "test"):
            input_dir = os.path.join(OBJ_DIR, folder, split)
            if os.path.exists(input_dir):
                for obj_file in os.listdir(input_dir):
                    if obj_file.endswith('.obj'):
                        all_obj_files.append(os.path.join(input_dir, obj_file))

    print(f"Found {len(all_obj_files)} .obj files to process using GPU (Kaolin).")
    os.makedirs(VOXEL_DIR, exist_ok=True)
    
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 2. Process each file serially, but with fast GPU voxelization
    for obj_full_path in tqdm(all_obj_files, desc="Voxelizing on GPU"):
        try:
            # Load mesh using Kaolin
            mesh = kal.io.obj.import_mesh(obj_full_path)
            
            # Normalize vertices to [-1, 1] range, which Kaolin expects
            vertices = mesh.vertices.to(DEVICE)
            faces = mesh.faces.to(DEVICE)
            
            # Center and scale the mesh
            verts_centered = vertices - vertices.mean(dim=0, keepdim=True)
            verts_scaled = verts_centered / torch.max(torch.abs(verts_centered))
            
            # Voxelize using Kaolin's fast GPU operation
            voxels = kal.ops.conversions.voxelize_trimesh(
                verts_scaled.unsqueeze(0), 
                faces, 
                RESOLUTION
            ).squeeze(0)

            # Convert back to a NumPy array for saving
            voxel_grid_np = voxels.cpu().numpy().astype(np.uint8)
            
            # Determine output path
            parts = obj_full_path.split(os.sep)
            folder, split, obj_file = parts[-3], parts[-2], parts[-1]
            output_dir = os.path.join(VOXEL_DIR, folder, split)
            os.makedirs(output_dir, exist_ok=True)
            output_filename = os.path.splitext(obj_file)[0] + '.npy'
            output_path = os.path.join(output_dir, output_filename)
            
            np.save(output_path, voxel_grid_np)
            
        except Exception as e:
            print(f"Error processing {obj_full_path}: {e}")
            
    print("GPU Voxelization complete.")