import os
import numpy as np
import trimesh
from tqdm import tqdm
import multiprocessing
from mesh_to_sdf import sample_sdf_near_surface, get_surface_point_cloud

# --- FOLDERS ---
FOLDERS = [
    'airplane', 'bathtub', 'bed', 'bench', 'bookshelf', 'bottle', 'bowl', 'car', 'chair',
    'cone', 'cup', 'curtain', 'desk', 'door', 'dresser', 'flower_pot',
    'glass_box','guitar', 'keyboard', 'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
    'person', 'piano', 'plant', 'radio', 'range_hood', 'sink', 'sofa', 'stairs',
    'stool', 'table', 'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox'
]

# --- CONFIG ---
OBJ_DIR = "./Data/Objects"
SDF_DIR = "./Data/SDF"
NEAR_POINTS = 8192      # near-surface samples
UNIFORM_POINTS = 8192   # uniform samples inside bounding box
OFF_POINTS = 8192       # off-surface points sampled away from mesh
TOTAL_POINTS = NEAR_POINTS + UNIFORM_POINTS + OFF_POINTS

def preprocess_mesh(mesh: trimesh.Trimesh):
    """Repair and normalize a mesh to unit sphere for stable SDF."""
    # --- 1. Basic cleaning ---
    mesh.remove_unreferenced_vertices()
    mesh.remove_duplicate_faces()
    mesh.remove_degenerate_faces()
    mesh.remove_infinite_values()

    # Try filling holes if mesh isn't watertight
    if not mesh.is_watertight:
        mesh = mesh.fill_holes()

    # --- 2. Normalize scale and position ---
    mesh.apply_translation(-mesh.centroid)  # center
    scale = 1.0 / np.max(mesh.extents)      # fit in unit cube
    mesh.apply_scale(scale)

    return mesh


def process_single_file(obj_path):
    """Worker function for multiprocessing with near + uniform + off-surface SDF sampling."""
    out_file = obj_path.replace(OBJ_DIR, SDF_DIR).replace(".obj", ".npz")

    try:
        if os.path.exists(out_file):
            return f"[SKIP] Already exists: {os.path.basename(out_file)}"

        # 1. Load the mesh
        mesh = trimesh.load(obj_path, force='mesh', process=True)
        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
            return f"[SKIP] {os.path.basename(obj_path)} is not a valid mesh."

        # 2. Preprocess mesh (repair + normalize)
        mesh = preprocess_mesh(mesh)

        # 3. Near-surface samples with normals
        near_points, near_sdf = sample_sdf_near_surface(mesh, number_of_points=NEAR_POINTS)
        
        # Compute surface normals at near-surface points
        # Find closest faces to near_points and get their normals
        from scipy.spatial import cKDTree
        face_centers = mesh.triangles_center
        face_normals = mesh.face_normals
        kdtree = cKDTree(face_centers)
        _, closest_face_indices = kdtree.query(near_points)
        near_normals = face_normals[closest_face_indices]
        
        # Ensure normals point outward (away from mesh centroid)
        to_centroid = near_points - mesh.centroid
        dot_products = np.sum(near_normals * to_centroid, axis=1, keepdims=True)
        near_normals = np.where(dot_products > 0, -near_normals, near_normals)

        # 4. Uniform samples inside bounding box
        bbox_min, bbox_max = mesh.bounds
        uniform_points = np.random.uniform(low=bbox_min, high=bbox_max, size=(UNIFORM_POINTS, 3))

        # Surface point cloud for SDF queries
        cloud = get_surface_point_cloud(
            mesh,
            surface_point_method='sample',  # better than 'scan'
            sample_count=200000,
            calculate_normals=True
        )
        uniform_sdf = cloud.get_sdf(uniform_points)

        # 5. Off-surface samples (expanded bbox)
        margin = 0.1 * np.linalg.norm(bbox_max - bbox_min)
        off_min = bbox_min - margin
        off_max = bbox_max + margin
        off_points = np.random.uniform(low=off_min, high=off_max, size=(OFF_POINTS, 3))
        off_sdf = cloud.get_sdf(off_points)

        # 6. Merge all points (not just near+uniform)
        points = np.vstack([near_points, uniform_points, off_points]).astype(np.float32)
        sdf    = np.hstack([near_sdf, uniform_sdf, off_sdf]).astype(np.float32)

        # 7. Save with normals
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        np.savez_compressed(
            out_file,
            points=points,
            sdf=sdf,
            on_xyz=near_points.astype(np.float32),
            on_sdf=near_sdf.astype(np.float32),
            on_norm=near_normals.astype(np.float32),
            off_xyz=off_points.astype(np.float32),
            off_sdf=off_sdf.astype(np.float32)
        )

        return f"[OK] {os.path.basename(obj_path)} ({len(points)} samples)"

    except Exception as e:
        return f"[ERROR] {os.path.basename(obj_path)} -> {e}"



if __name__ == "__main__":
    all_files = []
    for folder in FOLDERS:
        for split in ("train", "test"):
            input_dir = os.path.join(OBJ_DIR, folder, split)
            if not os.path.exists(input_dir): 
                continue

            for obj_file in os.listdir(input_dir):
                if obj_file.endswith(".obj"):
                    all_files.append(os.path.join(input_dir, obj_file))

    print(f"Found {len(all_files)} .obj files to process.")

    with multiprocessing.Pool(processes=max(1, multiprocessing.cpu_count() - 1)) as pool:
        for result in tqdm(pool.imap_unordered(process_single_file, all_files), total=len(all_files)):
            if "OK" not in result:  # print skips and errors
                print(result)

    print("\n✅ SDF dataset generation complete. Ready for SIREN training.")
