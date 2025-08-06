import torch
import numpy as np
import trimesh
import cv2
from PIL import Image
from torchvision import transforms
import argparse
import os
from tqdm import tqdm

# Make sure to import your new SDFModel
from Models.Model import SDFModel 
from skimage.measure import marching_cubes

def preprocess_image(image_path, transform):
    """
    Loads a single image, converts it to a black-on-white edge map,
    and applies the necessary transforms.
    """
    try:
        pil_image = Image.open(image_path).convert('L')
    except FileNotFoundError:
        raise FileNotFoundError(f"Input sketch not found at {image_path}")

    np_image = np.array(pil_image)
    
    # Apply Canny edge detection to get black edges on a white background
    inverted_image = cv2.bitwise_not(np_image)
    edges = cv2.Canny(inverted_image, threshold1=100, threshold2=200)
    edges_on_white = cv2.bitwise_not(edges)
    
    processed_pil = Image.fromarray(edges_on_white)
    
    return transform(processed_pil)


def create_mesh_from_sdf_model(checkpoint_path, front_path, top_path, side_path, output_path, resolution=256, batch_size=4096):
    """
    Loads a trained SDFModel checkpoint and generates a 3D mesh from three input views.
    """
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")

    # 1. Load Trained Model
    model = SDFModel().to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval() # Set model to evaluation mode

    # 2. Preprocess Input Views
    # These transforms must match the validation transforms from training
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    print("Preprocessing input views...")
    try:
        front_tensor = preprocess_image(front_path, val_transforms).unsqueeze(0).to(DEVICE)
        top_tensor = preprocess_image(top_path, val_transforms).unsqueeze(0).to(DEVICE)
        side_tensor = preprocess_image(side_path, val_transforms).unsqueeze(0).to(DEVICE)
        views = (front_tensor, top_tensor, side_tensor)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # 3. Create a dense grid of points to query the model with
    print(f"Creating a {resolution}x{resolution}x{resolution} query grid...")
    grid_coords = np.meshgrid(
        np.linspace(-0.5, 0.5, resolution),
        np.linspace(-0.5, 0.5, resolution),
        np.linspace(-0.5, 0.5, resolution),
        indexing='ij'
    )
    points = torch.tensor(np.stack(grid_coords, axis=-1).reshape(-1, 3), dtype=torch.float32, device=DEVICE)

    # 4. Predict SDF values for the entire grid by processing it in batches
    print("Predicting SDF values for all grid points...")
    sdf_values = []
    with torch.no_grad():
        for points_batch in tqdm(torch.split(points, batch_size), desc="Inferencing"):
            # The model expects a batch dimension for points as well, so we add one
            predicted_sdfs_batch = model(views, points_batch.unsqueeze(0))
            sdf_values.append(predicted_sdfs_batch.squeeze(0).cpu())
    
    # Reshape the collected sdf values into a grid
    sdf_grid = torch.cat(sdf_values, dim=0).numpy().reshape(resolution, resolution, resolution)

    # 5. Run Marching Cubes to extract the mesh from the zero-level surface of the SDF grid
    print("Extracting surface using Marching Cubes...")
    try:
        vertices, faces, normals, values = marching_cubes(sdf_grid, level=0)
    except Exception as e:
        print(f"Marching Cubes failed. This can happen if the model did not learn a coherent surface. Error: {e}")
        return

    if len(vertices) == 0:
        print("Could not generate mesh because no surface was found (level=0 was not crossed).")
        return
        
    # The vertices from marching_cubes are in index coordinates [0, resolution-1].
    # We need to scale them back to the [-0.5, 0.5] space.
    vertices = (vertices / (resolution - 1)) - 0.5

    # 6. Save the final mesh
    final_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    # Ensure the output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    final_mesh.export(output_path)
    print(f"Successfully saved final high-resolution mesh to {output_path}")

if __name__ == "__main__":
    
    create_mesh_from_sdf_model("./checkpoints_sdf/model_epoch_31.pth", "sketches/cup/test/cup_0090_front.png", "sketches/cup/test/cup_0090_top.png", "sketches/cup/test/cup_0090_side.png", "./Output/cup.obj", 256)

       