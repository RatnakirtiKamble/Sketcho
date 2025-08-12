import torch
import numpy as np
import trimesh
from PIL import Image
import torchvision.transforms as T
import argparse
import os
from tqdm import tqdm
from skimage.measure import marching_cubes

# Make sure to import your final model class
from Models.Model import MVC_SIREN

def generate_mesh(checkpoint_path, front_view_path, top_view_path, side_view_path, output_path, resolution=256, batch_size=4096):
    """
    Loads a trained MVC_SIREN model and generates a high-resolution mesh.
    """
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    # 1. Load Model
    print(f"Loading checkpoint from: {checkpoint_path}")
    # Initialize your model with the same parameters as during training
    model = MVC_SIREN(img_channels=1, latent_dim=256, siren_hidden=256).to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    # 2. Preprocess Input Images
    # This transform must exactly match the one in your SDFSketchDataset
    transform = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,)) # Make sure to include normalization if you used it in training
    ])
    
    print("Preprocessing input views...")
    try:
        front_img = transform(Image.open(front_view_path).convert("RGB"))
        top_img = transform(Image.open(top_view_path).convert("RGB"))
        side_img = transform(Image.open(side_view_path).convert("RGB"))
    except FileNotFoundError as e:
        print(f"Error: Could not find an input image. {e}")
        return

    # Stack the views into a single tensor with a batch dimension
    # The final shape should be (B, V, C, H, W) -> (1, 3, 1, 224, 224)
    views = torch.stack([front_img, top_img, side_img], dim=0).unsqueeze(0).to(DEVICE)

    # 3. Create a dense grid of points to query the model
    print(f"Creating a {resolution}x{resolution}x{resolution} query grid...")
    grid_coords = np.meshgrid(
        np.linspace(-0.5, 0.5, resolution),
        np.linspace(-0.5, 0.5, resolution),
        np.linspace(-0.5, 0.5, resolution),
        indexing='ij'
    )
    points = torch.tensor(np.stack(grid_coords, axis=-1).reshape(-1, 3), dtype=torch.float32, device=DEVICE)

    # 4. Predict SDF values for the entire grid in batches
    print("Predicting SDF values...")
    sdf_values = []
    with torch.no_grad():
        # Add a batch dimension to the points for the model
        points_batched = points.unsqueeze(0)
        
        for points_chunk in tqdm(torch.split(points_batched, batch_size, dim=1), desc="Inferencing"):
            # The model expects query points of shape (B, N, 3)
            predicted_sdfs_chunk = model(views, points_chunk)
            sdf_values.append(predicted_sdfs_chunk.squeeze(0).cpu())
    
    # Reshape the collected sdf values into a grid
    sdf_grid = torch.cat(sdf_values, dim=0).numpy().reshape(resolution, resolution, resolution)

    # 5. Run Marching Cubes to extract the mesh
    print("Extracting surface using Marching Cubes...")
    try:
        vertices, faces, normals, values = marching_cubes(sdf_grid, level=0)
    except Exception as e:
        print(f"Marching Cubes failed. The learned SDF field may not contain a zero-crossing. Error: {e}")
        return

    if len(vertices) == 0:
        print("Could not generate mesh because no surface was found.")
        return
        
    # Scale vertices from grid coordinates back to the [-0.5, 0.5] space
    vertices = (vertices / (resolution - 1)) - 0.5

    # 6. Save the final mesh
    final_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    final_mesh.export(output_path)
    print(f"Successfully saved final high-resolution mesh to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a high-res 3D model from three views using a trained MVC_SIREN model.")
    parser.add_argument("checkpoint", type=str, help="Path to the trained model checkpoint (.pth file).")
    parser.add_argument("front_view", type=str, help="Path to the front view image.")
    parser.add_argument("top_view", type=str, help="Path to the top view image.")
    parser.add_argument("side_view", type=str, help="Path to the side view image.")
    parser.add_argument("output", type=str, help="Path to save the output .obj file.")
    parser.add_argument("--resolution", type=int, default=128, help="Grid resolution for the final mesh extraction. Higher is more detailed but more memory-intensive.")
    args = parser.parse_args()
    
    generate_mesh(args.checkpoint, args.front_view, args.top_view, args.side_view, args.output)
