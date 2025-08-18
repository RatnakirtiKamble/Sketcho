# infer_sdf.py
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from skimage.measure import marching_cubes
from Models.Model import SketchToSDF
import os

# -----------------------------
# Config
# -----------------------------
MODEL_PATH = "checkpoints/sdf_epoch_5.pth"  # path to your trained model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_DIM = 512
GRID_RES = 128   # resolution for mesh extraction
MAX_BATCH = 64**3  
SKETCH_PATHS = {
    "front": "./Data/Sketches/bowl/test/bowl_0065_front.png",
    "top": "./Data/Sketches/bowl/test/bowl_0065_top.png",
    "side": "./Data/Sketches/bowl/test/bowl_0065_side.png"
}
OUTPUT_MESH = "mesh_pred.obj"

# -----------------------------
# Preprocessing for sketches
# -----------------------------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

sketches = []
for sp in SKETCH_PATHS:
    img = Image.open(SKETCH_PATHS[sp]).convert('L')
    sketches.append(transform(img))
sketches = torch.stack(sketches, dim=0).unsqueeze(0)  # (1, V=3, 1, H, W)
sketches = sketches.to(DEVICE)

# -----------------------------
# Load model
# -----------------------------
model = SketchToSDF(latent_dim=512).to(DEVICE)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state'])
model.eval()

# -----------------------------
# Prepare voxel grid in [-1,1]^3
# -----------------------------
voxel_origin = torch.tensor([-1.0, -1.0, -1.0], device=DEVICE)
voxel_size = 2.0 / (GRID_RES - 1)
idx = torch.arange(GRID_RES, device=DEVICE)
X, Y, Z = torch.meshgrid(idx, idx, idx, indexing='ij')
coords = torch.stack([X, Y, Z], dim=-1).float()  # (N,N,N,3)
coords = voxel_origin + coords * voxel_size
coords = coords.view(1, -1, 3)  # (1, N^3, 3)

# -----------------------------
# Predict latent vector from sketches
# -----------------------------
with torch.no_grad():
    latent = model.encoder(sketches)  # (1, latent_dim)

# -----------------------------
# Chunked SDF evaluation
# -----------------------------
def predict_sdf_chunks(model, latent, coords, max_batch=64**3):
    N = coords.shape[1]
    sdf_vals = torch.zeros(N, 1, device=coords.device)
    head = 0
    model.eval()
    with torch.no_grad():
        while head < N:
            tail = min(head + max_batch, N)
            coords_chunk = coords[:, head:tail, :]
            sdf_chunk = model.decoder(latent, coords_chunk)  # (1, chunk, 1)
            sdf_vals[head:tail] = sdf_chunk.squeeze(0)
            head = tail
    return sdf_vals

sdf_pred = predict_sdf_chunks(model, latent, coords)
sdf_pred = sdf_pred.cpu().numpy().reshape(GRID_RES, GRID_RES, GRID_RES)

# -----------------------------
# Marching cubes
# -----------------------------
verts, faces, normals, _ = marching_cubes(sdf_pred, level=0.0, spacing=(voxel_size, voxel_size, voxel_size))
verts += np.array(voxel_origin.cpu().numpy())

# Save mesh
def save_obj(filename, vertices, faces):
    with open(filename, 'w') as f:
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for face in faces:
            # OBJ indexing starts at 1
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

save_obj(OUTPUT_MESH, verts, faces)
print(f"✅ Mesh saved to {OUTPUT_MESH}")
