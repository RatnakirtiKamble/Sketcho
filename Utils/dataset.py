import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

class MVDataset(Dataset):
    def __init__(self, manifest_path, sketch_transform=None):
        self.manifest = pd.read_csv(manifest_path)
        self.sketch_transform = sketch_transform
        self.views = ['front_view', 'top_view', 'side_view']

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        
        # Load all three views
        sketch_paths = [row[view] for view in self.views]
        sketches = [Image.open(p).convert('L') for p in sketch_paths]
        
        # Apply transforms to each sketch
        if self.sketch_transform:
            sketches = [self.sketch_transform(s) for s in sketches]
            
        # Load the voxel grid
        voxel_path = row['source_npy'].replace('Voxels', 'Voxels_128') # Point to new 128-res voxels
        voxel_grid = np.load(voxel_path)
        voxel_tensor = torch.from_numpy(voxel_grid).float().unsqueeze(0)

        # Return the three views and the voxel grid
        return sketches[0], sketches[1], sketches[2], voxel_tensor