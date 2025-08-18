# dataset_loader.py
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image
from torchvision import transforms

class SketchSDFDataset(Dataset):
    def __init__(self, csv_file, transform=None, truncate_dist=0.1):
        """
        csv_file: path to annotations.csv
        transform: torchvision transforms applied to sketches
        truncate_dist: max |SDF| value (clamping range)
        """
        self.df = pd.read_csv(csv_file)
        self.truncate_dist = truncate_dist
        self.transform = transform or transforms.Compose([
            transforms.Grayscale(),  # ensure 1 channel
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load SDF (from new generator: separate on/off surface)
        sdf_path = row['source_sdf']
        sdf_data = np.load(sdf_path)

        on_xyz  = torch.from_numpy(sdf_data['on_xyz'].astype(np.float32))
        off_xyz = torch.from_numpy(sdf_data['off_xyz'].astype(np.float32))
        sdf_on  = torch.from_numpy(sdf_data['on_sdf'].astype(np.float32)).unsqueeze(-1)
        sdf_off = torch.from_numpy(sdf_data['off_sdf'].astype(np.float32)).unsqueeze(-1)

        # 🔧 Clamp SDF values to truncate_dist
        if self.truncate_dist is not None:
            sdf_on  = torch.clamp(sdf_on,  -self.truncate_dist, self.truncate_dist)
            sdf_off = torch.clamp(sdf_off, -self.truncate_dist, self.truncate_dist)

        # Normals: either provided or approximated
        if 'on_norm' in sdf_data:
            on_norm = torch.from_numpy(sdf_data['on_norm'].astype(np.float32))
            has_normals = True
        else:
            # If normals are not provided, we generate random ones as placeholders,
            # but mark that normals are unavailable so the loss can ignore them.
            on_norm = torch.randn_like(on_xyz)
            on_norm = on_norm / on_norm.norm(dim=-1, keepdim=True)
            has_normals = False

        # Load sketches
        sketch_paths = [row['front_view'], row['top_view'], row['side_view']]
        sketches = []
        for sp in sketch_paths:
            img = Image.open(sp).convert('L')  # grayscale
            img_tensor = self.transform(img)    # (1,H,W)
            sketches.append(img_tensor)
        sketches_tensor = torch.stack(sketches, dim=0)  # (V=3,1,H,W)

        sample = {
            'sketches': sketches_tensor,
            'sdf_on': sdf_on,
            'sdf_off': sdf_off,
            'on_xyz': on_xyz,
            'on_norm': on_norm,
            'off_xyz': off_xyz,
            'has_normals': has_normals,
            'category': row['category'],
            'split': row['split']
        }
        return sample


# Example usage / sanity check
if __name__ == "__main__":
    dataset = SketchSDFDataset("annotations.csv", truncate_dist=0.1)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    for batch in loader:
        sketches = batch['sketches']           # (B, V, 1, H, W)
        sdf_on = batch['sdf_on']               # (B, Ms, 1)
        sdf_off = batch['sdf_off']             # (B, Mo, 1)
        on_xyz = batch['on_xyz']               # (B, Ms, 3)
        on_norm = batch['on_norm']             # (B, Ms, 3)
        off_xyz = batch['off_xyz']             # (B, Mo, 3)
        print("Batch sketches shape:", sketches.shape)
        print("Batch on_xyz shape:", on_xyz.shape)
        print("Batch off_xyz shape:", off_xyz.shape)
        print("SDF range after clamp: [{:.4f}, {:.4f}]".format(
            sdf_on.min().item(), sdf_on.max().item()
        ))
        break
