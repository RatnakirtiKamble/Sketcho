import os
import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

class SDFSketchDataset(Dataset):
    def __init__(self, annotations_file, num_points_per_obj=16000,
                 img_size=224, in_channels=1):
        super().__init__()
        self.num_points = num_points_per_obj
        self.img_size = img_size
        self.in_channels = in_channels
        
        # Read CSV annotations
        self.items = []
        with open(annotations_file, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.items.append({
                    "sdf_path": row["source_sdf"],
                    "front": row["front_view"],
                    "top": row["top_view"],
                    "side": row["side_view"],
                    "category": row["category"],
                    "split": row["split"],
                    "name": os.path.splitext(os.path.basename(row["source_sdf"]))[0]
                })
        
        # Image transform
        tlist = []
        if in_channels == 1:
            tlist.append(T.Grayscale(num_output_channels=1))
        tlist += [
            T.Resize((img_size, img_size)), 
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,))]
        self.transform = T.Compose(tlist)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        
        # Load SDF points
        sdf_data = np.load(item["sdf_path"])
        points = sdf_data["points"]  # (M, 3)
        sdf = sdf_data["sdf"]        # (M,)

        # Randomly sample points
        M = points.shape[0]
        if self.num_points < M:
            ids = np.random.choice(M, self.num_points, replace=False)
        else:
            ids = np.random.choice(M, self.num_points, replace=True)
        pts = points[ids].astype(np.float32)
        sdfs = sdf[ids].astype(np.float32)

        # Load sketches (front, top, side)
        views = []
        for img_path in [item["front"], item["top"], item["side"]]:
            if os.path.exists(img_path):
                if self.in_channels == 1:
                    img = Image.open(img_path).convert("L")  # keep single-channel
                else:
                    img = Image.open(img_path).convert("RGB")

            else:
                img = Image.new("RGB", (self.img_size, self.img_size), (255, 255, 255))
            img = self.transform(img)
            views.append(img)
        views = torch.stack(views, dim=0)  # (3, C, H, W)

        return {
            "points": torch.from_numpy(pts),  # (N,3)
            "sdf": torch.from_numpy(sdfs),    # (N,)
            "views": views,                   # (3, C, H, W)
            "category": item["category"],
            "split": item["split"],
            "name": item["name"]
        }
