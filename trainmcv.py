import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import pandas as pd
from torchvision import transforms

# Import new Dataset and Model
from Utils.dataset_mv import MVDataset
from Models.Model_MVCNN import MVCNN

if __name__ == "__main__":
    # --- Configuration ---
    MANIFEST_PATH = './Annotations/sketchToVoxel.csv'
    LEARNING_RATE = 0.0001 # Start with a lower LR for a bigger model
    BATCH_SIZE = 8        # Reduce batch size due to 8x memory increase
    EPOCHS = 100
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    CHECKPOINT_DIR = "./checkpoints_mvcnn"

    print(f"Using device: {DEVICE}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # --- Data Loading ---
    # Using the same transforms as before
    image_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), fill=0),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # Splitting manifest
    full_dataset = pd.read_csv(MANIFEST_PATH)
    train_manifest = full_dataset[full_dataset['split'] == 'train']
    test_manifest = full_dataset[full_dataset['split'] == 'test']
    train_manifest.to_csv('train_manifest.csv', index=False)
    test_manifest.to_csv('test_manifest.csv', index=False)

    # Use the new MVDataset
    train_dataset = MVDataset(manifest_path='train_manifest.csv', sketch_transform=image_transforms)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_dataset = MVDataset(manifest_path='test_manifest.csv', sketch_transform=val_transforms)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # --- Model, Loss, and Optimizer ---
    # Use the new MVCNN model
    model = MVCNN().to(DEVICE)

    # --- Weighted Loss Function ---
    # This is an estimated weight. A more precise way is to calculate the exact ratio
    # of zeros to ones in your dataset. A ratio of 100:1 is a reasonable start.
    pos_weight = torch.tensor([100.0]).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    # --- Training Loop ---
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for front_v, top_v, side_v, voxels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            # Move all data to device
            views = [v.to(DEVICE) for v in (front_v, top_v, side_v)]
            voxels = voxels.to(DEVICE)
            
            optimizer.zero_grad()
            # Pass the tuple of views to the model
            outputs = model(views)
            loss = criterion(outputs, voxels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        avg_train_loss = running_loss / len(train_loader)
        
        # Validation loop here... (same logic as before, just with the new data format)
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for front_v, top_v, side_v, voxels in tqdm(test_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                views = [v.to(DEVICE) for v in (front_v, top_v, side_v)]
                voxels = voxels.to(DEVICE)
                outputs = model(views)
                loss = criterion(outputs, voxels)
                running_val_loss += loss.item()
        avg_val_loss = running_val_loss / len(test_loader)
        
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"model_epoch_{epoch+1}.pth")
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_train_loss,
            'val_loss': avg_val_loss
        }, checkpoint_path)
        print(f"Checkpoint saved.")

    print("Finished Training")