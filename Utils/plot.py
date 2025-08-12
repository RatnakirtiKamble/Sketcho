import torch
import matplotlib.pyplot as plt
import os
import glob
import argparse
from tqdm import tqdm
import numpy as np

def plot_loss_curve(checkpoint_dir, output_file='loss_curve.png'):
    """
    Finds all checkpoints in a directory, extracts training and validation losses,
    and plots them against the epoch number.
    """
    print(f"Searching for checkpoints in: {checkpoint_dir}")
    checkpoint_paths = sorted(glob.glob(os.path.join(checkpoint_dir, "*.pth")))

    if not checkpoint_paths:
        print("Error: No checkpoint files found in the specified directory.")
        return

    # Use a dictionary to store data to handle potentially unsorted/missing checkpoints
    loss_data = {}

    for path in tqdm(checkpoint_paths, desc="Loading checkpoints"):
        try:
            # Load checkpoint on CPU to avoid using GPU memory for this task
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            
            # Check if the necessary keys exist
            if 'epoch' in checkpoint and 'train_loss' in checkpoint and 'val_loss' in checkpoint:
                epoch = checkpoint['epoch']
                train_loss = checkpoint['train_loss']
                val_loss = checkpoint['val_loss']
                loss_data[epoch] = {'train': train_loss, 'val': val_loss}
            else:
                print(f"Warning: Skipping {os.path.basename(path)} as it's missing required keys (epoch, loss, val_loss).")
        except Exception as e:
            print(f"Warning: Could not load or parse {os.path.basename(path)}. Error: {e}")

    if not loss_data:
        print("Error: No valid data could be extracted from checkpoints.")
        return

    # Sort the data by epoch number
    sorted_epochs = sorted(loss_data.keys())
    train_losses = [loss_data[epoch]['train'] for epoch in sorted_epochs]
    val_losses = [loss_data[epoch]['val'] for epoch in sorted_epochs]

    # --- Plotting ---
    print("Generating plot...")
    plt.figure(figsize=(12, 8))
    
    plt.plot(sorted_epochs, train_losses, 'b-o', label='Training Loss')
    plt.plot(sorted_epochs, val_losses, 'r-o', label='Validation Loss')
    
    # Find the best epoch and highlight it
    best_epoch_index = np.argmin(val_losses)
    best_epoch = sorted_epochs[best_epoch_index]
    best_val_loss = val_losses[best_epoch_index]
    plt.axvline(x=best_epoch, color='g', linestyle='--', label=f'Best Model (Epoch {best_epoch})')
    plt.scatter(best_epoch, best_val_loss, s=150, c='g', marker='*', zorder=5)

    plt.title('Training and Validation Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (L1)')
    plt.legend()
    plt.grid(True)
    
    # Save the plot to a file
    plt.savefig(output_file)
    print(f"Plot saved successfully to {output_file}")
    
    # Optionally, display the plot in a window
    # plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training and validation loss from model checkpoints.")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints_stage1", help="Directory containing the .pth checkpoint files.")
    parser.add_argument("--output", type=str, default="loss_curve.png", help="Path to save the output plot image.")
    args = parser.parse_args()
    
    plot_loss_curve(args.checkpoint_dir, args.output)