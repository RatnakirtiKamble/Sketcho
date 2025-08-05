import matplotlib.pyplot as plt
from torchvision import transforms

# Make sure to use the correct path to your new dataset class
from Models.Dataset import MVDataset 

if __name__ == "__main__":
    # Define the same ToTensor transform used in training to convert PIL to Tensor
    image_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # Instantiate the dataset
    # Make sure the manifest points to a file with at least one entry
    dataset = MVDataset(
        manifest_path='./Annotations/sketchToVoxel.csv', 
        sketch_transform=image_transforms
    )
    
    print(f"Dataset loaded with {len(dataset)} items.")

    # --- Get one sample to visualize ---
    # The dataset returns (front, top, side, voxels)
    front_view_tensor, top_view_tensor, side_view_tensor, _ = dataset[0] # Get the first item

    # Convert tensors back to images for plotting
    # Squeeze() removes the channel dimension (1, H, W) -> (H, W)
    front_img = front_view_tensor.squeeze()
    top_img = top_view_tensor.squeeze()
    side_img = side_view_tensor.squeeze()

    # --- Plot the results ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(front_img, cmap='gray')
    axes[0].set_title("Front View Outline")
    axes[0].axis('off')

    axes[1].imshow(top_img, cmap='gray')
    axes[1].set_title("Top View Outline")
    axes[1].axis('off')

    axes[2].imshow(side_img, cmap='gray')
    axes[2].set_title("Side View Outline")
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()