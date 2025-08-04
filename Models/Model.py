import torch
import torch.nn as nn
import torchvision.models as models

class VoxelDecoder(nn.Module):
    def __init__(self, latent_dim=512, voxel_res=64):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Project to a larger base for the wider decoder
        self.fc = nn.Linear(latent_dim, 1024 * 4 * 4 * 4)

        # Increased channel counts in each layer
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose3d(1024, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(512),
            nn.ReLU(),
            nn.Dropout(p=0.4),

            nn.ConvTranspose3d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(),
            nn.Dropout(p=0.4),

            nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.ConvTranspose3d(128, 1, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 1024, 4, 4, 4) # Update the reshape view
        x = self.deconv_layers(x)
        return x

class SketchToVoxel(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()

        resnet = models.resnet34(weights='IMAGENET1K_V1') # Changed from resnet18
        
        # The rest of the code remains the same...
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.projector = nn.Linear(512, latent_dim) # ResNet-34 also outputs 512 features
        self.decoder = VoxelDecoder(latent_dim)

    def forward(self, sketch_image):
        # Pass image through the encoder
        features = self.encoder(sketch_image)
        # Flatten the features
        features = features.view(features.size(0), -1) 
        # Project to our latent space
        latent_vector = self.projector(features)
        
        # Pass the latent vector to the decoder to generate the voxel grid
        voxel_output = self.decoder(latent_vector)
        return voxel_output