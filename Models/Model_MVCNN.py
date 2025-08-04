import torch
import torch.nn as nn
import torchvision.models as models

class VoxelDecoder128(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512 * 4 * 4 * 4)

        # 5 layers to go from 4x4x4 -> 128x128x128
        self.deconv_layers = nn.Sequential(
            # 4 -> 8
            nn.ConvTranspose3d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(256), nn.ReLU(),
            # 8 -> 16
            nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128), nn.ReLU(),
            # 16 -> 32
            nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(),
            # 32 -> 64
            nn.ConvTranspose3d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(32), nn.ReLU(),
            # 64 -> 128
            nn.ConvTranspose3d(32, 1, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 512, 4, 4, 4)
        x = self.deconv_layers(x)
        return x

class MVCNN(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()
        # Use a more powerful ResNet-34 as the shared encoder
        resnet = models.resnet34(weights='IMAGENET1K_V1')
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.projector = nn.Linear(512, latent_dim)
        
        self.decoder = VoxelDecoder128(latent_dim)

    def forward(self, views):
        # `views` is a tuple of (front_view, top_view, side_view)
        # Pass each view through the SHARED encoder
        latent_vectors = [self.projector(self.encoder(view).view(-1, 512)) for view in views]
        
        # Stack the latent vectors into a single tensor for fusion
        latent_stack = torch.stack(latent_vectors)
        
        # Fuse the vectors using an element-wise max operation
        fused_latent, _ = torch.max(latent_stack, dim=0)
        
        voxel_output = self.decoder(fused_latent)
        return voxel_output