import torch
import torch.nn as nn
import torchvision.models as models

class SDFDecoder(nn.Module):
    def __init__(self, latent_dim=512, point_coord_dim=3, hidden_dim=512, num_layers=8):
        super().__init__()
        self.latent_dim = latent_dim
        self.point_coord_dim = point_coord_dim
        input_dim = latent_dim + point_coord_dim

        # Define layers in blocks
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        
        # The layer where the skip connection is re-injected
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )

        self.final_layer = nn.Linear(hidden_dim, 1)

    def forward(self, decoder_input):
        # The original input is saved for the skip connection
        x_initial = decoder_input

        # Pass through the first block of layers
        x = self.block1(x_initial)

        # Create the skip connection by concatenating the original input
        x_skip = torch.cat([x, x_initial], dim=1)
        
        # Pass through the second block
        x = self.block2(x_skip)
        
        # Pass through the final layer to get the SDF value
        output = self.final_layer(x)
        return output

class SDFModel(nn.Module):
    # This class remains exactly the same as before
    def __init__(self, latent_dim=512):
        super().__init__()
        resnet = models.resnet34(weights='IMAGENET1K_V1')
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.projector = nn.Linear(512, latent_dim)
        self.decoder = SDFDecoder(latent_dim)

    def forward(self, views, points):
        latent_vectors = [self.projector(self.encoder(view).view(-1, 512)) for view in views]
        latent_stack = torch.stack(latent_vectors)
        fused_latent, _ = torch.max(latent_stack, dim=0)
        
        batch_size, num_points, _ = points.shape
        fused_latent_repeated = fused_latent.unsqueeze(1).repeat(1, num_points, 1)
        
        decoder_input = torch.cat([fused_latent_repeated, points], dim=2)
        decoder_input = decoder_input.view(batch_size * num_points, -1)
        
        predicted_sdfs = self.decoder(decoder_input)
        
        return predicted_sdfs.view(batch_size, num_points, 1)