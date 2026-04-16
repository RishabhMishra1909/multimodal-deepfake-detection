import torch
import torch.nn as nn
import torchvision.models as models

class DeepfakeModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = models.resnet50(pretrained=True)
        self.cnn.fc = nn.Identity()

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=2048, nhead=4),
            num_layers=1
        )

        self.fc = nn.Sequential(
            nn.Linear(2048 * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, imgs, ffts):
        B, T, C, H, W = imgs.shape

        imgs = imgs.view(B*T, C, H, W)
        ffts = ffts.view(B*T, C, H, W)

        f1 = self.cnn(imgs)
        f2 = self.cnn(ffts)

        f1 = f1.view(B, T, -1)
        f2 = f2.view(B, T, -1)

        f1 = self.transformer(f1)
        f2 = self.transformer(f2)

        f1 = f1.mean(dim=1)
        f2 = f2.mean(dim=1)

        combined = torch.cat((f1, f2), dim=1)

        return self.fc(combined)