import torch
import torch.nn as nn

class DQN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            # 1° strato (Input: 1x20x10 -> Output: 32x18x8)
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1),
            nn.ReLU(),
            # 2° strato (Input: 32x18x8 -> Output: 32x16x6)
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),
            nn.ReLU(),
            # 3° strato (Input: 32x16x6 -> Output: 32x14x4)
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),
            nn.ReLU()
        )

        # Calcolo dimensione output convoluzionale
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 20, 10)
            n_size = self.conv(dummy).view(1, -1).size(1)

        self.fc = nn.Sequential(
            nn.Linear(n_size, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x.view(x.size(0), -1))