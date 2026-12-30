# model1.py  (PyTorch)
import torch
import torch.nn as nn

def _same_padding(kernel_size: int, dilation: int = 1) -> int:
    # replicate Keras padding='same' for 1D conv
    return dilation * (kernel_size - 1) // 2

class Model1(nn.Module):
    """
    Expects input shaped (B, T, F)  where:
      T = num_frames, F = num_features
    Internally we do Conv1d over time, treating features as channels (B, F, T).
    """
    def __init__(self, num_classes: int, num_frames: int = 32, dropout_rate: float = 0.3):
        super().__init__()
        k = 5

        self.num_frames = num_frames
        
        # Block 1
        self.conv1 = nn.LazyConv1d(out_channels=75,
                               kernel_size=k, padding=_same_padding(k, 1), dilation=1, bias=True)
        self.bn1   = nn.BatchNorm1d(75)
        self.drop1 = nn.Dropout(dropout_rate)

        # Block 2 (dilation 2)
        self.conv2 = nn.Conv1d(75, 150, kernel_size=k, padding=_same_padding(k, 2), dilation=2, bias=True)
        self.bn2   = nn.BatchNorm1d(150)
        self.drop2 = nn.Dropout(dropout_rate)

        # Block 3 (dilation 4)
        self.conv3 = nn.Conv1d(150, 300, kernel_size=k, padding=_same_padding(k, 4), dilation=4, bias=True)
        self.bn3   = nn.BatchNorm1d(300)
        self.drop3 = nn.Dropout(dropout_rate)

        # GlobalAveragePooling1D over time (T)
        self.gap   = nn.AdaptiveAvgPool1d(output_size=1)

        # Classification head
        self.fc    = nn.Linear(300, num_classes)

        self.act   = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: (B, T, F) -> (B, F, T) for Conv1d over time
        x = x.transpose(1, 2)

        x = self.drop1(self.act(self.bn1(self.conv1(x))))
        x = self.drop2(self.act(self.bn2(self.conv2(x))))
        x = self.drop3(self.act(self.bn3(self.conv3(x))))

        x = self.gap(x).squeeze(-1)   # (B, 300)
        logits = self.fc(x)           # (B, num_classes)  (raw logits; use CrossEntropyLoss)
        return logits

def getModel(num_classes, num_frames: int = 128, batch_size: int = 1000, dropout_rate: float = 0.3):
    """
    Mirrors your Keras getModel: returns (model, num_frames, num_features, batch_size).
    """
    model = Model1(num_classes=num_classes, num_frames=num_frames, dropout_rate=dropout_rate)

    # Optional (nice defaults for speed if shapes are stable)
    torch.backends.cudnn.benchmark = True

    return model, num_frames, batch_size
