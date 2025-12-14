import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNEncoder(nn.Module):
    """
    CNN that reduces height but preserves width (or reduces it in known steps).
    Produces feature maps shaped [B, C, H', W'].
    """
    def __init__(self, img_height=32, out_channels=512):
        super().__init__()

        self.img_height = img_height

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),  # [B, 64, H, W]
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),  # [B, 64, H/2, W/2]

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),  # [B, 128, H/4, W/4]

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 1), (2, 1)),  # reduce height, preserve width

            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(512, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 1))   # [B, 512, H', W'] height collapsed
        )

    def forward(self, x):
        return self.cnn(x)
    
    def output_width(self, input_width):
        """Compute output sequence width after CNN given original width."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.img_height, input_width)
            out = self.cnn(dummy)  # Only pass through CNN, not full model
            out = out.squeeze(2)  # [B, C, W']
        return out.shape[-1]


class HTRModel(nn.Module):
    """
    End-to-end CRNN-style model for HTR.
    Input:  [B, 1, H, W]
    Output: logits for CTC (T, B, num_classes)
    """
    def __init__(self, num_classes, img_height=32):
        super().__init__()

        self.cnn = CNNEncoder(img_height=img_height, out_channels=512)

        # After CNN: [B, C, H', W']
        
        self.rnn_hidden = 256

        # Recurrent block 1: Dropout -> LSTM -> Dense
        self.dropout1 = nn.Dropout(0.0)
        self.lstm1 = nn.LSTM(
            input_size=512,
            hidden_size=self.rnn_hidden,
            num_layers=1,
            batch_first=False,
            bidirectional=True
        )
        self.fc1 = nn.Linear(self.rnn_hidden * 2, self.rnn_hidden * 2)

        # Recurrent block 2: Dropout -> LSTM -> Dense (logits)
        self.dropout2 = nn.Dropout(0.0)
        self.lstm2 = nn.LSTM(
            input_size=self.rnn_hidden * 2,
            hidden_size=self.rnn_hidden,
            num_layers=1,
            batch_first=False,
            bidirectional=True
        )
        self.fc2 = nn.Linear(self.rnn_hidden * 2, num_classes)  # final logits (no softmax)

        #######################################
        
        # Initialize linear and LSTM weights for stable start
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, 0.0)
        # discourage immediate blank-collapse by biasing blank logit down
        with torch.no_grad():
            if self.fc2.bias.numel() > 0:
                self.fc2.bias[0] = -4.0

        # LSTM weight init
        for name, param in self.lstm1.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
        for name, param in self.lstm2.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
        ########################################
    
    def forward(self, images):
        """
        images:  [B, 1, H, W]
        returns: logits [T, B, num_classes]
        """
        # CNN → [B, C, H', W']
        x = self.cnn(images)
    
        # Collapse height dimension by global average pooling
        x = torch.mean(x, dim=2, keepdim=False)  # [B, C, W'] - average over height
    
        # Convert to sequence format for RNN & CTC
        x = x.permute(2, 0, 1)               # [T=W', B, C]
    
        # First recurrent block
        x = self.dropout1(x)
        x, _ = self.lstm1(x)                 # [T, B, hidden*2]
        x = self.fc1(x)
        x = F.relu(x)

        # Second recurrent block
        x = self.dropout2(x)
        x, _ = self.lstm2(x)                 # [T, B, hidden*2]
        x = self.fc2(x)                      # [T, B, num_classes]
    
        return x

    
    def get_seq_len(self, widths):
        """
        widths: Tensor[B] of original image widths
        Returns: Tensor[B] of sequence lengths after CNN
        """
        return torch.tensor(
            [self.cnn.output_width(int(w)) for w in widths],
            dtype=torch.long,
            device=widths.device
        )
