import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Gated Convolution (from Dauphin et al.)
# ============================================================================
class GatedConv2d(nn.Module):
    """
    Gated convolution block: splits features in half, applies sigmoid gating.
    
    Given input with C channels:
    - First Conv2d produces 2C channels
    - Split into h1 (C channels) and h2 (C channels)
    - Apply sigmoid to h1, then element-wise multiply: output = h1 * sigmoid(h2)
    - Output has C channels
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, 
                 use_batch_norm=True, dropout_prob=0.0):
        super().__init__()
        
        # Internal conv produces 2*out_channels (for gating)
        self.conv = nn.Conv2d(
            in_channels, 
            2 * out_channels, 
            kernel_size=kernel_size, 
            padding=padding
        )
        
        self.batch_norm = nn.BatchNorm2d(2 * out_channels) if use_batch_norm else None
        self.dropout = nn.Dropout2d(dropout_prob) if dropout_prob > 0 else None
        
    def forward(self, x):
        x = self.conv(x)
        
        if self.batch_norm is not None:
            x = self.batch_norm(x)
        
        # Split into two halves along channel dimension
        h1, h2 = torch.chunk(x, 2, dim=1)
        
        # Gating: h1 * sigmoid(h2)
        x = h1 * torch.sigmoid(h2)
        
        if self.dropout is not None:
            x = self.dropout(x)
        
        return x


class RegularConv2d(nn.Module):
    """
    Regular convolution block with optional batch norm and dropout.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1,
                 use_batch_norm=True, activation='prelu', dropout_prob=0.0):
        super().__init__()
        
        self.conv = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=kernel_size, 
            padding=padding,
            stride=stride
        )
        
        self.batch_norm = nn.BatchNorm2d(out_channels) if use_batch_norm else None
        
        if activation == 'prelu':
            self.activation = nn.PReLU(out_channels)
        elif activation == 'relu':
            self.activation = nn.ReLU()
        else:
            self.activation = None
        
        self.dropout = nn.Dropout2d(dropout_prob) if dropout_prob > 0 else None
    
    def forward(self, x):
        x = self.conv(x)
        
        if self.batch_norm is not None:
            x = self.batch_norm(x)
        
        if self.activation is not None:
            x = self.activation(x)
        
        if self.dropout is not None:
            x = self.dropout(x)
        
        return x


# ============================================================================
# Gated CNN Encoder (original Flor et al. implementation with strided convolutions)
# ============================================================================
class GatedCNNEncoder(nn.Module):
    """
    Gated-CNN encoder matching original Flor et al. implementation.
    Uses strided convolutions for aggressive downsampling (W/64 total).
    Requires wide input images (1024x128) to maintain sufficient sequence length.
    
    Architecture:
    - Block 1: Conv2d(3x3, s=2x2, 16) + GatedConv2d(3x3, 16)
    - Block 2: Conv2d(3x3, 32) + GatedConv2d(3x3, 32)
    - Block 3: Conv2d(2x4, s=2x4, 40) + GatedConv2d(3x3, 40) + Dropout(0.2)
    - Block 4: Conv2d(3x3, 48) + GatedConv2d(3x3, 48) + Dropout(0.2)
    - Block 5: Conv2d(2x4, s=1x4, 56) + GatedConv2d(3x3, 56) + Dropout(0.2)
    - Block 6: Conv2d(3x3, 64) + MaxPool2d(1,2)
    """
    def __init__(self, img_height=128, activation='prelu'):
        super().__init__()
        
        self.img_height = img_height
        
        # Block 1: stride (2,2) - downsample both dimensions
        self.block1 = nn.Sequential(
            RegularConv2d(1, 16, kernel_size=3, padding=1, stride=2, activation=activation),
            GatedConv2d(16, 16, kernel_size=3, padding=1, dropout_prob=0.0)
        )
        
        # Block 2: stride (1,1) - no downsampling
        self.block2 = nn.Sequential(
            RegularConv2d(16, 32, kernel_size=3, padding=1, stride=1, activation=activation),
            GatedConv2d(32, 32, kernel_size=3, padding=1, dropout_prob=0.0)
        )
        
        # Block 3: stride (2,4) - aggressive width downsampling, dropout 0.2
        self.block3 = nn.Sequential(
            RegularConv2d(32, 40, kernel_size=(2, 4), padding=(0, 1), stride=(2, 4), activation=activation),
            GatedConv2d(40, 40, kernel_size=3, padding=1, dropout_prob=0.2)
        )
        
        # Block 4: stride (1,1), dropout 0.2
        self.block4 = nn.Sequential(
            RegularConv2d(40, 48, kernel_size=3, padding=1, stride=1, activation=activation),
            GatedConv2d(48, 48, kernel_size=3, padding=1, dropout_prob=0.2)
        )
        
        # Block 5: stride (1,2) - less aggressive width downsampling, dropout 0.2
        self.block5 = nn.Sequential(
            RegularConv2d(48, 56, kernel_size=(2, 4), padding=(0, 1), stride=(1, 2), activation=activation),
            GatedConv2d(56, 56, kernel_size=3, padding=1, dropout_prob=0.2)
        )
        
        # Block 6: final block (no MaxPool - reduces total downsampling from W/64 to W/32)
        self.block6 = nn.Sequential(
            RegularConv2d(56, 64, kernel_size=3, padding=1, stride=1, activation=activation)
        )
    
    def forward(self, x):
        """
        x: [B, 1, H, W]
        returns: [B, 64, H', W']
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        return x
    
    def output_width(self, input_width):
        """Compute output sequence width after CNN given original width."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.img_height, input_width)
            out = self.forward(dummy)
        return out.shape[-1]


# ============================================================================
# RNN Options (LSTM or GRU)
# ============================================================================
class RecurrentBlock(nn.Module):
    """
    Bidirectional RNN block (LSTM or GRU) followed by a dense layer.
    
    Args:
        rnn_type: 'lstm' or 'gru'
        input_size: size of input at each time step
        hidden_size: hidden size of RNN
        output_size: size of dense layer output
        dropout_prob: dropout probability in RNN cells
        use_batch_norm: whether to apply batch norm after dense layer
    """
    def __init__(self, rnn_type='lstm', input_size=64, hidden_size=128, 
                 output_size=128, dropout_prob=0.5, use_batch_norm=False):
        super().__init__()
        
        self.rnn_type = rnn_type.lower()
        
        # Note: RNN dropout only applies between layers; with num_layers=1, dropout is ignored.
        # Set to 0.0 to avoid PyTorch warnings.
        effective_dropout = 0.0
        
        if self.rnn_type == 'lstm':
            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=False,
                bidirectional=True,
                dropout=effective_dropout
            )
        elif self.rnn_type == 'gru':
            self.rnn = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=False,
                bidirectional=True,
                dropout=effective_dropout
            )
        else:
            raise ValueError(f"Unknown RNN type: {rnn_type}")
        
        # Dense layer after RNN
        self.dense = nn.Linear(hidden_size * 2, output_size)
        self.batch_norm = nn.BatchNorm1d(output_size) if use_batch_norm else None
    
    def forward(self, x):
        """
        x: [T, B, input_size]
        returns: [T, B, output_size]
        """
        x, _ = self.rnn(x)  # [T, B, hidden_size * 2]
        x = self.dense(x)    # [T, B, output_size]
        
        if self.batch_norm is not None:
            # Batch norm expects [B, C, ...], so permute
            B = x.shape[1]
            x_perm = x.permute(1, 2, 0)  # [B, output_size, T]
            x_perm = self.batch_norm(x_perm)
            x = x_perm.permute(2, 0, 1)  # [T, B, output_size]
        
        return x


# ============================================================================
# Full HTR Model with Gated CNN + RNN
# ============================================================================
class GatedHTRModel(nn.Module):
    """
    End-to-end Gated-CNN + RNN model for HTR (original Flor et al. implementation).
    
    Architecture:
    - CNN: 64 output channels with strided convolutions (W/64 downsampling)
    - Reshape to flatten height*channels (preserves spatial information)
    - Dropout + BGRU (128x2) -> Dense (256)
    - Dropout + BGRU (128x2) -> Dense (num_classes)
    
    Input:  [B, 1, H, W] (e.g., [B, 1, 128, 1024])
    Output: logits [T, B, num_classes]
    """
    def __init__(self, num_classes, img_height=128, rnn_type='gru', 
                 rnn_hidden=128, activation='prelu'):
        super().__init__()
        
        self.img_height = img_height
        self.cnn = GatedCNNEncoder(img_height=img_height, activation=activation)
        
        # Calculate RNN input size dynamically: height_after_cnn * channels
        # Need to run a forward pass to determine this
        with torch.no_grad():
            dummy = torch.zeros(1, 1, img_height, 1024)
            cnn_out = self.cnn(dummy)
            self.cnn_out_height = cnn_out.shape[2]
            self.cnn_out_channels = cnn_out.shape[1]
        
        rnn_input_size = self.cnn_out_height * self.cnn_out_channels  # e.g., 4 * 64 = 256
        
        # Recurrent blocks: 2x BGRU/BLSTM (128x2=256) with dense layers (256)
        # Architecture: Dropout + BGRU(128x2) -> Dense(256) -> Dropout + BGRU(128x2) -> Dense(num_classes)
        self.dropout1 = nn.Dropout(0.5)
        self.rnn_block1 = RecurrentBlock(
            rnn_type=rnn_type,
            input_size=rnn_input_size,  # height * channels after CNN
            hidden_size=rnn_hidden,     # 128 -> BGRU produces 256 (128x2)
            output_size=256,            # Dense layer outputs 256
            dropout_prob=0.5,
            use_batch_norm=False
        )
        
        self.dropout2 = nn.Dropout(0.5)
        self.rnn_block2 = RecurrentBlock(
            rnn_type=rnn_type,
            input_size=256,          # From previous dense layer
            hidden_size=rnn_hidden,  # 128 -> BGRU produces 256 (128x2)
            output_size=256,         # Dense layer outputs 256
            dropout_prob=0.5,
            use_batch_norm=False
        )
        
        # Output classifier (Dense + Softmax)
        self.fc_out = nn.Linear(256, num_classes)
        
        # Initialize weights (He uniform as per paper)
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using He initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.kaiming_uniform_(param, mode='fan_in', nonlinearity='relu')
                    elif 'bias' in name:
                        nn.init.constant_(param, 0.0)
            elif isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.kaiming_uniform_(param, mode='fan_in', nonlinearity='relu')
                    elif 'bias' in name:
                        nn.init.constant_(param, 0.0)
        
        # Bias final output logit for blank downward to discourage blank collapse
        with torch.no_grad():
            if self.fc_out.bias is not None:
                self.fc_out.bias[0] = -4.0
    
    def forward(self, images):
        """
        images: [B, 1, H, W]
        returns: logits [T, B, num_classes]
        """
        # CNN: [B, 1, H, W] -> [B, C, H', W']
        x = self.cnn(images)
        
        # Reshape: flatten height and channels [B, C, H', W'] -> [B, C*H', W']
        B, C, H, W = x.shape
        x = x.permute(0, 2, 1, 3)  # [B, H', C, W']
        x = x.reshape(B, H * C, W)  # [B, H'*C, W']
        
        # Permute to sequence format for RNN: [T=W', B, H'*C]
        x = x.permute(2, 0, 1)
        
        # Architecture: Dropout + BGRU -> Dense -> Dropout + BGRU -> Dense + Softmax
        x = self.dropout1(x)      # [T, B, H'*C]
        x = self.rnn_block1(x)    # [T, B, 256] (BGRU 128x2 -> Dense 256)
        
        x = self.dropout2(x)      # [T, B, 256]
        x = self.rnn_block2(x)    # [T, B, 256] (BGRU 128x2 -> Dense 256)
        
        # Output logits (Dense + Softmax applied in loss function)
        x = self.fc_out(x)        # [T, B, num_classes]
        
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


# ============================================================================
# For backwards compatibility, keep the original models available
# ============================================================================
class CNNEncoder(nn.Module):
    """Legacy CNN encoder (kept for backwards compatibility)."""
    def __init__(self, img_height=32, out_channels=512):
        super().__init__()
        self.img_height = img_height
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 1))
        )
    
    def forward(self, x):
        return self.cnn(x)
    
    def output_width(self, input_width):
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.img_height, input_width)
            out = self.cnn(dummy)
            out = out.squeeze(2)
        return out.shape[-1]


class HTRModel(nn.Module):
    """Legacy LSTM-based HTR model (kept for backwards compatibility)."""
    def __init__(self, num_classes, img_height=32):
        super().__init__()
        self.cnn = CNNEncoder(img_height=img_height, out_channels=512)
        self.rnn_hidden = 256
        self.dropout1 = nn.Dropout(0.0)
        self.lstm1 = nn.LSTM(
            input_size=512,
            hidden_size=self.rnn_hidden,
            num_layers=1,
            batch_first=False,
            bidirectional=True
        )
        self.fc1 = nn.Linear(self.rnn_hidden * 2, self.rnn_hidden * 2)
        self.dropout2 = nn.Dropout(0.0)
        self.lstm2 = nn.LSTM(
            input_size=self.rnn_hidden * 2,
            hidden_size=self.rnn_hidden,
            num_layers=1,
            batch_first=False,
            bidirectional=True
        )
        self.fc2 = nn.Linear(self.rnn_hidden * 2, num_classes)
        
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, 0.0)
        with torch.no_grad():
            if self.fc2.bias.numel() > 0:
                self.fc2.bias[0] = -4.0
        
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
    
    def forward(self, images):
        x = self.cnn(images)
        x = torch.mean(x, dim=2, keepdim=False)
        x = x.permute(2, 0, 1)
        x = self.dropout1(x)
        x, _ = self.lstm1(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x, _ = self.lstm2(x)
        x = self.fc2(x)
        return x
    
    def get_seq_len(self, widths):
        return torch.tensor(
            [self.cnn.output_width(int(w)) for w in widths],
            dtype=torch.long,
            device=widths.device
        )
