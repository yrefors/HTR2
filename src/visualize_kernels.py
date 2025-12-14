"""
Visualize learned convolutional kernel weights from a trained HTR model.
Shows what features the filters have learned to detect.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse

from model import GatedHTRModel, HTRModel
from data_wrapper import CHARACTERS
from checkpoint import load_model_only


def visualize_conv_kernels(model, layer_name, max_filters=16):
    """
    Visualize convolutional kernels from a specific layer.
    
    Args:
        model: Trained model
        layer_name: Name of the layer (e.g., 'cnn.block1.0.conv')
        max_filters: Maximum number of filters to display
    """
    # Get the layer
    layer = None
    for name, module in model.named_modules():
        if name == layer_name:
            layer = module
            break
    
    if layer is None:
        print(f"Layer {layer_name} not found!")
        return
    
    # Get weights
    if not hasattr(layer, 'weight'):
        print(f"Layer {layer_name} has no weights!")
        return
    
    weights = layer.weight.data.cpu().numpy()  # [out_channels, in_channels, H, W]
    
    out_channels, in_channels, kh, kw = weights.shape
    print(f"\n{layer_name}:")
    print(f"  Shape: {weights.shape}")
    print(f"  Out channels: {out_channels}, In channels: {in_channels}")
    print(f"  Kernel size: {kh}×{kw}")
    
    # Visualize filters
    num_filters = min(out_channels, max_filters)
    
    # For multi-channel input, show the first input channel
    # (or combine across input channels)
    if in_channels == 1:
        # Simple case: grayscale input
        kernels_to_show = weights[:num_filters, 0, :, :]
    else:
        # Multiple input channels: show magnitude across channels
        kernels_to_show = np.linalg.norm(weights[:num_filters], axis=1)
    
    # Create grid
    cols = min(8, num_filters)
    rows = (num_filters + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
    fig.suptitle(f"{layer_name} - {num_filters}/{out_channels} filters", fontsize=12, fontweight='bold')
    
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_filters):
        row, col = idx // cols, idx % cols
        ax = axes[row, col]
        
        kernel = kernels_to_show[idx]
        
        # Normalize for visualization
        vmin, vmax = kernel.min(), kernel.max()
        if vmax - vmin > 1e-5:  # Avoid division by zero
            kernel_norm = (kernel - vmin) / (vmax - vmin)
        else:
            kernel_norm = kernel
        
        ax.imshow(kernel_norm, cmap='viridis', interpolation='nearest')
        ax.set_title(f'F{idx}', fontsize=8)
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(num_filters, rows * cols):
        row, col = idx // cols, idx % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.draw()
    plt.pause(0.001)


def visualize_all_conv_kernels(model):
    """
    Visualize kernels from all convolutional layers in the model.
    """
    print("\n" + "="*60)
    print("CONVOLUTIONAL KERNEL VISUALIZATION")
    print("="*60)
    
    # Find all Conv2d layers
    conv_layers = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            conv_layers.append(name)
    
    print(f"\nFound {len(conv_layers)} Conv2d layers:")
    for name in conv_layers:
        print(f"  {name}")
    
    # Visualize each convolutional layer
    for layer_name in conv_layers:
        visualize_conv_kernels(model, layer_name, max_filters=16)
    
    print("\n" + "="*60)
    print("All kernel visualizations complete.")
    print("Close all matplotlib windows or press Ctrl+C to exit.")
    print("="*60)
    plt.show(block=True)


def visualize_specific_blocks(model, blocks=[1, 2, 3, 4, 5, 6]):
    """
    Visualize kernels from specific CNN blocks.
    Each block has a regular conv and a gated conv.
    """
    print("\n" + "="*60)
    print(f"CNN BLOCK KERNELS (Blocks {blocks})")
    print("="*60)
    
    for block_num in blocks:
        # Regular conv is typically first layer in each block
        layer_name = f'cnn.block{block_num}.0.conv'
        
        # Check if this layer exists
        layer_exists = False
        for name, module in model.named_modules():
            if name == layer_name:
                layer_exists = True
                break
        
        if layer_exists:
            visualize_conv_kernels(model, layer_name, max_filters=16)
        else:
            print(f"\nBlock {block_num}: Layer {layer_name} not found")
    
    print("\n" + "="*60)
    print("All kernel visualizations complete.")
    print("Close all matplotlib windows or press Ctrl+C to exit.")
    print("="*60)
    plt.show(block=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize HTR model learned kernels")
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--model_type', type=str, default='gated_lstm',
                       choices=['gated_lstm', 'gated_gru', 'legacy_lstm'],
                       help='Model architecture')
    parser.add_argument('--img_height', type=int, default=32,
                       help='Image height for model')
    parser.add_argument('--rnn_hidden', type=int, default=128,
                       help='RNN hidden size')
    parser.add_argument('--mode', type=str, default='blocks',
                       choices=['all', 'blocks'],
                       help='Visualization mode: "all" for all conv layers, "blocks" for just main blocks')
    
    args = parser.parse_args()
    
    # Create model
    num_classes = len(CHARACTERS) + 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if args.model_type == 'gated_lstm':
        model = GatedHTRModel(num_classes=num_classes, img_height=args.img_height,
                             rnn_type='lstm', rnn_hidden=args.rnn_hidden).to(device)
    elif args.model_type == 'gated_gru':
        model = GatedHTRModel(num_classes=num_classes, img_height=args.img_height,
                             rnn_type='gru', rnn_hidden=args.rnn_hidden).to(device)
    elif args.model_type == 'legacy_lstm':
        model = HTRModel(num_classes=num_classes, img_height=args.img_height).to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    load_model_only(model, args.checkpoint)
    print("Checkpoint loaded successfully!")
    
    model.eval()
    
    # Visualize kernels
    if args.mode == 'all':
        visualize_all_conv_kernels(model)
    else:
        visualize_specific_blocks(model, blocks=[1, 2, 3, 4, 5, 6])
