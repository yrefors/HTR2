"""
Visualize intermediate feature representations in the HTR model pipeline.
Shows how the image is transformed through different layers.
"""

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from datasets import load_dataset
import argparse

from model import GatedHTRModel, HTRModel
from data_wrapper import CHARACTERS, HTRDataset
from preprocessing import preprocess_image
from checkpoint import load_model_only


class FeatureExtractor:
    """Extract and store intermediate activations from model layers."""
    
    def __init__(self, model):
        self.model = model
        self.activations = {}
        self.hooks = []
    
    def register_hooks(self, layer_names=None):
        """
        Register forward hooks to capture activations.
        
        Args:
            layer_names: List of layer names to hook. If None, hooks all layers.
        """
        def get_activation(name):
            def hook(model, input, output):
                # Handle tuple outputs (e.g., from RNN layers)
                if isinstance(output, tuple):
                    self.activations[name] = output[0].detach()
                else:
                    self.activations[name] = output.detach()
            return hook
        
        # Hook ALL named modules, not just leaf modules
        for name, module in self.model.named_modules():
            if name:  # Skip empty name (the model itself)
                if layer_names is None or name in layer_names:
                    hook = module.register_forward_hook(get_activation(name))
                    self.hooks.append(hook)
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def get_activations(self):
        """Return captured activations."""
        return self.activations


def visualize_conv_layers_progression(activations, layer_order=None):
    """
    Visualize how feature maps evolve through convolutional layers.
    Shows each conv layer as a separate figure with all its channels.
    
    Args:
        activations: Dictionary of {layer_name: tensor}
        layer_order: Optional list to specify layer display order
    """
    # Sort layers by order if provided
    if layer_order:
        sorted_items = [(name, activations[name]) for name in layer_order if name in activations]
    else:
        sorted_items = list(activations.items())
    
    for layer_name, activation in sorted_items:
        if len(activation.shape) == 4:  # Conv layers [B, C, H, W]
            feature_maps = activation[0].cpu().numpy()  # Take first batch
            num_channels = feature_maps.shape[0]
            height, width = feature_maps.shape[1], feature_maps.shape[2]
            
            # Calculate grid size for displaying all channels
            cols = min(8, num_channels)
            rows = (num_channels + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
            fig.suptitle(f"{layer_name} - {num_channels} channels - Shape: [{num_channels}, {height}, {width}]", 
                        fontsize=14, fontweight='bold')
            
            if rows == 1:
                axes = axes.reshape(1, -1)
            
            for ch in range(num_channels):
                row, col = ch // cols, ch % cols
                ax = axes[row, col]
                fmap = feature_maps[ch]
                
                im = ax.imshow(fmap, cmap='viridis', aspect='auto')
                ax.set_title(f'Ch {ch}', fontsize=8)
                ax.axis('off')
            
            # Hide unused subplots
            for ch in range(num_channels, rows * cols):
                row, col = ch // cols, ch % cols
                axes[row, col].axis('off')
            
            plt.tight_layout()
            plt.draw()
            plt.pause(0.001)  # Non-blocking display


def visualize_activations(activations, max_channels=16, figsize=(20, 12)):
    """
    Visualize feature maps from different layers in a compact grid.
    
    Args:
        activations: Dictionary of {layer_name: tensor}
        max_channels: Maximum number of channels to display per layer
        figsize: Figure size for the plot
    """
    num_layers = len(activations)
    fig, axes = plt.subplots(num_layers, max_channels, figsize=figsize)
    
    if num_layers == 1:
        axes = axes.reshape(1, -1)
    
    for layer_idx, (layer_name, activation) in enumerate(activations.items()):
        # activation shape varies: [B, C, H, W] for conv, [T, B, C] for RNN
        
        if len(activation.shape) == 4:  # Conv layers [B, C, H, W]
            feature_maps = activation[0]  # Take first batch
            num_channels = min(feature_maps.shape[0], max_channels)
            
            for ch in range(num_channels):
                ax = axes[layer_idx, ch] if num_layers > 1 else axes[ch]
                fmap = feature_maps[ch].cpu().numpy()
                ax.imshow(fmap, cmap='viridis', aspect='auto')
                ax.axis('off')
                if ch == 0:
                    ax.set_title(f"{layer_name}\n[{feature_maps.shape[0]} channels]", 
                               fontsize=8, loc='left')
                    
        elif len(activation.shape) == 3:  # RNN layers [T, B, C]
            # Visualize as heatmap: time steps x features
            feature_seq = activation[:, 0, :].cpu().numpy()  # [T, C]
            
            ax = axes[layer_idx, 0] if num_layers > 1 else axes[0]
            im = ax.imshow(feature_seq.T, cmap='viridis', aspect='auto')
            ax.set_ylabel('Feature dim', fontsize=8)
            ax.set_xlabel('Time steps', fontsize=8)
            ax.set_title(f"{layer_name}\n{feature_seq.shape}", fontsize=8)
            plt.colorbar(im, ax=ax)
            
            # Hide remaining subplots for this layer
            for ch in range(1, max_channels):
                ax_hide = axes[layer_idx, ch] if num_layers > 1 else axes[ch]
                ax_hide.axis('off')
    
    plt.tight_layout()
    plt.draw()
    plt.pause(0.001)  # Non-blocking display


def visualize_pipeline(image, model, device='cpu', img_height=32):
    """
    Visualize the complete pipeline from input to features.
    
    Args:
        image: Input PIL image or numpy array
        model: HTR model
        device: Device to run on
        img_height: Height for preprocessing
    """
    model.eval()
    
    # Preprocess image
    processed_img, _ = preprocess_image(image, img_height)
    
    # Display original and preprocessed
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Original
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Preprocessed
    axes[1].imshow(processed_img.squeeze(), cmap='gray')
    axes[1].set_title(f'Preprocessed (height={img_height})')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.draw()
    plt.pause(0.001)  # Non-blocking display
    
    # Extract features from key layers
    extractor = FeatureExtractor(model)
    
    # Register hooks for ALL layers (we'll filter later)
    extractor.register_hooks()
    
    # Forward pass
    with torch.no_grad():
        img_tensor = torch.tensor(processed_img, dtype=torch.float32).unsqueeze(0).to(device)
        output = model(img_tensor)
    
    # Get activations
    activations = extractor.get_activations()
    
    # Debug: print all captured layer names
    print("\n" + "="*60)
    print("CAPTURED LAYERS:")
    print("="*60)
    for name, tensor in activations.items():
        print(f"{name:50} {list(tensor.shape)}")
    print("="*60 + "\n")
    
    # Filter for the main gated conv block outputs only
    # These are the Sequential blocks: block1, block2, block3, block4, block5, block6
    gated_conv_activations = {}
    for name, tensor in activations.items():
        # Only capture the output of complete blocks (e.g., "cnn.block1", not "cnn.block1.0")
        if name.startswith('cnn.block') and name.count('.') == 2:  # e.g., "cnn.block1"
            if len(tensor.shape) == 4:
                # Extract block number for display
                block_num = name.split('.')[1]  # "block1" -> "block1"
                gated_conv_activations[block_num] = tensor
    
    # Sort by block number
    layer_order = ['block1', 'block2', 'block3', 'block4', 'block5', 'block6']
    
    # Visualize only the block outputs
    if gated_conv_activations:
        print("\n" + "="*60)
        print("CNN BLOCK OUTPUTS (6 blocks)")
        print("="*60)
        print(f"Blocks visualized: {len(gated_conv_activations)}\n")
        
        visualize_conv_layers_progression(gated_conv_activations, layer_order)
    else:
        print("\nWarning: No cnn.block layers found. Trying alternative filter...")
        # Fallback: look for any 4D tensors that are outputs of Sequential blocks
        conv_blocks = {}
        for name, tensor in activations.items():
            if len(tensor.shape) == 4 and '.' in name:
                parts = name.split('.')
                if len(parts) == 2 and 'block' in parts[1]:
                    conv_blocks[name] = tensor
        
        if conv_blocks:
            print("Found these block outputs:")
            for name in sorted(conv_blocks.keys()):
                print(f"  {name}")
            visualize_conv_layers_progression(conv_blocks, sorted(conv_blocks.keys()))
    
    # Output logits
    print(f"\nOutput shape: {output.shape}")  # [T, B, num_classes]
    print(f"Sequence length (T): {output.shape[0]}")
    print(f"Number of classes: {output.shape[2]}")
    
    # Visualize output logits heatmap
    logits = output[:, 0, :].cpu().numpy()  # [T, num_classes]
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    im = ax.imshow(logits.T, cmap='viridis', aspect='auto')
    ax.set_ylabel('Character Classes', fontsize=10)
    ax.set_xlabel('Time Steps', fontsize=10)
    ax.set_title('Output Logits (before CTC decoding)', fontsize=12)
    plt.colorbar(im, ax=ax, label='Logit value')
    plt.tight_layout()
    plt.draw()
    plt.pause(0.001)
    
    extractor.remove_hooks()
    
    # Keep all windows open until user closes them
    print("\n" + "="*60)
    print("All visualizations complete.")
    print("Close all matplotlib windows or press Ctrl+C to exit.")
    print("="*60)
    plt.show(block=True)  # Block at the end to keep all windows open


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize HTR model intermediate features")
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to trained model checkpoint (optional)')
    parser.add_argument('--model_type', type=str, default='gated_lstm',
                       choices=['gated_lstm', 'gated_gru', 'legacy_lstm'],
                       help='Model architecture')
    parser.add_argument('--dataset', type=str, default='Riksarkivet/alvsborgs_losen_lines',
                       help='HuggingFace dataset to sample from')
    parser.add_argument('--sample_idx', type=int, default=0,
                       help='Index of sample to visualize')
    parser.add_argument('--img_height', type=int, default=32,
                       help='Image height for preprocessing')
    parser.add_argument('--rnn_hidden', type=int, default=128,
                       help='RNN hidden size')
    
    args = parser.parse_args()
    
    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    dataset = load_dataset(args.dataset, split="train")
    
    sample = dataset[args.sample_idx]
    image = sample['image']
    transcription = sample['transcription']
    
    print(f"\nSample {args.sample_idx}")
    print(f"Transcription: {transcription}")
    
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
    
    # Load checkpoint if provided
    if args.checkpoint:
        print(f"\nLoading checkpoint: {args.checkpoint}")
        load_model_only(model, args.checkpoint)
        print("Checkpoint loaded successfully!")
    else:
        print("\nWarning: No checkpoint provided. Using untrained model with random weights.")
        print("Use --checkpoint path/to/checkpoint.pt to visualize a trained model.\n")
    
    # Visualize
    visualize_pipeline(image, model, device, args.img_height)
