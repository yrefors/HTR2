"""
Display detailed information about a model architecture.
Shows parameter counts, layer details, and model structure.
"""

import torch
import argparse
from model import GatedHTRModel, HTRModel
from data_wrapper import CHARACTERS


def count_parameters(model):
    """Count total and trainable parameters in the model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def display_model_info(model, model_name="Model"):
    """
    Display comprehensive information about the model.
    
    Args:
        model: PyTorch model
        model_name: Name to display for the model
    """
    print(f"\n{'='*60}")
    print(f"{model_name} Information")
    print(f"{'='*60}\n")
    
    # Parameter counts
    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    
    # Component-specific counts
    cnn_params = 0
    rnn_params = 0
    other_params = 0
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        if 'cnn' in name or 'encoder' in name:
            cnn_params += param_count
        elif 'rnn' in name or 'recurrent' in name:
            rnn_params += param_count
        else:
            other_params += param_count
    
    print(f"\nParameter Breakdown by Component:")
    print(f"  CNN/Encoder:      {cnn_params:>12,}")
    print(f"  RNN/Recurrent:    {rnn_params:>12,}")
    print(f"  Other (FC, etc):  {other_params:>12,}")
    
    # Parameter breakdown by layer
    print(f"\n{'='*60}")
    print("Parameter Breakdown by Layer")
    print(f"{'='*60}\n")
    
    total_check = 0
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_check += param_count
        trainable = "✓" if param.requires_grad else "✗"
        print(f"{name:50} {param_count:>12,}  [{trainable}]")
    
    print(f"\n{'='*60}")
    print(f"{'Total:':50} {total_check:>12,}")
    print(f"{'='*60}\n")
    
    # Model structure
    """ print(f"\n{'='*60}")
    print("Model Architecture")
    print(f"{'='*60}\n")
    print(model)
    print(f"\n{'='*60}\n") """


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Display HTR model information")
    parser.add_argument('--model_type', type=str, default='gated_lstm', 
                       choices=['gated_lstm', 'gated_gru', 'legacy_lstm'],
                       help='Model architecture to analyze')
    parser.add_argument('--img_height', type=int, default=32, 
                       help='Image height for model (default: 32)')
    parser.add_argument('--rnn_hidden', type=int, default=128,
                       help='RNN hidden size (default: 128)')
    
    args = parser.parse_args()
    
    # Create model
    num_classes = len(CHARACTERS) + 1  # +CTC blank
    
    if args.model_type == 'gated_lstm':
        model = GatedHTRModel(num_classes=num_classes, img_height=args.img_height, 
                             rnn_type='lstm', rnn_hidden=args.rnn_hidden)
        model_name = f"Gated HTR Model (LSTM, hidden={args.rnn_hidden})"
    elif args.model_type == 'gated_gru':
        model = GatedHTRModel(num_classes=num_classes, img_height=args.img_height, 
                             rnn_type='gru', rnn_hidden=args.rnn_hidden)
        model_name = f"Gated HTR Model (GRU, hidden={args.rnn_hidden})"
    elif args.model_type == 'legacy_lstm':
        model = HTRModel(num_classes=num_classes, img_height=args.img_height)
        model_name = "Legacy HTR Model (LSTM)"
    
    display_model_info(model, model_name)
