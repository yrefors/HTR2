import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from datasets import load_dataset, concatenate_datasets
import argparse
import os

import model
import train
import data_wrapper
from data_wrapper import HTRDataset, htr_collate_fn, CHARACTERS, labels_to_strings
from model import GatedHTRModel, HTRModel
from train import train, train_one_epoch
from checkpoint import load_checkpoint
from debug_logger import setup_debug_logger
from utils import setup_colab_drive

import numpy as np

IMG_HEIGHT = 128
IMG_WIDTH = 1024

device = "cuda" if torch.cuda.is_available() else "cpu"

# Dataset and dataloader are created in `main()` so they can use CLI args

# Note: model and optimizer are created inside `main()` so CLI args can control them
num_classes = len(CHARACTERS) + 1   # +CTC blank


# --- Training ---
def main(args):
    """
    Train the model.
    
    Args:
        args: argparse namespace with command-line arguments
    """
    print("Device:", device)

    # Set up debug logging
    logger = setup_debug_logger(log_dir="logs", debug_enabled=args.debug)
    if args.debug:
        logger.info("Debug logging enabled")
    # Log hyperparameters
    try:
        logger.info(f"Hyperparameters: {vars(args)}")
    except Exception:
        pass
    
    start_epoch = 0

    # Build model and optimizer based on CLI args
    if args.model_type == 'gated':
        model = GatedHTRModel(num_classes=num_classes, img_height=IMG_HEIGHT, rnn_type=args.rnn_type).to(device)
    elif args.model_type == 'legacy':
        model = HTRModel(num_classes=num_classes, img_height=IMG_HEIGHT).to(device)
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Set up learning rate scheduler if requested
    lr_scheduler = None
    if args.lr_schedule:
        lr_scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',  # minimize validation CER
            factor=args.lr_factor,
            patience=args.lr_patience
        )
        print(f"Learning rate scheduler enabled: ReduceLROnPlateau (factor={args.lr_factor}, patience={args.lr_patience})")

    # Load checkpoint if provided
    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        start_epoch, metrics = load_checkpoint(model, optimizer, args.checkpoint)
        print(f"Resuming from epoch {start_epoch + 1}")
        start_epoch += 1
    
    # --- Load dataset(s) and create dataloaders using CLI args ---
    # Handle both list of strings and comma-separated string
    if isinstance(args.dataset, list):
        # If list has one element with commas, split it
        if len(args.dataset) == 1 and ',' in args.dataset[0]:
            dataset_names = [name.strip() for name in args.dataset[0].split(',')]
        else:
            dataset_names = args.dataset
    else:
        dataset_names = [name.strip() for name in args.dataset.split(',')]
    
    if len(dataset_names) == 1:
        print(f"Loading dataset: {dataset_names[0]}")
        dataset = load_dataset(dataset_names[0], split="train")
    else:
        print(f"Loading and combining {len(dataset_names)} datasets: {dataset_names}")
        datasets = [load_dataset(name, split="train") for name in dataset_names]
        dataset = concatenate_datasets(datasets)
        print(f"Combined dataset size: {len(dataset)} samples")

    # Split into train/val/test (80/10/10)
    train_val_split = dataset.train_test_split(test_size=0.2, seed=42)
    train_data = train_val_split['train']
    val_test_split = train_val_split['test'].train_test_split(test_size=0.5, seed=42)
    val_data = val_test_split['train']
    test_data = val_test_split['test']

    training_set = HTRDataset(train_data, img_height=IMG_HEIGHT, img_width=IMG_WIDTH, augment=True)  # Enable augmentation for training
    validation_set = HTRDataset(val_data, img_height=IMG_HEIGHT, img_width=IMG_WIDTH, augment=False)  # No augmentation for validation

    train_loader = DataLoader(
        training_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=htr_collate_fn
    )

    validation_loader = DataLoader(
        validation_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=htr_collate_fn
    )

    # Train for N epochs (or until early stopping triggers)
    train(model, train_loader, validation_loader, optimizer, device,
          lr_scheduler=lr_scheduler,
          args=args)

# Parser for command-line arguments
parser = argparse.ArgumentParser(description="Train HTR model")
parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint to resume from')
parser.add_argument('--epochs', type=int, default=50, help='Number of epochs to train (default: 50)')
parser.add_argument('--debug', action='store_true', help='Enable debug logging to file')
parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training and validation (reduced for larger 1024x128 images)')
parser.add_argument('--num_workers', type=int, default=2, help='Number of DataLoader worker processes')
parser.add_argument('--dataset', type=str, nargs='+', default=['Riksarkivet/alvsborgs_losen_lines'], help='HuggingFace dataset(s) to load. Provide multiple datasets as separate arguments (e.g., --dataset dataset1 dataset2) or single comma-separated string')
parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate for optimizer (default: 5e-4)')
parser.add_argument('--rnn_type', type=str, default='lstm', choices=['lstm','gru'], help='RNN type for recurrent blocks (lstm or gru)')
parser.add_argument('--model_type', type=str, default='gated', choices=['gated','legacy'], help='Model architecture to use (gated or legacy)')
parser.add_argument('--reg_lambda', type=float, default=0.05, help='Blank-penalty regularizer weight (default: 0.05)')
parser.add_argument('--clip_norm', type=float, default=5.0, help='Gradient clipping max norm (default: 5.0)')
parser.add_argument('--patience', type=int, default=5, help='Early stopping patience in epochs (default: 5)')
parser.add_argument('--lr_schedule', action='store_true', help='Enable adaptive learning rate scheduling (ReduceLROnPlateau)')
parser.add_argument('--lr_factor', type=float, default=0.2, help='Factor by which to reduce learning rate (default: 0.2)')
parser.add_argument('--lr_patience', type=int, default=2, help='Number of epochs with no improvement after which learning rate will be reduced (default: 2)')
parser.add_argument('--lr_start_epoch', type=int, default=0, help='Epoch to start learning rate scheduling (default: 0, immediate start)')
parser.add_argument('--early_stop_start_epoch', type=int, default=0, help='Epoch to start early stopping (default: 0, immediate start)')
parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save checkpoints (default: checkpoints)')

if __name__ == "__main__":
    args = parser.parse_args()
    main(args)