"""
Model checkpoint utilities for saving and loading trained models.
"""

import torch
import os
import fsspec
from datetime import datetime
import hashlib
from utils import dump_model_info_to_json


def make_run_name(args):
    # Timestamp
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Dataset name (shortened)
    dataset = "+".join(
        d.split("/")[-1] for d in args.dataset
    )

    # Hyperparameter signature (stable, short)
    hparam_str = (
        f"rnn={args.rnn_type}_"
        f"lr={args.lr}_"
        f"bs={args.batch_size}_"
        f"ep={args.epochs}"
    )

    # Optional: hash to avoid very long paths
    h = hashlib.sha1(hparam_str.encode()).hexdigest()[:6]

    return f"{ts}_{dataset}_{hparam_str}"


def save_checkpoint(model, optimizer, epoch, metrics, hparams=None, args=None, fs=None, path=None):
    """
    Save model and optimizer state to disk.
    
    Args:
        model: PyTorch model to save
        optimizer: optimizer state to save
        epoch: current epoch number
        metrics: dict of metrics (e.g., {'cer': 0.5, 'wer': 0.9})
        checkpoint_dir: directory to save checkpoint (default: "checkpoints")
        hparams: hyperparameters dict
        args: argparse args object for generating filename
    
    Returns:
        checkpoint_path: path to saved checkpoint
    """
    if fs is None or path is None:
        raise ValueError("fs and path must be provided")
    
    """ run_name = make_run_name(args)
    checkpoint_dir = os.path.join(args.save_dir, run_name)

    fs, path = fsspec.core.url_to_fs(checkpoint_dir)
    fs.makedirs(path, exist_ok=True) """

    checkpoint_path = os.path.join(path, 'best_model.pt')
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }
    if hparams is not None:
        checkpoint['hparams'] = hparams
    
    with fs.open(checkpoint_path, "wb") as f:
        torch.save(checkpoint, f)
    print(f"Checkpoint saved: {checkpoint_path}")

    dump_model_info_to_json(args, metrics, model, path)

    return checkpoint_path


def load_checkpoint(model, optimizer, checkpoint_path):
    """
    Load model and optimizer state from checkpoint.
    
    Args:
        model: PyTorch model to load state into
        optimizer: optimizer to load state into
        checkpoint_path: path to checkpoint file
    
    Returns:
        epoch: epoch number from checkpoint
        metrics: dict of metrics from checkpoint
    """
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint.get('epoch')
    metrics = checkpoint.get('metrics')
    hparams = checkpoint.get('hparams')

    print(f"Checkpoint loaded: {checkpoint_path} (epoch {epoch})")
    print(f"Metrics: {metrics}")
    if hparams is not None:
        print(f"Hyperparameters: {hparams}")
    return epoch, metrics


def load_model_only(model, checkpoint_path):
    """
    Load only the model state (useful for evaluation without optimizer).
    
    Args:
        model: PyTorch model to load state into
        checkpoint_path: path to checkpoint file
    
    Returns:
        metrics: dict of metrics from checkpoint
    """
    # Determine device mapping
    if torch.cuda.is_available():
        map_location = None  # Load to CUDA
    else:
        map_location = torch.device('cpu')  # Load to CPU
    
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=map_location)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics = checkpoint['metrics']
    
    print(f"Model loaded: {checkpoint_path}")
    print(f"Metrics: {metrics}")
    return metrics
