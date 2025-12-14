"""
Evaluate a trained model on test data.
This script loads a checkpoint and evaluates it on the test set.
Saves evaluation metrics to a JSON file in the 'metrics' directory.
"""

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, concatenate_datasets
import json
import os
from datetime import datetime

from model import GatedHTRModel, HTRModel
from data_wrapper import HTRDataset, htr_collate_fn, CHARACTERS, labels_to_strings, idx2char
from evaluation import ctc_greedy_decode, evaluate_batch
from checkpoint import load_model_only
import argparse

IMG_HEIGHT = 32
device = "cuda" if torch.cuda.is_available() else "cpu"


def save_metrics_to_json(args, test_metrics, model):
    """
    Save evaluation metrics and model parameters to a JSON file.
    
    Args:
        args: command-line arguments
        test_metrics: dict with CER, WER, accuracy, levenshtein
        model: the model being evaluated
    """
    # Create metrics directory
    metrics_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'metrics')
    os.makedirs(metrics_dir, exist_ok=True)
    
    # Generate dataset name for filename
    if isinstance(args.dataset, list):
        dataset_names = args.dataset
    else:
        dataset_names = [name.strip() for name in args.dataset.split(',')]
    
    # Use last part of dataset name (after /) for filename, removing 'Riksarkivet/' prefix
    if len(dataset_names) == 1:
        dataset_filename = dataset_names[0].replace('Riksarkivet/', '').replace('/', '_')
    else:
        dataset_filename = 'combined_' + '_'.join([name.replace('Riksarkivet/', '').replace('/', '_') for name in dataset_names])
    
    # Generate model name from checkpoint filename
    checkpoint_name = os.path.basename(args.model_path).replace('.pt', '')
    
    # Gather model parameters
    model_info = {
        'model_type': args.model_type,
        'rnn_type': args.rnn_type if hasattr(args, 'rnn_type') else 'N/A',
        'img_height': IMG_HEIGHT,
        'num_classes': len(CHARACTERS) + 1,
        'checkpoint_path': args.model_path,
    }
    
    # Extract model architecture details
    if hasattr(model, 'rnn_block1'):
        if hasattr(model.rnn_block1, 'rnn'):
            model_info['rnn_hidden_size'] = model.rnn_block1.rnn.hidden_size
            model_info['rnn_num_layers'] = model.rnn_block1.rnn.num_layers
            model_info['rnn_bidirectional'] = model.rnn_block1.rnn.bidirectional
    
    # Create entry for this model
    model_entry = {
        'timestamp': datetime.now().isoformat(),
        'model_parameters': model_info,
        'test_metrics': {
            'cer': float(test_metrics['cer']),
            'wer': float(test_metrics['wer']),
            'accuracy': float(test_metrics['accuracy']),
            'levenshtein': float(test_metrics['levenshtein'])
        }
    }
    
    # Load existing data or create new structure
    json_path = os.path.join(metrics_dir, f"{dataset_filename}.json")
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            all_metrics = json.load(f)
    else:
        all_metrics = {
            'dataset': dataset_names,
            'models': {}
        }
    
    # Add or update this model's entry
    all_metrics['models'][checkpoint_name] = model_entry
    
    # Save to JSON file
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    
    print(f"\nMetrics saved to: {json_path}")
    print(f"Model entry: {checkpoint_name}")


def evaluate_on_test(args):
    """
    Load a checkpoint and evaluate on test data.
    
    Args:
        checkpoint_path: path to the checkpoint file (e.g., "checkpoints/model_epoch_005.pt")
        model_type: 'gated_lstm', 'gated_gru', or 'legacy_lstm'
    """
    print(f"Loading checkpoint: {args.model_path}")
    
    # --- Load dataset(s) and create dataloaders using CLI args ---
    # Handle both list of strings and comma-separated string
    if isinstance(args.dataset, list):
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
    val_test_split = train_val_split['test'].train_test_split(test_size=0.5, seed=42)
    test_data = val_test_split['test']
    
    test_set = HTRDataset(test_data, img_height=IMG_HEIGHT)
    test_loader = DataLoader(
        test_set,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        collate_fn=htr_collate_fn
    )
    
    # Create model
    num_classes = len(CHARACTERS) + 1  # +CTC blank
    
    if args.model_type == 'gated_lstm':
        model = GatedHTRModel(num_classes=num_classes, img_height=IMG_HEIGHT, rnn_type='lstm').to(device)
    elif args.model_type == 'gated_gru':
        model = GatedHTRModel(num_classes=num_classes, img_height=IMG_HEIGHT, rnn_type='gru').to(device)
    elif args.model_type == 'legacy_lstm':
        model = HTRModel(num_classes=num_classes, img_height=IMG_HEIGHT).to(device)
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")
    
    # Load checkpoint
    metrics = load_model_only(model, args.model_path)
    model.eval()
    
    # Evaluate on test set
    print("\n--- EVALUATING ON TEST SET ---")
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            images = batch['images'].to(device)
            labels = batch['labels'].to(device)
            label_lengths = batch['label_lengths'].to(device)
            
            # Forward pass
            logits = model(images)  # [T, B, C]
            
            # Decode predictions
            text_preds = ctc_greedy_decode(logits, idx2char)
            gt = labels_to_strings(labels, label_lengths)
            
            all_preds.extend(text_preds)
            all_targets.extend(gt)
            
            if batch_idx == 0:
                print(f"\nSample predictions from batch 0:")
                for i in range(min(5, len(text_preds))):
                    print(f"  PRED: '{text_preds[i]}'")
                    print(f"  GT:   '{gt[i]}'")
                    print()
    
    # Compute metrics
    test_metrics = evaluate_batch(all_preds, all_targets)
    
    print(f"\nTest Set Metrics:")
    print(f"  CER:         {test_metrics['cer']:.4f}")
    print(f"  WER:         {test_metrics['wer']:.4f}")
    print(f"  Accuracy:    {test_metrics['accuracy']:.4f}")
    print(f"  Levenshtein: {test_metrics['levenshtein']:.4f}")
    
    # Save metrics to JSON file
    save_metrics_to_json(args, test_metrics, model)
    
    return test_metrics


# Parser for command-line arguments
parser = argparse.ArgumentParser(description="Train HTR model")
parser.add_argument('--model_path', type=str, default=None, help='Path to model to evaluate')
parser.add_argument('--debug', action='store_true', help='Enable debug logging to file')
parser.add_argument('--dataset', type=str, nargs='+', default=['Riksarkivet/alvsborgs_losen_lines'], help='HuggingFace dataset(s) to load. Provide multiple datasets as separate arguments (e.g., --dataset dataset1 dataset2) or single comma-separated string')
parser.add_argument('--rnn_type', type=str, default='lstm', choices=['lstm','gru'], help='RNN type for recurrent blocks (lstm or gru)')
parser.add_argument('--model_type', type=str, default='gated', choices=['gated','legacy'], help='Model architecture to use (gated or legacy)')
parser.add_argument('--use_gdrive', action='store_true', help='Save checkpoints to Google Drive (Colab only)')
parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save checkpoints (default: checkpoints)')


if __name__ == "__main__":
    args = parser.parse_args(args=[])
    
    args.dataset = [
        #"Riksarkivet/goteborgs_poliskammare_fore_1900_lines",          # 59.3 GB
        #"Riksarkivet/svea_hovratt_lines",                              # 6.61 GB

        # Preprocessing hanterar denna dåligt
        #"Riksarkivet/krigshovrattens_dombocker_lines",                 # 3.5 GB

        #"Riksarkivet/bergskollegium_relationer_och_skrivelser_lines",  # 11 GB
        #"Riksarkivet/frihetstidens_utskottshandlingar_lines",          # 1.84 GB
        #"Riksarkivet/carl_fredrik_pahlmans_resejournaler_lines",       # 1.41 GB
        "Riksarkivet/trolldomskommissionen_lines",                     # 6.53 GB
        #"Riksarkivet/gota_hovratt_lines",                              # 487 MB
        #"Riksarkivet/bergmastaren_i_nora_htr_lines",                   # 949 MB
        #"Riksarkivet/alvsborgs_losen_lines",                           # 677 MB
        #"Riksarkivet/jonkopings_radhusratt_och_magistrat_lines"
    ]

    args.rnn_type='lstm'
    args.model_type='gated_lstm'
    args.model_path="checkpoints/model_epoch_037_trolldomskommissionen_bs16_lstm_lr1e-3.pt"

    evaluate_on_test(args)
