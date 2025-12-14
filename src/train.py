import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm.auto import tqdm
import fsspec
import os

from data_wrapper import labels_to_strings, idx2char
from evaluation import ctc_greedy_decode, evaluate_batch
from checkpoint import save_checkpoint, make_run_name
from debug_logger import get_debug_logger

def train_one_epoch(model, dataloader, optimizer, device, debug=False, reg_lambda=0.05, clip_norm=5.0):
    model.train()
    # Do NOT silence infinite CTC loss; surface it for debugging
    criterion = nn.CTCLoss(blank=0, zero_infinity=False)

    epoch_loss = 0

    # for batch_idx, batch in enumerate(dataloader):
    for batch_idx, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc='Training batches', position=0, leave=True):
        images = batch['images'].to(device)              # [B, 1, H, W]
        labels = batch['labels'].to(device)              # [total_labels]
        label_lengths = batch['label_lengths'].to(device)

        batch_size, _, _, W = images.shape

        # Forward pass
        logits = model(images)                           # [T, B, C]
        
        # Logits → log_probs for CTC
        log_probs = logits.log_softmax(2)                # [T, B, C]

        # CTC loss expects sizes as CPU tensors
        # Use the actual sequence length from logits
        T = logits.shape[0]
        input_lengths = torch.full(
            size=(batch_size,),
            fill_value=T,
            dtype=torch.long,
            device=device
        )
        
        # Debug: Print sequence lengths
        if debug and batch_idx % 50 == 0:
            logger = get_debug_logger()
            logger.debug(f"Input widths: {batch['orig_widths']}")
            logger.debug(f"Input lengths (T from logits): {input_lengths}")
            logger.debug(f"Label lengths: {label_lengths}")
            logger.debug(f"Logits shape: {logits.shape}")

        # Before computing CTC check that label lengths are not longer than input T
        # If any label_length > T the CTC loss will be infinite; skip such batches
        if (label_lengths > T).any():
            offending = label_lengths[label_lengths > T]
            logger = get_debug_logger()
            logger.warning(f"Skipping batch: found label_lengths > input length T. T={T}, offending={offending}")
            continue

        # CTC loss expects sizes as CPU tensors
        loss = criterion(
            log_probs,                                 # [T, B, C]
            labels,                                    # [sum(label_lengths)]
            input_lengths.cpu(),                       # [B]
            label_lengths.cpu()                        # [B]
        )

        # Auxiliary regularizer: penalize the model assigning too much mass to the CTC blank class
        # Use the differentiable blank probability (softmax) so gradients flow.
        probs = log_probs.exp()  # [T, B, C]
        mean_blank_prob = probs[:, :, 0].mean()
        mean_non_blank_prob = 1.0 - mean_blank_prob
        reg = reg_lambda * mean_blank_prob
        loss = loss + reg

        # If loss is NaN or Inf, surface diagnostics and skip this batch
        if not torch.isfinite(loss):
            logger = get_debug_logger()
            logger.warning("Non-finite loss detected. Skipping batch.")
            logger.debug(f"  logits max: {logits.max():.4f}, min: {logits.min():.4f}")
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
        optimizer.step()

        epoch_loss += loss.item()

        if debug and batch_idx % 50 == 0:
            logger = get_debug_logger()
            text_preds = ctc_greedy_decode(logits, idx2char)
            gt = labels_to_strings(labels, label_lengths)
            metrics = evaluate_batch(text_preds, gt)
            logger.debug(f"Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")
            logger.debug(f"Metrics - CER: {metrics['cer']:.4f} | WER: {metrics['wer']:.4f} | Accuracy: {metrics['accuracy']:.4f}")
            logger.debug(f"Debug - Input lengths: {input_lengths[:4]} | Label lengths: {label_lengths[:4]} | Max logits: {logits.max():.4f} | Min logits: {logits.min():.4f}")
            try:
                logger.debug(f"Debug - mean_blank_prob: {mean_blank_prob.item():.4f} | mean_non_blank_prob: {mean_non_blank_prob.item():.4f} | reg: {reg.item():.6f}")
            except Exception:
                pass
            for i in range(min(3, len(text_preds))):  # Show first 3 predictions
                logger.debug(f"  PRED: '{text_preds[i]}' (len={len(text_preds[i])})")
                logger.debug(f"  GT:   '{gt[i]}' (len={len(gt[i])})")

    return epoch_loss / len(dataloader)


def validate(model, dataloader, device, debug=False):
    """Evaluate model on validation/test dataset"""
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            images = batch['images'].to(device)
            labels = batch['labels'].to(device)
            label_lengths = batch['label_lengths'].to(device)

            # Forward pass
            logits = model(images)  # [T, B, C]

            # Debug: print logits stats and blank fraction for first few batches
            if debug and batch_idx < 3:
                try:
                    logger = get_debug_logger()
                    # compute differentiable blank probability and simple top-prob diagnostics
                    v_log_probs = logits.log_softmax(2)
                    v_probs = v_log_probs.exp()
                    v_mean_blank_prob = v_probs[:, :, 0].mean()
                    # mean of max class probs to see how peaky the distribution is
                    v_mean_topprob = v_probs.max(dim=2).values.mean()
                    logger.debug(f"VAL batch {batch_idx} - logits shape: {logits.shape} | max: {logits.max():.4f} | min: {logits.min():.4f}")
                    logger.debug(f"VAL Debug - mean_blank_prob: {v_mean_blank_prob.item():.4f} | mean_topprob: {v_mean_topprob.item():.4f}")
                except Exception:
                    pass

            # Decode predictions
            text_preds = ctc_greedy_decode(logits, idx2char)
            gt = labels_to_strings(labels, label_lengths)

            # show a couple of sample predictions from validation
            if debug and batch_idx == 0:
                logger = get_debug_logger()
                for i in range(min(3, len(text_preds))):
                    logger.debug(f"  VAL PRED: '{text_preds[i]}' (len={len(text_preds[i])}) | GT: '{gt[i]}'")

            all_preds.extend(text_preds)
            all_targets.extend(gt)
    
    # Compute metrics
    metrics = evaluate_batch(all_preds, all_targets)
    return metrics


def train(model, dataloader, val_dataloader, optimizer, device, lr_scheduler=None, args=None):
    """
    Train model with early stopping based on validation CER plateau.
    
    Args:
        model: neural network model
        dataloader: training dataloader
        val_dataloader: validation dataloader
        optimizer: optimizer
        device: torch device
        lr_scheduler: optional learning rate scheduler (e.g., ReduceLROnPlateau)
        args: argparse args containing epochs, patience, debug, reg_lambda, clip_norm, etc.
    """
    # Extract parameters from args
    epochs = args.epochs
    patience = args.patience
    debug = args.debug
    reg_lambda = args.reg_lambda
    clip_norm = args.clip_norm
    checkpoint_dir = args.save_dir if hasattr(args, 'save_dir') else "checkpoints"
    lr_start_epoch = args.lr_start_epoch
    early_stop_start_epoch = args.early_stop_start_epoch

    # Set up checkpoint directory
    run_name = make_run_name(args)
    checkpoint_dir = os.path.join(args.save_dir, run_name)
    fs, path = fsspec.core.url_to_fs(checkpoint_dir)
    fs.makedirs(path, exist_ok=True)
    
    best_val_cer = float('inf')
    patience_counter = 0
    
    for i in range(epochs):
        print(f'>>> EPOCH NO {i} <<<')
        avr_epoch_loss = train_one_epoch(model, dataloader, optimizer, device, debug=debug, reg_lambda=reg_lambda, clip_norm=clip_norm)
        print(f'AVERAGE EPOCH LOSS: {avr_epoch_loss}')
        
        # Validate on validation set
        print('--- VALIDATION ---')
        val_metrics = validate(model, val_dataloader, device, debug=debug)
        val_cer = val_metrics['cer']
        print(f'Validation - CER: {val_cer:.4f} | WER: {val_metrics["wer"]:.4f} | Accuracy: {val_metrics["accuracy"]:.4f} | Levenshtein: {val_metrics["levenshtein"]:.4f}')
        
        # Early stopping: monitor validation CER for plateau (only after early_stop_start_epoch)
        if i >= early_stop_start_epoch:
            if val_cer < best_val_cer:
                best_val_cer = val_cer
                patience_counter = 0
                print(f'[EARLY STOPPING] New best validation CER: {best_val_cer:.4f}')
                # Save best model checkpoint
                save_checkpoint(model, optimizer, i, val_metrics, hparams=vars(args), args=args, fs=fs, path=path)
            else:
                patience_counter += 1
                print(f'[EARLY STOPPING] No improvement. Patience: {patience_counter}/{patience}')
                if patience_counter >= patience:
                    print(f'[EARLY STOPPING] Validation CER plateaued for {patience} epochs. Stopping training.')
                    break
        else:
            # Before early stopping starts, always save checkpoints
            if val_cer < best_val_cer:
                best_val_cer = val_cer
            save_checkpoint(model, optimizer, i, val_metrics, hparams=vars(args), args=args, fs=fs, path=path)
        
        # Adaptive learning rate: reduce LR if validation CER plateaus (only after lr_start_epoch)
        if lr_scheduler is not None and i >= lr_start_epoch:
            current_lr = optimizer.param_groups[0]['lr']
            lr_scheduler.step(val_cer)
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr < current_lr:
                print(f'[LR SCHEDULER] Reducing learning rate: {current_lr:.2e} → {new_lr:.2e}')
        
        print()
        # Ensure we are back in training mode after validation
        model.train()