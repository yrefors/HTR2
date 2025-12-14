import torch
import numpy as np
from editdistance import eval as edit_distance

def ctc_greedy_decode(logits, idx2char):
    """
    logits: [T, B, C] raw output from the model
    returns list of strings (decoded per batch element)
    """
    log_probs = logits.log_softmax(2)
    pred = log_probs.argmax(2)  # [T, B]
    pred = pred.cpu().numpy().T # [B, T]

    texts = []
    for seq in pred:
        result = []
        previous = None
        for idx in seq:
            if idx != 0 and idx != previous:    # skip blank and repeats
                char = idx2char.get(int(idx), "")
                result.append(char)
            previous = idx
        texts.append("".join(result))
    return texts


def character_error_rate(predictions, targets):
    """
    Compute Character Error Rate (CER) - percentage of characters that differ
    predictions: list of predicted strings
    targets: list of target strings
    """
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have same length")
    
    total_edits = 0
    total_chars = 0
    
    for pred, target in zip(predictions, targets):
        edits = edit_distance(pred, target)
        total_edits += edits
        total_chars += len(target)
    
    cer = total_edits / total_chars if total_chars > 0 else 0.0
    return cer


def word_error_rate(predictions, targets):
    """
    Compute Word Error Rate (WER) - percentage of words that differ
    predictions: list of predicted strings
    targets: list of target strings
    """
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have same length")
    
    total_edits = 0
    total_words = 0
    
    for pred, target in zip(predictions, targets):
        pred_words = pred.split()
        target_words = target.split()
        edits = edit_distance(pred_words, target_words)
        total_edits += edits
        total_words += len(target_words)
    
    wer = total_edits / total_words if total_words > 0 else 0.0
    return wer


def levenshtein_distance(predictions, targets):
    """
    Compute average Levenshtein distance between predictions and targets
    predictions: list of predicted strings
    targets: list of target strings
    """
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have same length")
    
    distances = [edit_distance(pred, target) for pred, target in zip(predictions, targets)]
    return np.mean(distances) if distances else 0.0


def accuracy(predictions, targets):
    """
    Compute exact match accuracy (percentage of perfectly matched strings)
    predictions: list of predicted strings
    targets: list of target strings
    """
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have same length")
    
    correct = sum(1 for pred, target in zip(predictions, targets) if pred == target)
    return correct / len(predictions) if predictions else 0.0


def evaluate_batch(predictions, targets):
    """
    Compute all metrics for a batch
    Returns dict with all metrics
    """
    return {
        'cer': character_error_rate(predictions, targets),
        'wer': word_error_rate(predictions, targets),
        'levenshtein': levenshtein_distance(predictions, targets),
        'accuracy': accuracy(predictions, targets)
    }
