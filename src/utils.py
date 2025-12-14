import json
import os
from datetime import datetime

def setup_colab_drive(drive_path="/content/drive/MyDrive/HTR_checkpoints"):
    """
    Mount Google Drive and setup checkpoint directory for Colab.
    
    Args:
        drive_path: Path to save checkpoints on Google Drive
    
    Returns:
        checkpoint_dir: Path to use for saving checkpoints
    """
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
        print(f"Google Drive mounted successfully")
        
        # Create checkpoint directory if it doesn't exist
        os.makedirs(drive_path, exist_ok=True)
        print(f"Checkpoint directory: {drive_path}")
        return drive_path
    except ImportError:
        print("Not running in Colab, using local checkpoint directory")
        return None
    except Exception as e:
        print(f"Could not mount Google Drive: {e}")
        return None
    


def dump_model_info_to_json(args, test_metrics, model, path):
    """
    Save evaluation metrics and model parameters to a JSON file.
    
    Args:
        args: command-line arguments
        test_metrics: dict with CER, WER, accuracy, levenshtein
        model: the model being evaluated
        path: directory to save the JSON file
    """
    # Create metrics directory
    os.makedirs(path, exist_ok=True)
    
    # Generate dataset name for filename
    if isinstance(args.dataset, list):
        # If list has one element with commas, split it
        if len(args.dataset) == 1 and ',' in args.dataset[0]:
            dataset_names = [name.strip() for name in args.dataset[0].split(',')]
        else:
            dataset_names = args.dataset
    else:
        dataset_names = [name.strip() for name in args.dataset.split(',')]
    
    args.dataset = dataset_names

    model_info = vars(args)
    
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
        'validation_metrics': {
            'cer': float(test_metrics['cer']),
            'wer': float(test_metrics['wer']),
            'accuracy': float(test_metrics['accuracy']),
            'levenshtein': float(test_metrics['levenshtein'])
        }
    }

    # Save to JSON file
    json_path = os.path.join(path, f"meta_data.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(model_entry, f, indent=2, ensure_ascii=False)