import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from preprocessing import preprocess_image

# --- Character vocabulary ---
CHARACTERS = "abcdefghijklmnopqrstuvwxyzåäöABCDEFGHIJKLMNOPQRSTUVWXYZÅÄÖ0123456789.,!? "
char2idx = {c: i + 1 for i, c in enumerate(CHARACTERS)}  # +1 for CTC blank
idx2char = {0: ""} | {i: c for c, i in char2idx.items()}
BLANK_IDX = 0

def labels_to_strings(labels, label_lengths):
    """
    labels: LongTensor [total_labels]
    label_lengths: LongTensor [B]
    idx_to_char: list or dict mapping {int → char}
    """
    strings = []
    cursor = 0

    for length in label_lengths:
        seq = labels[cursor : cursor + length].tolist()
        text = "".join(idx2char.get(idx, "") for idx in seq if idx != 0)
        strings.append(text)
        cursor += length

    return strings

# --- Custom HTR Dataset ---
class HTRDataset(Dataset):

    def __init__(self, hf_dataset, img_height=128, img_width=1024, augment=False):
        """
        hf_dataset: HuggingFace dataset
        img_height: fixed height for all images (default: 128)
        img_width: fixed width for all images (default: 1024)
        augment: whether to apply data augmentation (True for training, False for validation/test)
        """
        self.dataset = hf_dataset
        self.img_height = img_height
        self.img_width = img_width
        self.augment = augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        img = item["image"]
        text = item["transcription"]

        try:
            # Preprocess image with fixed target dimensions
            img, new_w = preprocess_image(img, self.img_height, self.img_width, augment=self.augment)
            
            # Encode text to indices
            label = [char2idx[c] for c in text if c in char2idx]
            return {
                "image": torch.tensor(img, dtype=torch.float32),
                "label": torch.tensor(label, dtype=torch.long),
                "label_length": len(label),
                "width": new_w
            }
        except Exception as e:
            print(f"Error processing index {idx}: {e}")
            return None  # Skip this sample
        
    def view(self, idx):
        item = self.dataset[idx]
        label_str = item["transcription"]
        img = np.squeeze(np.asarray(item["image"]))
        return label_str, img

# --- Collate function for batch-level padding ---
def htr_collate_fn(batch):
    # Remove any None samples (skipped images)
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None  # rare case: all samples in batch failed

    images = [b["image"] for b in batch]
    labels = [b["label"] for b in batch]
    label_lengths = [b["label_length"] for b in batch]
    widths = [b["width"] for b in batch]

    # Pad images in width dimension only
    max_w = max(img.shape[2] for img in images)
    padded_images = []
    for img in images:
        c, h, w = img.shape
        pad = torch.zeros((c, h, max_w), dtype=torch.float32)
        pad[:, :, :w] = img
        padded_images.append(pad)

    images_tensor = torch.stack(padded_images)
    labels_concat = torch.cat(labels)

    return {
        "images": images_tensor,          # [B, 1, H, W_max]
        "labels": labels_concat,          # [sum(label_lengths)]
        "label_lengths": torch.tensor(label_lengths, dtype=torch.long),
        "orig_widths": torch.tensor(widths)
    }

# --- Example usage ---
if __name__ == "__main__":
    # Load a HuggingFace dataset (example)
    dataset = load_dataset("Riksarkivet/jonkopings_radhusratt_och_magistrat_lines", split="train")

    train_ds = HTRDataset(dataset, img_height=128)
    train_loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        num_workers=4,
        collate_fn=htr_collate_fn
    )

    # Iterate over one batch
    batch = next(iter(train_loader))
    print("Images shape:", batch["images"].shape)  # [B, C, H, W_max]
    print("Labels length:", batch["labels"].shape)
    print("Label lengths:", batch["label_lengths"])

    labels = labels_to_strings(batch["labels"], batch["label_lengths"])

    for img, transcription in zip(batch["images"], labels):
        img_np = img.squeeze(0).numpy().astype(np.float32)  # [H, W]
        cv2.imshow(transcription, img_np)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
