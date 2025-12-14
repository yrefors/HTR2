import cv2
import numpy as np
from skimage.filters import threshold_sauvola


def preprocess_image_backup(img, target_height, min_width=None):
    """
    Apply preprocessing pipeline to an image for HTR.
    
    Args:
        img: Input image (PIL Image or numpy array)
        target_height: Target height for resizing (width scaled to maintain aspect ratio)
        min_width: Minimum width after preprocessing (pads with white if needed)
    
    Returns:
        Preprocessed image as float32 numpy array [1, H, W] normalized to [0, 1]
        and the new width after resizing/padding
    """
    # Convert PIL to NumPy if needed
    if not isinstance(img, np.ndarray):
        img = np.array(img)

    # Convert RGB to BGR for cv2 processing
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Grayscale (BGR → Gray)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Otsu thresholding (binarization)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological opening (erosion → dilation)
    kernel = np.ones((2, 2), np.uint8)
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

    # Invert (bitwise NOT)
    img = cv2.bitwise_not(img)

    # Resize to fixed height, maintain aspect ratio
    h, w = img.shape
    new_w = int(w * (target_height / h))
    if new_w <= 0:
        new_w = 1
    img = cv2.resize(img, (new_w, target_height))

    # Pad to minimum width if specified (ensures CTC has enough sequence length)
    if min_width is not None and new_w < min_width:
        # Create white (255) padded image
        padded = np.full((target_height, min_width), 255, dtype=np.uint8)
        # Place original image on the left
        padded[:, :new_w] = img
        img = padded
        new_w = min_width

    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # Add channel dimension [1, H, W]
    img = np.expand_dims(img, axis=0)

    return img, new_w

def preprocess_image_isak(img, target_height, min_width=None, augment=False):
    """
    Apply preprocessing pipeline to an image for HTR.
    
    Args:
        img: Input image (PIL Image or numpy array)
        target_height: Target height for resizing (width scaled to maintain aspect ratio)
        min_width: Minimum width after preprocessing (pads with white if needed)
        augment: If True, apply data augmentation (rotation, scaling, etc.)
    
    Returns:
        Preprocessed image as float32 numpy array [1, H, W] normalized to [0, 1]
        and the new width after resizing/padding
    """
    # Convert PIL to NumPy if needed
    if not isinstance(img, np.ndarray):
        img = np.array(img)

    # Convert RGB to BGR for cv2 processing if needed
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Grayscale (BGR → Gray)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Thresholding: use Sauvola for better handling of varying illumination
    thresh_val = threshold_sauvola(img, window_size=25, k=0.2)
    img = (img > thresh_val).astype("uint8") * 255

    # Morphological opening (remove noise)
    kernel = np.ones((2, 2), np.uint8)
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

    # Invert (bitwise NOT)
    img = cv2.bitwise_not(img)

    # Resize to fixed height, maintain aspect ratio
    h, w = img.shape
    new_w = int(w * (target_height / h))
    if new_w <= 0:
        new_w = 1
    img = cv2.resize(img, (new_w, target_height))

    # Optional augmentation (only during training)
    if augment:
        h, w = img.shape
        # Mild augmentation parameters
        angle = np.random.uniform(-2, 2)  # Reduced from 5 to 2 degrees
        downscale = np.random.uniform(0.9, 1.0)  # Reduced from 0.8-0.9 to 0.95-1.0
        
        # Rotation
        center = (w // 2, h // 2)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, mat, (w, h), borderValue=0)  # Black padding for inverted images
        
        # Slight downscaling with padding
        if downscale < 1.0:
            new_w_aug = int(w * downscale)
            new_h_aug = int(h * downscale)
            if new_w_aug > 0 and new_h_aug > 0:
                small = cv2.resize(img, (new_w_aug, new_h_aug), interpolation=cv2.INTER_AREA)
                img = np.full((h, w), 0, dtype=np.uint8)  # Black background for inverted images
                x = (w - new_w_aug) // 2
                y = (h - new_h_aug) // 2
                img[y:y+new_h_aug, x:x+new_w_aug] = small
        
        # Mild dilation (slight thickening)
        if np.random.random() < 0.3:  # Only 30% of the time
            dilate_kernel = np.ones((2, 2), np.uint8)
            img = cv2.dilate(img, dilate_kernel, iterations=1)

    # Get final dimensions
    h, w = img.shape
    new_w = w

    # Pad to minimum width if specified (ensures CTC has enough sequence length)
    if min_width is not None and new_w < min_width:
        # Create black (0) padded image
        padded = np.full((target_height, min_width), 0, dtype=np.uint8)
        # Place original image on the left
        padded[:, :new_w] = img
        img = padded
        new_w = min_width

    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # Add channel dimension [1, H, W]
    img = np.expand_dims(img, axis=0)

    return img, new_w

def preprocess_image(img, target_height=128, target_width=1024, augment=False):
    """
    Apply preprocessing pipeline to an image for HTR (matches Flor et al. original).
    
    Args:
        img: Input image (PIL Image or numpy array)
        target_height: Target height (default: 128)
        target_width: Target width (default: 1024)
        augment: If True, apply data augmentation (rotation, scaling, etc.)
    
    Returns:
        Preprocessed image as float32 numpy array [1, H, W] normalized to [0, 1]
        and the final width (always target_width)
    """
    # Convert PIL to NumPy if needed
    if not isinstance(img, np.ndarray):
        img = np.array(img)

    # Convert RGB to grayscale if needed
    if len(img.shape) == 3:
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    
    # Detect background color (most common pixel value)
    u, i = np.unique(np.array(img).flatten(), return_inverse=True)
    background = int(u[np.argmax(np.bincount(i))])
    
    # Calculate scale factor to fit within target dimensions
    h, w = img.shape
    f = max((w / target_width), (h / target_height))
    
    # Resize to fit within target size
    new_size = (max(min(target_width, int(w / f)), 1), 
                max(min(target_height, int(h / f)), 1))
    img = cv2.resize(img, new_size)
    
    # Optional augmentation (only during training)
    if augment:
        h_aug, w_aug = img.shape
        # Augmentation parameters (matching original paper)
        rotation = np.random.uniform(-1.5, 1.5)  # ±1.5°
        scale = np.random.uniform(1 - 0.05, 1)   # 0.95-1.0
        height_shift = np.random.uniform(-0.025, 0.025)  # ±2.5%
        width_shift = np.random.uniform(-0.05, 0.05)     # ±5%
        
        # Apply transformations
        trans_map = np.float32([[1, 0, width_shift * w_aug], 
                                [0, 1, height_shift * h_aug]])
        rot_map = cv2.getRotationMatrix2D((w_aug // 2, h_aug // 2), rotation, scale)
        
        # Combine transformations
        trans_map_aff = np.r_[trans_map, [[0, 0, 1]]]
        rot_map_aff = np.r_[rot_map, [[0, 0, 1]]]
        affine_mat = rot_map_aff.dot(trans_map_aff)[:2, :]
        
        img = cv2.warpAffine(img, affine_mat, (w_aug, h_aug), 
                            flags=cv2.INTER_NEAREST, borderValue=background)
    
    # Create target canvas with background color and place image
    target = np.ones([target_height, target_width], dtype=np.uint8) * background
    target[0:new_size[1], 0:new_size[0]] = img
    
    # Use the target image directly (no transpose needed for PyTorch)
    img = target
    
    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # Add channel dimension [1, H, W]
    img = np.expand_dims(img, axis=0)

    return img, target_width


def show_preprocessed_image(img, target_height=32, transcription=None, wait=True, augment=False):
    """
    Visualize the preprocessed image using OpenCV.
    Args:
        img: Input image (PIL or np.ndarray)
        target_height: Height to resize to (default: 32)
        transcription: Ground truth transcription to display (printed to console)
        wait: If True, waits for key press to close window
        augment: If True, apply data augmentation
    """
    # processed, _ = preprocess_image(img, target_height, augment=augment)
    processed, _ = preprocess_image(img, target_height)
    # Remove channel dimension and scale to [0,255] for display
    disp_img = (processed.squeeze() * 255).astype(np.uint8)
    
    # Print transcription to console with proper UTF-8 encoding
    if transcription is not None:
        print(f"Transcription: {transcription}")
    
    cv2.imshow("Preprocessed Image", disp_img)
    if wait:
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    from datasets import load_dataset

    # Load a sample image from a HuggingFace dataset
    dataset = load_dataset(
        #"Riksarkivet/goteborgs_poliskammare_fore_1900_lines", split="train"          # 59.3 GB
        #"Riksarkivet/svea_hovratt_lines", split="train"                              # 6.61 GB
        #"Riksarkivet/krigshovrattens_dombocker_lines", split="train"                 # 3.5 GB
        "Riksarkivet/bergskollegium_relationer_och_skrivelser_lines", split="train"  # 11 GB
        #"Riksarkivet/frihetstidens_utskottshandlingar_lines", split="train"          # 1.84 GB
        #"Riksarkivet/carl_fredrik_pahlmans_resejournaler_lines", split="train"       # 1.41 GB
        #"Riksarkivet/trolldomskommissionen_lines", split="train"                     # 6.53 GB
        #"Riksarkivet/gota_hovratt_lines", split="train"                              # 487 MB
        #"Riksarkivet/bergmastaren_i_nora_htr_lines", split="train"                   # 949 MB
        #"Riksarkivet/alvsborgs_losen_lines", split="train"                           # 677 MB
        #"Riksarkivet/jonkopings_radhusratt_och_magistrat_lines", split="train"       # 123 MB
        )
    for i in range(5):
        sample = dataset[i]
        img = sample['image']
        transcription = sample['transcription']
        print(f"\n=== Sample {i} ===")
        show_preprocessed_image(img, target_height=128, transcription=transcription, augment=True)