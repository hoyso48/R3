#!/usr/bin/env python3
"""
Calculate BCE loss weights for PianoVAM dataset.

This script calculates the positive/negative ratios for each note in the
dataset, which are used as weights in the BCE loss function to handle
class imbalance.

Usage:
    python calculate_weights.py \
        --dataset_dir /path/to/processed_pianovam/train \
        --output_file /path/to/pianovam_weights.py
"""

import argparse
import sys
from pathlib import Path

# Add ppan to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "ppan"))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ppan.dataset import PPANDataset, DatasetConfig, DefaultVideoProcessor


def calculate_weights(dataset_dir: str, batch_size: int = 32, num_workers: int = 4):
    """
    Calculate positive/negative ratios for onset and frame labels.
    
    Returns:
        onset_ratio: Tensor of shape (88,) with neg/pos ratios for onsets
        frame_ratio: Tensor of shape (88,) with neg/pos ratios for frames
    """
    conf = DatasetConfig(
        video_processor=DefaultVideoProcessor(),
        output_map={"vid": "vid", "frames": "frames", "onsets": "onsets"},
        stride=1,
        window_size=1,
        lenience=1,
        shared_dict=None,
        max_samples=None
    )
    
    ds = PPANDataset(root=Path(dataset_dir), config=conf)
    dataloader = DataLoader(
        ds, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    n_batch = len(dataloader)
    
    # Accumulators for positive and negative counts
    sum_p_onset = torch.zeros(88)
    sum_p_frame = torch.zeros(88)
    sum_n_onset = torch.zeros(88)
    sum_n_frame = torch.zeros(88)
    
    print(f"Processing {len(ds)} samples in {n_batch} batches...")
    
    for batch in tqdm(dataloader, desc="Calculating weights"):
        # Positive: label > 0.5 (accounting for label smoothing with 0.5 values)
        # Negative: label < 0.5
        sum_p_onset += (batch["onsets"] > 0.4).float().sum(dim=0)
        sum_p_frame += (batch["frames"] > 0.4).float().sum(dim=0)
        sum_n_onset += (batch["onsets"] < 0.4).float().sum(dim=0)
        sum_n_frame += (batch["frames"] < 0.4).float().sum(dim=0)
    
    # Calculate ratios (negative / positive)
    # Add small epsilon to avoid division by zero
    eps = 1e-6
    onset_ratio = sum_n_onset / (sum_p_onset + eps)
    frame_ratio = sum_n_frame / (sum_p_frame + eps)
    
    # Handle infinite values (notes that never appear)
    onset_ratio[torch.isinf(onset_ratio)] = float('inf')
    frame_ratio[torch.isinf(frame_ratio)] = float('inf')
    
    return onset_ratio, frame_ratio


def format_tensor_for_python(tensor: torch.Tensor, name: str) -> str:
    """Format a tensor as Python code."""
    values = tensor.tolist()
    
    # Format with scientific notation where appropriate
    formatted_values = []
    for v in values:
        if v == float('inf'):
            formatted_values.append("torch.inf")
        elif abs(v) >= 1000 or (abs(v) < 0.01 and v != 0):
            formatted_values.append(f"{v:.4e}")
        else:
            formatted_values.append(f"{v:.4f}")
    
    # Create rows of 6 values each for readability
    rows = []
    for i in range(0, len(formatted_values), 6):
        row = formatted_values[i:i+6]
        rows.append("    " + ", ".join(row) + ",")
    
    return f"{name} = torch.tensor([\n" + "\n".join(rows) + "\n])"


def main():
    parser = argparse.ArgumentParser(
        description="Calculate BCE loss weights for PianoVAM dataset"
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Path to preprocessed dataset directory (e.g., processed_pianovam/train)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Output Python file for weights (default: print to stdout)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for processing (default: 32)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers (default: 4)"
    )
    
    args = parser.parse_args()
    
    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    
    print(f"Calculating weights from: {dataset_dir}")
    
    onset_ratio, frame_ratio = calculate_weights(
        str(dataset_dir),
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    print("\nRaw onset ratios (neg/pos):")
    print(onset_ratio)
    print("\nRaw frame ratios (neg/pos):")
    print(frame_ratio)
    
    # Apply same scaling as in model.py
    # Rescale to reasonable range to avoid unstable training
    frame_weights = ((frame_ratio / frame_ratio[frame_ratio != float('inf')].min()).clamp(1, 3) + 1)
    onset_weights = ((onset_ratio / onset_ratio[onset_ratio != float('inf')].min()).clamp(1, 3) + 2)
    
    print("\nScaled onset weights:")
    print(onset_weights)
    print("\nScaled frame weights:")
    print(frame_weights)
    
    # Generate Python code
    output_code = f'''"""
BCE loss weights for PianoVAM dataset.

Generated by calculate_weights.py
These weights are the negative/positive ratios for each note, 
rescaled to be in a reasonable range for training stability.

Usage:
    from pianovam_weights import PIANOVAM_ONSET_WEIGHTS, PIANOVAM_FRAME_WEIGHTS
"""

import torch

# Raw negative/positive ratios
{format_tensor_for_python(onset_ratio, "PIANOVAM_ONSET_WEIGHTS_RAW")}

{format_tensor_for_python(frame_ratio, "PIANOVAM_FRAME_WEIGHTS_RAW")}

# Scaled weights for BCE loss (used during training)
# Onset weights: ((raw / min).clamp(1, 3) + 2) -> range [3, 5]
# Frame weights: ((raw / min).clamp(1, 3) + 1) -> range [2, 4]
{format_tensor_for_python(onset_weights, "PIANOVAM_ONSET_WEIGHTS")}

{format_tensor_for_python(frame_weights, "PIANOVAM_FRAME_WEIGHTS")}
'''
    
    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(output_code)
        print(f"\nWeights saved to: {output_path}")
    else:
        print("\n" + "="*60)
        print("Generated Python code:")
        print("="*60)
        print(output_code)


if __name__ == "__main__":
    main()

