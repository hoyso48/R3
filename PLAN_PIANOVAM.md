# Plan: Training R3/ppan on PianoVAM Dataset

## Overview

This document outlines the plan to train the R3/ppan visual piano transcription model on the PianoVAM dataset.

## Project Structure

```
transcription/R3/
├── ppan/                          # Original R3 codebase
├── pianovam_scripts/              # NEW: PianoVAM-specific scripts
│   ├── preprocess_pianovam.py     # Preprocessing script
│   ├── calculate_weights.py       # Weight calculation for PianoVAM
│   └── pianovam_utils.py          # Utility functions
├── configs/                       # NEW: Configuration files
│   └── pianovam.env               # Environment configuration
├── run_pianovam.sh                # NEW: Main execution script
├── PLAN_PIANOVAM.md               # This document
└── PROGRESS_PIANOVAM.md           # Progress tracking
```

## Dataset Comparison

| Aspect | R3 Dataset | PianoVAM Dataset |
|--------|-----------|------------------|
| Video FPS | 30 fps (native or downsampled) | 60 fps → need 30fps downsampling |
| Video Resolution | Various → cropped to keyboard | 1920x1080 → crop using Point_* metadata |
| Audio | FLAC | WAV (44100 Hz) |
| MIDI Labels | .midi files | .mid files + .tsv pre-processed labels |
| Metadata | bounding_boxes.json | metadata_v2.json |
| Split Definition | Folder structure (train/test) | "split" field in metadata |

## Key Differences to Handle

### 1. Video Preprocessing
- **R3**: Uses bounding box JSON with y1, y2, x1, x2 format
- **PianoVAM**: Uses Point_LT, Point_RT, Point_RB, Point_LB (4 corner points for perspective transform)
- **Action**: Implement perspective transform using cv2.getPerspectiveTransform

### 2. Frame Rate
- **R3**: 30 fps
- **PianoVAM**: 60 fps
- **Action**: Downsample to 30 fps during preprocessing

### 3. Target Resolution
- **R3/ppan model expects**: 
  - Crop resolution: (122, 720) → model resolution: (64, 784)
- **Action**: Crop keyboard region, then apply same transformations

### 4. Dataset Splits
- **R3**: train/test folder structure
- **PianoVAM metadata_v2.json splits**:
  - `train`: Main training data
  - `valid`: Validation data
  - `test`: Test data
  - `ext-train`: Extended training data (can be merged with train)
  - `special(blurry)`: Blurry videos (exclude)
  - `special(4hands)`: 4-hands performances (exclude or handle separately)

### 5. BCE Loss Weights
- **R3**: Pre-calculated weights in `model.py` (ONSET_WEIGHTS, FRAME_WEIGHTS)
- **Action**: Calculate new weights for PianoVAM using `scripts/calculate_weights.py`

## Implementation Steps

### Phase 1: Preprocessing
1. Parse metadata_v2.json
2. Filter valid samples (exclude "special" splits)
3. For each video:
   - Load video at 60fps
   - Apply perspective transform using 4 corner points
   - Downsample to 30fps
   - Encode frames as JPEG
   - Save to HDF5 file
4. Copy MIDI files to output directory
5. Create video_details.txt with duration info

### Phase 2: Weight Calculation
1. Load preprocessed dataset
2. Calculate positive/negative ratios for each note
3. Generate weight tensors
4. Save to configuration file

### Phase 3: Training
1. Load configuration
2. Initialize model with PianoVAM weights
3. Train using HuggingFace Trainer
4. Log to Weights & Biases

### Phase 4: Evaluation
1. Load trained model checkpoint
2. Run inference on test set
3. Calculate metrics (F-score: framewise, onsetwise, notewise)
4. Save predictions and metrics

## Debug Mode

For quick iteration, a `--debug` flag will:
- Use only 1 sample from each split
- Reduce training epochs to 1
- Skip weight calculation (use default weights)
- Enable verbose logging

## File Formats

### Preprocessed Output Structure
```
processed_pianovam/
├── train/
│   ├── pianovam_processed.hdf5    # Contains all video frames
│   ├── {record_time}.midi         # MIDI files
│   └── {record_time}_video_details.txt
├── test/
│   └── ... (same structure)
└── valid/
    └── ... (same structure)
```

### HDF5 Structure
```
pianovam_processed.hdf5
├── {record_time_1}/
│   └── frames: array of JPEG-encoded frames
├── {record_time_2}/
│   └── frames: ...
└── ...
```

## Environment Variables

```bash
# Dataset paths
PPAN_PIANOVAM_DIR="/path/to/PianoVAM_v1.0"
PPAN_PROCESSED_DATASET_DIR="/path/to/processed_pianovam"
PPAN_OUTPUT_DIR="/path/to/output/checkpoints"

# Training config
PPAN_FINETUNE_NO_EPOCHS=10
PPAN_FINETUNE_BATCH_SIZE=96
PPAN_FINETUNE_LR=1e-3

# Debug mode
PPAN_DEBUG=0  # Set to 1 for debug mode
```

## Timeline / Progress

Track progress in `PROGRESS_PIANOVAM.md`

---

## Notes

- The original R3/ppan code uses `rach3datautils` for data loading, but we'll implement custom loading for PianoVAM
- MIDI loading uses `partitura` library which should work with standard .mid files
- The 4-corner perspective transform in PianoVAM provides better alignment than simple rectangular crops

## References

- R3/ppan paper: "Pay Attention to the Keys: Visual Piano Transcription Using Transformers"
- PianoVAM dataset: metadata_v2.json format
- Original preprocessing: create_multimodal_h5.py from AVAPT project

