# R3 (PPAN) vs PianoVAM Adaptation: Detailed Comparison

> **Purpose**: This document describes the **similarities** and **differences** between the original R3/PPAN implementation and the adaptation for the PianoVAM dataset.

---

## 📊 Summary Table

| Aspect | R3 (Original) | PianoVAM Adaptation |
|--------|---------------|---------------------|
| **Dataset Format** | Rach3, PianoYT, MidiTest | PianoVAM_v1.0 |
| **Metadata Source** | `*_bounding_boxes.json` + `dataset.csv` | `metadata_v2.json` |
| **Bounding Box Type** | Rectangle (y1, y2, x1, x2) | Quadrilateral (4 corner points) |
| **Perspective Transform** | Simple crop + rotate | Full perspective warp (cv2.getPerspectiveTransform) |
| **Crop Resolution** | 122 × 720 (H×W) | 122 × 720 (H×W) ← **Same** |
| **Final Model Resolution** | 64 × 784 (H×W) | 64 × 784 (H×W) ← **Same** |
| **Bottom Margin** | None (0 pixels) | **Optional** (configurable) |
| **Input FPS** | Variable (30~60fps) | 60fps → **30fps** (resampled) |
| **Target FPS** | 30fps | 30fps ← **Same** |
| **HDF5 Structure** | Single `r3s_processed.hdf5` | Per-split `pianovam_processed.hdf5` |
| **Frame Encoding** | JPEG (via torchvision.encode_jpeg) | JPEG (via cv2.imencode) |
| **MIDI Format** | `.midi` | `.mid` → copied as `.midi` |
| **Class Weights** | Hardcoded (from R3X dataset) | **Must be recalculated** for PianoVAM |
| **YOLO Detection** | Used for BB detection | **Not needed** (metadata provides points) |

---

## 🔵 What Stays THE SAME

### 1. Model Architecture
```
✅ Vision Transformer (ViT-S/ViT-B) backbone from VideoMAE2
✅ Dual-head output: Onset prediction + Frame prediction
✅ 88 piano keys × 2 (onset + frame) = 176 output classes
```

### 2. Model Input Specifications
```
✅ model_resolution = (64, 784)       # H × W after final resize
✅ model_crop_resolution = (122, 720) # H × W before final resize
✅ fps = 30                           # Temporal resolution
✅ num_labels = 88                    # Piano keys
✅ model_no_frames = 6                # Frames per input window (default)
✅ frame_stride = 1                   # Stride between frames
```

### 3. Training Pipeline
```
✅ HuggingFace Trainer / Accelerate for distributed training
✅ Weighted BCE loss for handling class imbalance
✅ Data augmentation options (grayscale, jitter, rotation, etc.)
✅ mir_eval for evaluation metrics
✅ wandb for experiment tracking
```

### 4. HDF5 Data Structure (Per Video)
```
✅ Group: <video_name>
   └── Dataset: "frames" (variable-length JPEG bytes)
✅ MIDI file: <video_name>.midi
✅ Duration file: <video_name>_video_details.txt
```

### 5. Loss Function
```
✅ Weighted Binary Cross-Entropy (BCE)
✅ Separate weights for onset and frame predictions
✅ Weight clamping to [1, 3] range for stability
```

---

## 🔴 What is DIFFERENT

### 1. Dataset Metadata & Bounding Box Format

**R3 (Original):**
```json
// r3s_bounding_boxes.json
{
  "session_001_split_0": {
    "y1": 150, "y2": 272, "x1": 0, "x2": 720,
    "rot_angle": 0.5
  }
}
```
- Uses **rectangular bounding box** (y1, y2, x1, x2)
- Includes **rotation angle** for correction

**PianoVAM Adaptation:**
```json
// metadata_v2.json
{
  "0": {
    "record_time": "20230101_120000",
    "split": "train",
    "Point_LT": "100, 50",
    "Point_RT": "1820, 60",
    "Point_LB": "80, 250",
    "Point_RB": "1840, 260"
  }
}
```
- Uses **4 corner points** defining a quadrilateral
- Points can define any trapezoidal/skewed region
- Split info included in metadata

### 2. Perspective Transform Method

**R3 (Original):**
```python
# ppan/preprocessor.py - Simple crop and rotate
# 1. Apply rotation correction
# 2. Crop using rectangular bounding box
# 3. Resize to target resolution
```

**PianoVAM Adaptation:**
```python
# pianovam_scripts/preprocess_pianovam.py
src_pts = np.array([pt_lt, pt_rt, pt_rb, pt_lb], dtype=np.float32)
dst_pts = np.array([
    [0, 0],
    [target_width - 1, 0],
    [target_width - 1, target_height - 1],
    [0, target_height - 1]
], dtype=np.float32)

M = cv2.getPerspectiveTransform(src_pts, dst_pts)
warped = cv2.warpPerspective(frame, M, (target_width, target_height))
```
- Uses **full perspective transformation**
- Maps arbitrary quadrilateral to rectangle
- More flexible for varied camera angles

### 3. Bottom Margin Handling

**R3 (Original):**
```
No explicit bottom margin - crops exactly at keyboard bounds
```

**PianoVAM Adaptation:**
```python
# In create_multimodal_h5.py (reference implementation)
src_pts_list = [
    pt_lt, 
    pt_rt, 
    [pt_rb[0], pt_rb[1] + args.bottom_margin],  # Extended!
    [pt_lb[0], pt_lb[1] + args.bottom_margin]   # Extended!
]
# Default bottom_margin = 100 pixels
```
- **Optional bottom margin** to include hand area below keyboard
- Extends source quadrilateral downward before transform
- `preprocess_pianovam.py` keeps this at **0** by default to match R3

### 4. HDF5 File Organization

**R3 (Original):**
```
output_dir/
├── train/
│   ├── r3s_processed.hdf5      # ALL training videos in ONE file
│   ├── session_001.midi
│   ├── session_001_video_details.txt
│   └── ...
└── test/
    ├── r3s_processed.hdf5      # ALL test videos in ONE file
    └── ...
```

**PianoVAM Adaptation:**
```
output_dir/
├── train/
│   ├── pianovam_processed.hdf5  # Per-split HDF5 file
│   ├── 20230101_120000.midi
│   ├── 20230101_120000_video_details.txt
│   └── ...
├── valid/
│   └── pianovam_processed.hdf5
└── test/
    └── pianovam_processed.hdf5
```
- Separate HDF5 file **per split** (train/valid/test)
- Same internal structure within each HDF5

### 5. Frame Rate Handling

**R3 (Original):**
```python
# Assumes videos are already at 30fps or handles via NVIDIA DALI
dataset_max_framerate = 30
```

**PianoVAM Adaptation:**
```python
# preprocess_pianovam.py
# PianoVAM videos are typically 60fps
original_fps = cap.get(cv2.CAP_PROP_FPS)  # Usually 60
skip_interval = max(1, round(original_fps / TARGET_FPS))  # 60/30 = 2

# Process every 2nd frame
if frame_idx % skip_interval == 0:
    # ... process frame
```
- **Explicit downsampling** from 60fps to 30fps
- Every 2nd frame is extracted

### 6. Class Weights (⚠️ CRITICAL DIFFERENCE)

**R3 (Original) - Hardcoded:**
```python
# ppan/model.py - Calculated from R3X training set
ONSET_WEIGHTS = torch.tensor([
    2.8450e+05, 8.4695e+03, 2.9427e+04, ...  # 88 values
])
FRAME_WEIGHTS = torch.tensor([
    1.4224e+05, 1.1331e+03, 2.9522e+03, ...  # 88 values
])

# Then rescaled:
FRAME_WEIGHTS = ((FRAME_WEIGHTS / FRAME_WEIGHTS.min()).clamp(1, 3) + 1).tolist()
ONSET_WEIGHTS = ((ONSET_WEIGHTS / ONSET_WEIGHTS.min()).clamp(1, 3) + 2).tolist()
```

**PianoVAM Adaptation - Must Recalculate:**
```python
# pianovam_scripts/calculate_weights.py
# Iterates through PianoVAM data to compute:
# 1. Count positive samples (note ON) per key
# 2. Count negative samples (note OFF) per key
# 3. Calculate: weight = neg_count / pos_count
# 4. Apply same clamping: (weight / weight.min()).clamp(1, 3) + offset
```
- **Dataset-dependent** - MUST be recalculated for PianoVAM
- Different note distribution = different optimal weights

### 7. Bounding Box Detection

**R3 (Original):**
```python
# ppan/render_dataset.py
from ultralytics import YOLO
model = YOLO(yolo_model_checkpoint)
pred = model.predict(source=str(video), stream=True, vid_stride=5)
# Uses YOLO to detect keyboard bounding box
```

**PianoVAM Adaptation:**
```python
# Not needed! PianoVAM metadata already provides corner points
pt_lt = parse_point(record["Point_LT"])
pt_rt = parse_point(record["Point_RT"])
pt_lb = parse_point(record["Point_LB"])
pt_rb = parse_point(record["Point_RB"])
```
- **No YOLO required** - metadata provides pre-annotated points

### 8. Data Loading (utils.py)

**R3 (Original):**
```python
# Loads from multiple dataset sources
def load_all_data(rach3_s_dir, rach3_x_dir, pianoyt_dir, miditest_dir):
    # Each dataset has its own loader function
    test, train = load_rach3(rach3_s_dir, "r3s")
    pianoyt_test, pianoyt_train = load_pianoyt(pianoyt_dir)
    # ...
```

**PianoVAM Adaptation:**
```python
# Single metadata file for all splits
def load_pianovam(pianovam_dir):
    metadata = load_metadata(pianovam_dir / "metadata_v2.json")
    for record_time, record in metadata.items():
        split = record.get("split")  # train/valid/test
        # Create Sample objects
```

### 9. Split Handling

**R3 (Original):**
```
Splits defined by directory structure:
├── train/
└── test/
```

**PianoVAM Adaptation:**
```
Splits defined in metadata:
{
  "split": "train"  // or "valid", "test", "ext-train", "special(blurry)", etc.
}
```
- `ext-train` → merged into `train`
- `special(blurry)`, `special(4hands)` → excluded

---

## 📝 Configuration Changes Required

### Environment Variables (`pianovam.env`)
```bash
# Dataset paths
PPAN_PIANOVAM_DIR=/path/to/PianoVAM_v1.0
PPAN_PROCESSED_DATASET_DIR=/path/to/processed_pianovam

# HDF5 filename (different from default)
PPAN_HDF5_FILENAME=pianovam_processed.hdf5

# Resolution (should match preprocessing)
PPAN_TRAIN_IMAGE_SIZE="(64, 784)"
```

### model.py Modifications
The class weights in `ppan/model.py` need to be updated after running `calculate_weights.py` on the PianoVAM dataset.

---

## ⚠️ Important Notes

1. **NEVER use R3 weights for PianoVAM training** - The class distribution is different!

2. **Bottom margin is a user choice**:
   - R3 default: 0 (no margin)
   - Your AVAPT setup: 100 pixels
   - Choose based on whether hand visibility helps your model

3. **Frame encoding quality**:
   - R3: JPEG via `torchvision.encode_jpeg` (default quality)
   - PianoVAM: JPEG via `cv2.imencode` with quality=95

4. **Grayscale conversion**:
   - R3: Optional (via augmentation)
   - PianoVAM preprocessing: Optional (via `--no_greyscale` flag)
   - Model input: `model_no_channels = 3` (RGB expected by default)

---

## 🔧 Migration Checklist

- [x] Create `preprocess_pianovam.py` for perspective transform
- [x] Create `calculate_weights.py` for class weight computation
- [x] Update `config.py` with configurable HDF5 filename
- [x] Create `run_pianovam.sh` automation script
- [ ] **Run weight calculation on full PianoVAM dataset**
- [ ] **Update `model.py` with calculated weights**
- [ ] Verify preprocessing output matches expected format
- [ ] Run training and evaluate results

