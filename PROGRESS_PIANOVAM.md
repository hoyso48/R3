# Progress: Training R3/ppan on PianoVAM

## Status Summary

| Phase | Status | Last Updated |
|-------|--------|--------------|
| Planning | ✅ Complete | 2026-01-03 |
| Preprocessing Script | ✅ Complete | 2026-01-03 |
| Weight Calculation | ✅ Complete | 2026-01-03 |
| Environment Config | ✅ Complete | 2026-01-03 |
| Main Script | ✅ Complete | 2026-01-03 |
| Debug Mode | ✅ Complete | 2026-01-03 |
| **Comparison Doc** | ✅ Complete | 2026-01-03 |

## Detailed Progress

### Phase 1: Planning ✅
- [x] Analyzed R3/ppan codebase structure
- [x] Analyzed PianoVAM dataset structure
- [x] Identified key differences between datasets
- [x] Created PLAN_PIANOVAM.md

### Phase 2: Preprocessing Script ✅
- [x] Create pianovam_scripts/preprocess_pianovam.py
- [x] Implement perspective transform using 4 corner points
- [x] Implement 60fps → 30fps downsampling
- [x] Implement HDF5 saving (JPEG-encoded frames)
- [x] Copy MIDI files to output
- [x] Create video_details.txt files
- [x] Support --debug flag

### Phase 3: Weight Calculation ✅
- [x] Create pianovam_scripts/calculate_weights.py
- [x] Adapt from scripts/calculate_weights.py
- [x] Calculate weights on preprocessed PianoVAM
- [x] Generate weight configuration file

### Phase 4: Environment Config ✅
- [x] Create configs/pianovam.env
- [x] Set dataset paths
- [x] Set training hyperparameters
- [x] Add conda environment setting

### Phase 5: Main Script ✅
- [x] Create run_pianovam.sh
- [x] Implement conda environment activation
- [x] Implement preprocessing step
- [x] Implement weight calculation step
- [x] Implement training step
- [x] Implement evaluation step

### Phase 6: Debug Mode ✅
- [x] Add --debug flag to all commands
- [x] Implement single-sample-per-split filtering in preprocessing
- [x] Override epochs to 1 in debug mode

---

## Files Created

```
transcription/R3/
├── PLAN_PIANOVAM.md               # Planning document
├── PROGRESS_PIANOVAM.md           # This progress tracking file
├── COMPARISON_R3_vs_PianoVAM.md   # ⭐ Detailed comparison (original vs adaptation)
├── run_pianovam.sh                # Main executable script
├── configs/
│   └── pianovam.env               # Environment configuration
└── pianovam_scripts/
    ├── preprocess_pianovam.py     # Video/MIDI preprocessing
    └── calculate_weights.py       # BCE loss weight calculation
```

## Modified Files

- `ppan/ppan/config.py` - Made HDF5 filename configurable via `PPAN_HDF5_FILENAME` env var

---

## Quick Start Commands

```bash
# 1. Navigate to R3 directory
cd /home/hoyso/projects/transcription/R3

# 2. (Optional) Edit configuration
vim configs/pianovam.env

# 3. Run full pipeline (debug mode for testing)
./run_pianovam.sh all --debug

# 4. Run full pipeline (production)
./run_pianovam.sh all

# Individual steps:
./run_pianovam.sh preprocess          # Preprocess videos
./run_pianovam.sh weights             # Calculate BCE weights
./run_pianovam.sh train               # Train model
./run_pianovam.sh evaluate            # Evaluate model
```

---

## Issues / Notes

### Note 1: Conda Environment
- Environment name: `r3_ppan` (dedicated environment for R3/PPAN)
- Configurable via `PPAN_CONDA_ENV` in pianovam.env
- Script auto-activates conda before running Python code
- Setup: `./setup_env.sh`

### Note 2: HDF5 Filename
- Default for R3: `r3s_processed.hdf5`
- For PianoVAM: `pianovam_processed.hdf5`
- Configured via `PPAN_HDF5_FILENAME` environment variable

### Note 3: PianoVAM Splits
- Valid splits: `train`, `valid`, `test`, `ext-train` (merged into train)
- Excluded: `special(blurry)`, `special(4hands)`

---

## 🔧 Environment Troubleshooting (Resolved Issues)

### Issue 1: `wandb.Video` Error - `moviepy.editor` Not Found

**Error:**
```
wandb.errors.Error: wandb.Video requires moviepy and imageio...
KeyError: 'moviepy.editor'
```

**Cause:** `moviepy>=2.0` removed the `moviepy.editor` module, but `wandb` still requires it.

**Fix:** Use `moviepy<2.0`
```bash
pip install "moviepy<2.0"
```

---

### Issue 2: `numpy` Version Conflict

**Error:**
```
scipy 1.13.1 requires numpy<2.3,>=1.22.4, but you have numpy 2.4.0
ERROR: ultralytics 8.2.91 has requirement numpy<2.0.0,>=1.23.0
```

**Cause:** Installing `moviepy<2.0` pulled in `numpy>=2.0`, conflicting with other packages.

**Fix:** Pin numpy to `<2.0`
```bash
pip install "numpy>=1.23,<2.0"
```

---

### Issue 3: `partitura` Version Conflict

**Error:**
```
CondaEnvException: Pip failed
rach3datautils requires partitura~=1.4.1, but partitura==1.5.0 was specified
```

**Cause:** `rach3datautils` has a strict version constraint on `partitura`.

**Fix:** Don't specify `partitura` version in `environment.yml`; let `rach3datautils` install its required version.

---

### Issue 4: PyTorch CUDA Not Available (Low GPU Utilization)

**Symptoms:**
- GPU utilization at 0%
- Training steps taking 28s+ (CPU-bound)
- `torch.cuda.is_available()` returns `False`

**Cause:** CPU-only PyTorch was installed instead of CUDA-enabled version.

**Fix:**
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

### Quick Fix Command (All-in-One)

```bash
# Run after environment creation if issues occur
./setup_env.sh --fix

# Or manually:
conda activate r3_ppan
pip install "moviepy<2.0" "numpy>=1.23,<2.0"
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

### Verification Commands

```bash
# Verify all fixes
./setup_env.sh --verify

# Or manually:
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
python -c "from moviepy.editor import VideoClip; print('moviepy.editor OK')"
python -c "import wandb, numpy as np; wandb.Video(np.zeros((5,32,32,3), dtype=np.uint8)); print('wandb.Video OK')"
python -c "import numpy; print(f'numpy: {numpy.__version__}')"
```

---

## 📚 Key Documentation

| Document | Description |
|----------|-------------|
| [COMPARISON_R3_vs_PianoVAM.md](./COMPARISON_R3_vs_PianoVAM.md) | **⭐ Must Read** - Detailed comparison of R3 original vs PianoVAM adaptation |
| [PLAN_PIANOVAM.md](./PLAN_PIANOVAM.md) | Implementation plan and architecture decisions |

---

## Next Steps (Optional)

1. Test preprocessing on full dataset
2. Calculate actual weights for PianoVAM
3. Run full training
4. Compare results with original R3 dataset performance
