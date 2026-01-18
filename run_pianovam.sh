#!/bin/bash
# =============================================================================
# Run R3/ppan on PianoVAM Dataset
# =============================================================================
# 
# This script handles the full pipeline:
#   1. Preprocessing: Convert PianoVAM videos to ppan format
#   2. Weights: Calculate BCE loss weights for PianoVAM
#   3. Training: Train the ppan model on PianoVAM
#   4. Evaluation: Evaluate the trained model
#
# Usage:
#   ./run_pianovam.sh [command] [options]
#
# Commands:
#   preprocess  - Run preprocessing only
#   weights     - Calculate BCE loss weights only
#   train       - Run training only
#   evaluate    - Run evaluation only
#   all         - Run full pipeline (preprocess -> weights -> train -> evaluate)
#
# Options:
#   --debug     - Debug mode: process only 1 sample per split
#   --config    - Path to config file (default: configs/pianovam.env)
#   --help      - Show this help message
#
# =============================================================================

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_CONFIG="${SCRIPT_DIR}/configs/pianovam.env"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# =============================================================================
# Helper Functions
# =============================================================================

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

show_help() {
    head -40 "$0" | tail -35
    exit 0
}

load_env_file_if_unset() {
    local env_file="$1"
    if [ ! -f "$env_file" ]; then
        log_warn "Config file not found: $env_file"
        log_warn "Using environment variables only"
        return 0
    fi
    log_info "Loading config from: $env_file (won't override existing env vars)"
    # We intentionally do NOT `source` directly because that overwrites already-exported
    # environment variables passed by the caller. Precedence we want:
    # CLI/env overrides > config defaults.
    while IFS= read -r line || [ -n "$line" ]; do
        # Skip empty lines and comments
        [[ -z "$line" ]] && continue
        [[ "$line" =~ ^[[:space:]]*# ]] && continue
        # Only handle simple KEY=VALUE assignments (common .env format)
        if [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)= ]]; then
            local key="${BASH_REMATCH[1]}"
            # If the variable is already set in the environment, keep it.
            if [[ -n "${!key+x}" ]]; then
                continue
            fi
            # Evaluate/export this assignment (supports quotes and ${VAR} expansions).
            eval "export $line"
        fi
    done < "$env_file"
}

activate_conda() {
    # Use PPAN_CONDA_ENV from config or default to hoyso_ml
    local env_name="${PPAN_CONDA_ENV:-hoyso_ml}"
    log_info "Activating conda environment: ${env_name}"
    
    # Initialize conda for bash if not already done
    if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/anaconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
        source "/opt/conda/etc/profile.d/conda.sh"
    else
        log_warn "Could not find conda.sh, trying direct activation"
    fi
    
    conda activate "${env_name}" || {
        log_error "Failed to activate conda environment: ${env_name}"
        log_error "Make sure the environment exists: conda create -n ${env_name}"
        exit 1
    }
    
    log_info "Conda environment activated successfully"
}

check_requirements() {
    log_info "Checking requirements..."
    
    # Check Python
    if ! command -v python3 &> /dev/null; then
        log_error "Python 3 is required but not found"
        exit 1
    fi
    
    # Check ffprobe (for video processing)
    if ! command -v ffprobe &> /dev/null; then
        log_error "ffprobe is required but not found (install ffmpeg)"
        exit 1
    fi
    
    # Check for required Python packages
    python3 -c "import cv2, h5py, numpy, torch, tqdm" 2>/dev/null || {
        log_error "Required Python packages not found. Install with:"
        log_error "  pip install opencv-python h5py numpy torch tqdm"
        exit 1
    }
    
    log_info "All requirements satisfied"
}

# =============================================================================
# Pipeline Steps
# =============================================================================

run_preprocess() {
    log_info "Starting preprocessing..."
    
    local debug_flag=""
    if [ "$DEBUG_MODE" = "1" ]; then
        debug_flag="--debug"
        log_warn "Debug mode enabled: processing only 1 sample per split"
    fi
    
    python3 "${SCRIPT_DIR}/pianovam_scripts/preprocess_pianovam.py" \
        --pianovam_dir "${PPAN_PIANOVAM_DIR}" \
        --output_dir "${PPAN_PROCESSED_DATASET_DIR}" \
        --target_width "${PPAN_PREPROCESS_TARGET_WIDTH:-720}" \
        --target_height "${PPAN_PREPROCESS_TARGET_HEIGHT:-122}" \
        $debug_flag
    
    log_info "Preprocessing complete!"
}

run_weights() {
    log_info "Calculating BCE loss weights..."
    
    local train_dir="${PPAN_PROCESSED_DATASET_DIR}/train"
    local output_file="${SCRIPT_DIR}/pianovam_scripts/pianovam_weights.py"
    
    if [ ! -d "$train_dir" ]; then
        log_error "Training data not found at: $train_dir"
        log_error "Run preprocessing first: ./run_pianovam.sh preprocess"
        exit 1
    fi
    
    # Update ppan config to use PianoVAM HDF5 filename
    export PPAN_HDF5_FILENAME="${PPAN_HDF5_FILENAME:-pianovam_processed.hdf5}"
    
    python3 "${SCRIPT_DIR}/pianovam_scripts/calculate_weights.py" \
        --dataset_dir "$train_dir" \
        --output_file "$output_file" \
        --batch_size 32 \
        --num_workers "${PPAN_DATASET_NO_WORKERS:-4}"
    
    log_info "Weights saved to: $output_file"
}

run_train() {
    log_info "Starting training..."
    
    # Check if preprocessed data exists
    if [ ! -d "${PPAN_PROCESSED_DATASET_DIR}/train" ]; then
        log_error "Preprocessed training data not found"
        log_error "Run preprocessing first: ./run_pianovam.sh preprocess"
        exit 1
    fi
    
    # Create output directory
    mkdir -p "${PPAN_OUTPUT_DIR}"
    
    # Set environment variables for ppan
    export PPAN_HDF5_FILENAME="${PPAN_HDF5_FILENAME:-pianovam_processed.hdf5}"
    
    # Build training arguments (using ppan CLI argument format with dashes)
    local train_args=""
    
    if [ -n "${PPAN_FINETUNE_NO_EPOCHS}" ]; then
        train_args="$train_args --no-epochs ${PPAN_FINETUNE_NO_EPOCHS}"
    fi
    if [ -n "${PPAN_FINETUNE_BATCH_SIZE}" ]; then
        train_args="$train_args --batch-size ${PPAN_FINETUNE_BATCH_SIZE}"
    fi
    if [ -n "${PPAN_FINETUNE_LR}" ]; then
        train_args="$train_args --learning-rate ${PPAN_FINETUNE_LR}"
    fi
    if [ "${PPAN_FINETUNE_AUG_GRAYSCALE}" = "true" ]; then
        train_args="$train_args --grayscale true"
    fi
    if [ "${PPAN_FINETUNE_AUG_SPATIAL_JITTER}" = "true" ]; then
        train_args="$train_args --spatial-jitter true"
    fi
    if [ "${PPAN_FINETUNE_AUG_RAND_ROTATE}" = "true" ]; then
        train_args="$train_args --rand-rotate true"
    fi
    if [ "${PPAN_FINETUNE_AUG_COLOR_JITTER}" = "true" ]; then
        train_args="$train_args --color-jitter true"
    fi
    if [ "${PPAN_FINETUNE_AUG_GAUSSIAN_NOISE}" = "true" ]; then
        train_args="$train_args --gaussian-noise true"
    fi
    if [ -n "${PPAN_FINETUNE_DROP_PATH}" ]; then
        train_args="$train_args --drop-path ${PPAN_FINETUNE_DROP_PATH}"
    fi
    if [ -n "${PPAN_FINETUNE_OPTIMIZER}" ]; then
        train_args="$train_args --optimizer ${PPAN_FINETUNE_OPTIMIZER}"
    fi
    if [ -n "${PPAN_FINETUNE_WEIGHT_DECAY}" ]; then
        train_args="$train_args --weight-decay ${PPAN_FINETUNE_WEIGHT_DECAY}"
    fi
    if [ -n "${PPAN_FINETUNE_WARMUP_RATIO}" ]; then
        train_args="$train_args --warmup-ratio ${PPAN_FINETUNE_WARMUP_RATIO}"
    fi
    if [ -n "${PPAN_FINETUNE_EVAL_EVERY}" ]; then
        train_args="$train_args --eval-every ${PPAN_FINETUNE_EVAL_EVERY}"
    fi
    if [ -n "${PPAN_FINETUNE_SAVE_EVERY}" ]; then
        train_args="$train_args --save-every ${PPAN_FINETUNE_SAVE_EVERY}"
    fi
    
    # Override epochs in debug mode
    if [ "$DEBUG_MODE" = "1" ]; then
        train_args="$train_args --no-epochs 1"
        log_warn "Debug mode: limiting to 1 epoch"
    fi
    
    log_info "Training with args: $train_args"
    
    # Install ppan package
    pip install -e "${PPAN_REPO_ROOT}" --quiet
    
    # Run training (ppan uses 'train' command)
    python3 -m ppan train \
        --dataset-dir "${PPAN_PROCESSED_DATASET_DIR}" \
        --output-dir "${PPAN_OUTPUT_DIR}" \
        $train_args
    
    log_info "Training complete!"
    log_info "Checkpoints saved to: ${PPAN_OUTPUT_DIR}"
}

run_evaluate() {
    log_info "Starting evaluation..."
    
    # Check if model checkpoint exists
    if [ ! -d "${PPAN_OUTPUT_DIR}" ]; then
        log_error "Model checkpoint directory not found: ${PPAN_OUTPUT_DIR}"
        log_error "Run training first: ./run_pianovam.sh train"
        exit 1
    fi
    
    # Find latest checkpoint
    local checkpoint=$(find "${PPAN_OUTPUT_DIR}" -name "checkpoint-*" -type d | sort -V | tail -1)
    if [ -z "$checkpoint" ]; then
        log_error "No checkpoint found in: ${PPAN_OUTPUT_DIR}"
        exit 1
    fi
    
    log_info "Using checkpoint: $checkpoint"
    
    # Set environment variables
    export PPAN_HDF5_FILENAME="${PPAN_HDF5_FILENAME:-pianovam_processed.hdf5}"
    
    # Install ppan package
    pip install -e "${PPAN_REPO_ROOT}" --quiet
    
    # Run evaluation
    python3 -m ppan evaluate \
        --model-checkpoint "$checkpoint" \
        --processed-dataset-dir "${PPAN_PROCESSED_DATASET_DIR}" \
        --processed-split "${PPAN_EVAL_PROCESSED_SPLIT:-test}" \
        --preds-output "${PPAN_EVAL_PREDS_OUTPUT:-./pianovam_preds.pkl}" \
        --midi-output "${PPAN_EVAL_MIDI_OUTPUT:-./pianovam_midi_preds/}" \
        --batch-size "${PPAN_EVAL_BATCH_SIZE:-16}"
    
    log_info "Evaluation complete!"
}

# =============================================================================
# Main Entry Point
# =============================================================================

main() {
    local command=""
    local config_file="${DEFAULT_CONFIG}"
    DEBUG_MODE=0
    
    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            preprocess|weights|train|evaluate|all)
                command="$1"
                shift
                ;;
            --debug)
                DEBUG_MODE=1
                shift
                ;;
            --config)
                config_file="$2"
                shift 2
                ;;
            --help|-h)
                show_help
                ;;
            *)
                log_error "Unknown option: $1"
                show_help
                ;;
        esac
    done
    
    # Check if command provided
    if [ -z "$command" ]; then
        log_error "No command specified"
        show_help
    fi
    
    # Load configuration
    load_env_file_if_unset "$config_file"
    
    # Set debug mode from env if not set via flag
    if [ "${PPAN_DEBUG}" = "1" ]; then
        DEBUG_MODE=1
    fi
    
    # Activate conda environment
    activate_conda
    
    # Check requirements
    check_requirements
    
    # Print configuration summary
    log_info "Configuration:"
    log_info "  PianoVAM Dir: ${PPAN_PIANOVAM_DIR:-<not set>}"
    log_info "  Output Dir: ${PPAN_PROCESSED_DATASET_DIR:-<not set>}"
    log_info "  Debug Mode: ${DEBUG_MODE}"
    
    # Run command(s)
    case $command in
        preprocess)
            run_preprocess
            ;;
        weights)
            run_weights
            ;;
        train)
            run_train
            ;;
        evaluate)
            run_evaluate
            ;;
        all)
            log_info "Running full pipeline..."
            run_preprocess
            run_weights
            run_train
            run_evaluate
            log_info "Full pipeline complete!"
            ;;
    esac
}

main "$@"

