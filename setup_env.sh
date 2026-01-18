#!/bin/bash
# =============================================================================
# R3/PPAN Environment Setup Script
# =============================================================================
# 
# This script creates the r3_ppan conda environment and installs the ppan package.
#
# Usage:
#   ./setup_env.sh           # Full setup (create env + install ppan)
#   ./setup_env.sh --update  # Update existing environment
#   ./setup_env.sh --install # Only install ppan (env already exists)
#   ./setup_env.sh --fix     # Fix known dependency issues
#   ./setup_env.sh --verify  # Verify environment is correctly set up
#
# =============================================================================
# KNOWN ISSUES HANDLED BY THIS SCRIPT:
# -----------------------------------------------------------------------------
# 1. moviepy>=2.0: Breaks wandb.Video (removed moviepy.editor)
#    Fix: pip install "moviepy<2.0"
#
# 2. numpy>=2.0: Breaks scipy, rach3datautils, ultralytics
#    Fix: pip install "numpy>=1.23,<2.0"
#
# 3. partitura conflict: rach3datautils needs ~=1.4.1
#    Fix: Don't specify version, let rach3datautils handle it
#
# 4. PyTorch CUDA: May install CPU-only version
#    Fix: Verify and reinstall if needed
# =============================================================================

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="r3_ppan"
ENV_FILE="${SCRIPT_DIR}/environment.yml"
PPAN_DIR="${SCRIPT_DIR}/ppan"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_section() {
    echo ""
    echo -e "${BLUE}======================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}======================================${NC}"
}

# Check if conda is available
check_conda() {
    if ! command -v conda &> /dev/null; then
        log_error "conda not found. Please install Anaconda or Miniconda first."
        exit 1
    fi
    log_info "Conda found: $(conda --version)"
}

# Initialize conda for shell
init_conda() {
    # Source conda.sh if available
    CONDA_BASE=$(conda info --base)
    if [ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]; then
        source "${CONDA_BASE}/etc/profile.d/conda.sh"
    else
        log_error "Cannot find conda.sh. Please ensure conda is properly installed."
        exit 1
    fi
}

# Create the conda environment
create_env() {
    log_section "Creating Conda Environment"
    
    # Check if environment already exists
    if conda env list | grep -q "^${ENV_NAME} "; then
        log_warn "Environment '${ENV_NAME}' already exists."
        read -p "Do you want to remove and recreate it? (y/N): " response
        if [[ "$response" =~ ^[Yy]$ ]]; then
            log_info "Removing existing environment..."
            conda env remove -n ${ENV_NAME} -y
        else
            log_info "Skipping environment creation. Use --update to update existing env."
            return 0
        fi
    fi
    
    # Create environment
    log_info "Creating environment from ${ENV_FILE}..."
    log_info "This may take 10-20 minutes..."
    conda env create -f "${ENV_FILE}"
    log_info "Environment '${ENV_NAME}' created successfully!"
}

# Update existing environment
update_env() {
    log_section "Updating Conda Environment"
    
    if ! conda env list | grep -q "^${ENV_NAME} "; then
        log_error "Environment '${ENV_NAME}' does not exist. Run without --update first."
        exit 1
    fi
    
    conda env update -n ${ENV_NAME} -f "${ENV_FILE}" --prune
    log_info "Environment updated successfully!"
}

# Fix known dependency issues
fix_dependencies() {
    log_section "Fixing Known Dependency Issues"
    
    # Activate environment
    conda activate ${ENV_NAME}
    
    if [[ "$CONDA_DEFAULT_ENV" != "${ENV_NAME}" ]]; then
        log_error "Failed to activate environment '${ENV_NAME}'"
        exit 1
    fi
    
    # Fix 1: moviepy version for wandb.Video compatibility
    log_info "Checking moviepy version..."
    MOVIEPY_VERSION=$(python -c "import moviepy; print(moviepy.__version__)" 2>/dev/null || echo "not installed")
    if [[ "$MOVIEPY_VERSION" == "not installed" ]] || [[ "$MOVIEPY_VERSION" == 2.* ]]; then
        log_warn "moviepy version issue detected (${MOVIEPY_VERSION}). Fixing..."
        pip install "moviepy<2.0" --quiet
        log_info "moviepy fixed!"
    else
        log_info "moviepy version OK: ${MOVIEPY_VERSION}"
    fi
    
    # Fix 2: numpy version for compatibility
    log_info "Checking numpy version..."
    NUMPY_VERSION=$(python -c "import numpy; print(numpy.__version__)" 2>/dev/null || echo "not installed")
    if [[ "$NUMPY_VERSION" == 2.* ]]; then
        log_warn "numpy version issue detected (${NUMPY_VERSION}). Fixing..."
        pip install "numpy>=1.23,<2.0" --quiet
        log_info "numpy fixed!"
    else
        log_info "numpy version OK: ${NUMPY_VERSION}"
    fi
    
    # Fix 3: Verify PyTorch CUDA
    log_info "Checking PyTorch CUDA..."
    CUDA_AVAILABLE=$(python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null || echo "error")
    if [[ "$CUDA_AVAILABLE" != "True" ]]; then
        log_warn "PyTorch CUDA not available! Reinstalling..."
        pip uninstall torch torchvision torchaudio -y --quiet 2>/dev/null || true
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --quiet
        log_info "PyTorch reinstalled with CUDA support!"
    else
        CUDA_VERSION=$(python -c "import torch; print(torch.version.cuda)" 2>/dev/null || echo "unknown")
        log_info "PyTorch CUDA OK: ${CUDA_VERSION}"
    fi
    
    log_info "All dependency fixes applied!"
}

# Verify environment setup
verify_env() {
    log_section "Verifying Environment"
    
    # Activate environment
    conda activate ${ENV_NAME}
    
    if [[ "$CONDA_DEFAULT_ENV" != "${ENV_NAME}" ]]; then
        log_error "Failed to activate environment '${ENV_NAME}'"
        exit 1
    fi
    
    echo ""
    log_info "Running verification checks..."
    echo ""
    
    # Check 1: PyTorch + CUDA
    echo -n "  [1/5] PyTorch CUDA: "
    RESULT=$(python -c "
import torch
if torch.cuda.is_available():
    print(f'OK (CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)})')
else:
    print('FAIL - CUDA not available')
" 2>&1)
    echo "$RESULT"
    
    # Check 2: moviepy.editor
    echo -n "  [2/5] moviepy.editor: "
    RESULT=$(python -c "
try:
    from moviepy.editor import VideoClip
    import moviepy
    print(f'OK (v{moviepy.__version__})')
except ImportError as e:
    print(f'FAIL - {e}')
" 2>&1)
    echo "$RESULT"
    
    # Check 3: wandb.Video
    echo -n "  [3/5] wandb.Video: "
    RESULT=$(python -c "
import wandb
import numpy as np
try:
    dummy = np.random.randint(0, 255, (5, 32, 32, 3), dtype=np.uint8)
    vid = wandb.Video(dummy, fps=10)
    print('OK')
except Exception as e:
    print(f'FAIL - {e}')
" 2>&1)
    echo "$RESULT"
    
    # Check 4: numpy compatibility
    echo -n "  [4/5] numpy version: "
    RESULT=$(python -c "
import numpy as np
version = np.__version__
if version.startswith('1.'):
    print(f'OK (v{version})')
else:
    print(f'WARN - v{version} may cause compatibility issues')
" 2>&1)
    echo "$RESULT"
    
    # Check 5: ppan import
    echo -n "  [5/5] ppan import: "
    RESULT=$(python -c "
try:
    import ppan
    print('OK')
except ImportError as e:
    print(f'FAIL - {e}')
" 2>&1)
    echo "$RESULT"
    
    echo ""
    log_info "Verification complete!"
}

# Install ppan package
install_ppan() {
    log_section "Installing PPAN Package"
    
    # Activate environment
    conda activate ${ENV_NAME}
    
    # Check if we're in the right environment
    if [[ "$CONDA_DEFAULT_ENV" != "${ENV_NAME}" ]]; then
        log_error "Failed to activate environment '${ENV_NAME}'"
        exit 1
    fi
    
    # Install ppan in development mode
    cd "${PPAN_DIR}"
    pip install -e . --quiet
    
    log_info "ppan package installed successfully!"
    
    # Verify installation
    log_info "Verifying ppan installation..."
    python -c "import ppan; print(f'  ppan imported successfully')"
    
    # Show ppan command
    if command -v ppan &> /dev/null; then
        log_info "ppan CLI is available"
    else
        log_warn "ppan CLI not found in PATH"
    fi
}

# Print usage
print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  (no args)    Full setup: create environment, fix deps, install ppan"
    echo "  --update     Update existing environment and fix deps"
    echo "  --install    Only install ppan (environment must exist)"
    echo "  --fix        Fix known dependency issues (moviepy, numpy, CUDA)"
    echo "  --verify     Verify environment is correctly set up"
    echo "  --help       Show this help message"
    echo ""
    echo "After setup, activate the environment with:"
    echo "  conda activate ${ENV_NAME}"
    echo ""
    echo "Known issues handled:"
    echo "  - moviepy>=2.0 breaks wandb.Video"
    echo "  - numpy>=2.0 breaks scipy/ultralytics/rach3datautils"
    echo "  - PyTorch may install without CUDA support"
}

# Main function
main() {
    echo "=============================================="
    echo "  R3/PPAN Environment Setup"
    echo "=============================================="
    
    check_conda
    init_conda
    
    case "${1:-}" in
        --update)
            update_env
            fix_dependencies
            install_ppan
            verify_env
            ;;
        --install)
            install_ppan
            ;;
        --fix)
            fix_dependencies
            verify_env
            ;;
        --verify)
            verify_env
            ;;
        --help|-h)
            print_usage
            exit 0
            ;;
        "")
            create_env
            fix_dependencies
            install_ppan
            verify_env
            ;;
        *)
            log_error "Unknown option: $1"
            print_usage
            exit 1
            ;;
    esac
    
    echo ""
    echo "=============================================="
    log_info "Setup complete!"
    echo ""
    echo "To activate the environment:"
    echo "  conda activate ${ENV_NAME}"
    echo ""
    echo "To run the PianoVAM pipeline:"
    echo "  cd ${SCRIPT_DIR}"
    echo "  ./run_pianovam.sh all"
    echo "=============================================="
}

main "$@"
