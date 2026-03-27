#!/bin/bash
# Preprocessing pipeline for fMRI data

set -e  # Exit on error

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

echo "Starting fMRI preprocessing pipeline..."
echo "Working directory: $SCRIPT_DIR"

# Change to the Resting_FMRI directory to run functional connectivity computation
cd "$SCRIPT_DIR/Resting_FMRI"

echo ""
echo "Computing functional connectivity matrices..."
python3 compute_functional_connectivity.py

echo ""
echo "Preprocessing pipeline completed successfully!"
