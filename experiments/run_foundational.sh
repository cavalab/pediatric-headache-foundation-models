#!/bin/bash

# To use specific ML methods instead of all, you can add:
# --ml_methods LogisticRegression_L1 LogisticRegression_L2 DecisionTreeClassifier
# If you do not specify which methods to use, then all methods will be trained

# Seed doesnt matter much if doing bootstrap

# Note: --ml_methods is omitted to use all methods from ml_methods.MLs

RESULTS_DIR="../results/"
BOOTSTRAP_REPS=100
VISIT="AB"
# USE_AGE_FLAG="--use_age"
USE_AGE_FLAG=""
# Set USE_AGE_FLAG="--use_age" to append patient age as an extra feature.
if [ -n "$USE_AGE_FLAG" ]; then
    RESULTS_DIR="${RESULTS_DIR%/}_with_age/"
fi

# CONN with 8mm and siemens slicing correction
FMRI_DIR="../data/Resting_FMRI_CONN_siemens_8mm/preprocessed"
FC_PATH="../data/Resting_FMRI_CONN_siemens_8mm/functional_connectivity"

# CONN with 5mm
# FMRI_DIR="../data/Resting_FMRI_CONN_5mm/preprocessed"
# FC_PATH="../data/Resting_FMRI_CONN_5mm/functional_connectivity"

# Conn with 8mm
# FMRI_DIR="../data/Resting_FMRI_CONN/preprocessed"
# FC_PATH="../data/Resting_FMRI_CONN/functional_connectivity"

# CONN specific target voxel size
TARGET_VOXEL_SIZE="1.9,2.3,1.9"

# FMRI_DIR="../data/Resting_FMRI_FSL/preprocessed"
# FC_PATH="../data/Resting_FMRI_FSL/functional_connectivity"
# TARGET_VOXEL_SIZE="2.2,2.2,1.5"

DEMOGRAPHICS_CSV="../data/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv"
SCORES_CSV="../data/CSI_HIT6.xlsx"

################################
# FOUNDATIONAL MODEL EXPERIMENTS
# OBS: it needs the neurostorm environment
# (NeuroSTORM backbone GAP embeddings)
# Results saved to: $RESULTS_DIR/foundational_classifiers/
#                   $RESULTS_DIR/foundational_regressors_{target}/
#
# Set --embeddings_cache to reuse pre-computed embeddings across runs.
# Example:
#   EMBS_CACHE="../results/foundational_embeddings.npy"
################################

EMBS_CACHE="../results/foundational_embeddings.npy"

# Foundational classification (headache vs control)
echo "Running foundational classification experiment..."
python train_foundational_classifiers.py \
    --fmri_dir $FMRI_DIR \
    --demographics_csv $DEMOGRAPHICS_CSV \
    --fc_path $FC_PATH \
    --scores_csv $SCORES_CSV \
    --neurostorm_path ../third-party/NeuroSTORM_git \
    --embeddings_cache $EMBS_CACHE \
    --target_voxel_size $TARGET_VOXEL_SIZE \
    --seed 14724 \
    --visit $VISIT \
    --rdir $RESULTS_DIR \
    --bootstrap_reps $BOOTSTRAP_REPS \
    $USE_AGE_FLAG

# # Foundational regression - age
echo "Running foundational regression for age..."
python train_foundational_regressors.py \
    --target age \
    --fmri_dir $FMRI_DIR \
    --demographics_csv $DEMOGRAPHICS_CSV \
    --fc_path $FC_PATH \
    --scores_csv $SCORES_CSV \
    --neurostorm_path ../third-party/NeuroSTORM_git \
    --embeddings_cache $EMBS_CACHE \
    --target_voxel_size $TARGET_VOXEL_SIZE \
    --seed 14724 \
    --visit $VISIT \
    --rdir $RESULTS_DIR \
    --bootstrap_reps $BOOTSTRAP_REPS \
    $USE_AGE_FLAG \
    --label_scaling

# # Foundational regression - hit6_total
echo "Running foundational regression for hit6_total..."
python train_foundational_regressors.py \
    --target hit6_total \
    --fmri_dir $FMRI_DIR \
    --demographics_csv $DEMOGRAPHICS_CSV \
    --fc_path $FC_PATH \
    --scores_csv $SCORES_CSV \
    --neurostorm_path ../third-party/NeuroSTORM_git \
    --embeddings_cache $EMBS_CACHE \
    --target_voxel_size $TARGET_VOXEL_SIZE \
    --seed 14724 \
    --visit $VISIT \
    --rdir $RESULTS_DIR \
    --bootstrap_reps $BOOTSTRAP_REPS \
    $USE_AGE_FLAG \
    --label_scaling

# # Foundational regression - csi_total
echo "Running foundational regression for csi_total..."
python train_foundational_regressors.py \
    --target csi_total \
    --fmri_dir $FMRI_DIR \
    --demographics_csv $DEMOGRAPHICS_CSV \
    --fc_path $FC_PATH \
    --scores_csv $SCORES_CSV \
    --neurostorm_path ../third-party/NeuroSTORM_git \
    --embeddings_cache $EMBS_CACHE \
    --target_voxel_size $TARGET_VOXEL_SIZE \
    --seed 14724 \
    --visit $VISIT \
    --rdir $RESULTS_DIR \
    --bootstrap_reps $BOOTSTRAP_REPS \
    $USE_AGE_FLAG \
    --label_scaling

echo "All experiments completed!"
