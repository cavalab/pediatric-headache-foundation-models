#!/bin/bash

# To use specific ML methods instead of all, you can add:
# --ml_methods LogisticRegression_L1 LogisticRegression_L2 DecisionTreeClassifier
# If you do not specify which methods to use, then all methods will be trained

# Seed doesnt matter much if doing bootstrap

# Note: --normalize flag is omitted (defaults to False)
# Note: --ml_methods is omitted to use all methods from ml_methods.MLs

RESULTS_DIR="../results/"
BOOTSTRAP_REPS=100
VISIT="AB"
DATA_DIR="../data/"
# USE_AGE_FLAG="--use_age"
USE_AGE_FLAG=""
# Set USE_AGE_FLAG="--use_age" to append patient age as an extra feature.
if [ -n "$USE_AGE_FLAG" ]; then
    RESULTS_DIR="${RESULTS_DIR%/}_with_age/"
fi

FC_DATA_DIR="../data/Resting_FMRI_CONN_siemens_8mm/functional_connectivity"
# FC_DATA_DIR="../data/Resting_FMRI_CONN_5mm/functional_connectivity"
# FC_DATA_DIR="../data/Resting_FMRI_CONN/functional_connectivity"
# FC_DATA_DIR="../data/Resting_FMRI_FSL/functional_connectivity"

DEMOGRAPHICS_CSV="../data/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv"
SCORES_CSV="../data/CSI_HIT6.xlsx"

################################
# CLASSIFICATION EXPERIMENTS
################################
# echo "Running classification experiments..."
python train_classifiers.py \
    --data_dir $DATA_DIR \
    --fc_data_dir $FC_DATA_DIR \
    --demographics_csv $DEMOGRAPHICS_CSV \
    --scores_csv $SCORES_CSV \
    --seed 14724 \
    --visit $VISIT \
    --rdir $RESULTS_DIR \
    --bootstrap_reps $BOOTSTRAP_REPS \
    $USE_AGE_FLAG

# # ################################
# # # EXPLAINABILITY EXPERIMENTS
# # ################################
# echo "Running explainability experiments..."
# python explain_classifier.py \
#     --data_dir $DATA_DIR \
#     --fc_data_dir $FC_DATA_DIR \
#     --demographics_csv $DEMOGRAPHICS_CSV \
#     --scores_csv $SCORES_CSV \
#     --seed 14724 \
#     --visit $VISIT \
#     --bootstrap_reps $BOOTSTRAP_REPS \
#     --max_features 15 \
#     --model_to_save GradientBoostingClassifier \
#     --rdir $RESULTS_DIR \
#     $USE_AGE_FLAG

# # ################################
# # # REGRESSION EXPERIMENTS
# # ################################
# # # echo "Running regression experiments..."

# # # # Regression with hit6_total as target
# echo "Training regressors for hit6_total..."
# python train_regressors.py \
#     --target hit6_total \
#     --data_dir $DATA_DIR \
#     --fc_data_dir $FC_DATA_DIR \
#     --demographics_csv $DEMOGRAPHICS_CSV \
#     --scores_csv $SCORES_CSV \
#     --seed 14724 \
#     --visit $VISIT \
#     --rdir $RESULTS_DIR \
#     --bootstrap_reps $BOOTSTRAP_REPS \
#     $USE_AGE_FLAG

# # # # Regression with csi_total as target
# echo "Training regressors for csi_total..."
# python train_regressors.py \
#     --target csi_total \
#     --data_dir $DATA_DIR \
#     --fc_data_dir $FC_DATA_DIR \
#     --demographics_csv $DEMOGRAPHICS_CSV \
#     --scores_csv $SCORES_CSV \
#     --seed 14724 \
#     --visit $VISIT \
#     --rdir $RESULTS_DIR \
#     --bootstrap_reps $BOOTSTRAP_REPS \
#     $USE_AGE_FLAG

# # # # Regression with age as target
# echo "Training regressors for age..."
# python train_regressors.py \
#     --target age \
#     --data_dir $DATA_DIR \
#     --fc_data_dir $FC_DATA_DIR \
#     --demographics_csv $DEMOGRAPHICS_CSV \
#     --scores_csv $SCORES_CSV \
#     --seed 14724 \
#     --visit $VISIT \
#     --rdir $RESULTS_DIR \
#     --bootstrap_reps $BOOTSTRAP_REPS \
#     $USE_AGE_FLAG
