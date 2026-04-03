#!/bin/bash

# To use specific ML methods instead of all, you can add:
# --ml_methods LogisticRegression_L1 LogisticRegression_L2 DecisionTreeClassifier
# If you do not specify which methods to use, then all methods will be trained

# Seed doesnt matter much if doing bootstrap

# Note: --normalize flag is omitted (defaults to False)
# Note: --ml_methods is omitted to use all methods from ml_methods.MLs

RESULTS_DIR="../results/"
BOOTSTRAP_REPS=30

################################
# CLASSIFICATION EXPERIMENTS
################################
# echo "Running classification experiments..."
# python train_classifiers.py \
#     --data_dir ../data/ \
#     --fc_data_dir ../data/Resting_FMRI/functional_connectivity \
#     --demographics_csv ../data/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv \
#     --scores_csv ../data/CSI_HIT6.xlsx \
#     --seed 14724 \
#     --rdir $RESULTS_DIR \
#     --bootstrap_reps $BOOTSTRAP_REPS

# # ################################
# # # EXPLAINABILITY EXPERIMENTS
# # ################################
# echo "Running explainability experiments..."
python explain_classifier.py \
    --data_dir ../data/ \
    --fc_data_dir ../data/Resting_FMRI/functional_connectivity \
    --demographics_csv ../data/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv \
    --scores_csv ../data/CSI_HIT6.xlsx \
    --seed 14724 \
    --bootstrap_reps $BOOTSTRAP_REPS \
    --max_features 15 \
    --model_to_save GradientBoostingClassifier \
    --rdir $RESULTS_DIR

# ################################
# # REGRESSION EXPERIMENTS
# ################################
# # echo "Running regression experiments..."

# # # Regression with hit6_total as target
echo "Training regressors for hit6_total..."
python train_regressors.py \
    --target hit6_total \
    --data_dir ../data/ \
    --fc_data_dir ../data/Resting_FMRI/functional_connectivity \
    --demographics_csv ../data/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv \
    --scores_csv ../data/CSI_HIT6.xlsx \
    --seed 14724 \
    --rdir $RESULTS_DIR \
    --bootstrap_reps $BOOTSTRAP_REPS

# # # Regression with csi_total as target
echo "Training regressors for csi_total..."
python train_regressors.py \
    --target csi_total \
    --data_dir ../data/ \
    --fc_data_dir ../data/Resting_FMRI/functional_connectivity \
    --demographics_csv ../data/PediatricChronicHead-Demographics_DATA_2026-03-05_1508.csv \
    --scores_csv ../data/CSI_HIT6.xlsx \

# # # Regression with age as target
echo "Training regressors for age..."
python train_regressors.py \
    --target age \
    --data_dir ../data/ \
    --seed 14724 \
    --rdir $RESULTS_DIR \
    --bootstrap_reps $BOOTSTRAP_REPS
