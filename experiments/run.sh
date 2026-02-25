#!/bin/bash

# To use specific ML methods instead of all, you can add:
# --ml_methods LogisticRegression_L1 LogisticRegression_L2 DecisionTreeClassifier
# If you do not specify which methods to use, then all methods will be trained

# Seed doesnt matter much if doing bootstrap

# To enable normalization:
# Add --normalize flag

################################
# CLASSIFICATION EXPERIMENTS
################################
echo "Running classification experiments..."
python train_classifiers.py \
    --data_dir ../data/ \
    --seed 42 \
    --rdir ../results/ \
    --bootstrap_reps 100

# Note: --normalize flag is omitted (defaults to False)
# Note: --ml_methods is omitted to use all methods from ml_methods.MLs

# ################################
# # EXPLAINABILITY EXPERIMENTS
# ################################
echo "Running explainability experiments..."
python explain_classifier.py \
    --data_dir ../data/ \
    --seed 42 \
    --bootstrap_reps 1000 \
    --rdir ../results/

# ################################
# # REGRESSION EXPERIMENTS
# ################################
echo "Running regression experiments..."

# Regression with hit6_total as target
echo "Training regressors for hit6_total..."
python train_regressors.py \
    --target hit6_total \
    --data_dir ../data/ \
    --seed 42 \
    --rdir ../results/ \
    --bootstrap_reps 100

# Regression with csi_total as target
echo "Training regressors for csi_total..."
python train_regressors.py \
    --target csi_total \
    --data_dir ../data/ \
    --seed 42 \
    --rdir ../results/ \
    --bootstrap_reps 100

# Regression with Age as target
echo "Training regressors for Age..."
python train_regressors.py \
    --target Age \
    --data_dir ../data/ \
    --seed 42 \
    --rdir ../results/ \
    --bootstrap_reps 100

echo "All experiments completed!"
