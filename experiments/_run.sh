#!/bin/bash

# To use specific ML methods instead of all, you can add:
# --ml_methods LogisticRegression_L1 LogisticRegression_L2 DecisionTreeClassifier

# To enable normalization:
# Add --normalize flag

python train_classifiers.py \
    --data_dir ../data/ \
    --seed 14724 \
    --rdir ../results/ \
    --ml_methods LogisticRegression_L1 LogisticRegression_L2 \
    --bootstrap_reps 100

# Note: --normalize flag is omitted (defaults to False)
# Note: --ml_methods is omitted to use all methods from ml_methods.MLs

python explain_classifier.py \
    --data_dir ../data/ \
    --seed 42 \
    --max_features 16 \
    --bootstrap_reps 1000 \
    --rdir ../results/

# Note: --normalize flag is omitted (defaults to False)
# Note: --ml_methods is omitted to use default GradientBoosting methods
