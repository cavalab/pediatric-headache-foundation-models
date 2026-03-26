# pediatric-headache-explainable-ml

Pediatric headache classification using resting-state fMRI connectivity. 
Models are explained using SHAP to extract top brain-region connectivity features.

## Running the experiments

```
conda env create -f environment.yml
conda activate pbrain
cd experiments
bash run.sh
```

## Preprocessing the data

Make sure you removed the skull from the image first - it will improve aligment and normalization. you can use FSL for that.

1. install https://fsl.fmrib.ox.ac.uk/fsl/docs/install/macos.html. it will be installed in your user home, e.g. `home/guilherme/fsl`.
2. run the script `data/Resting_FMRI/apply_preprocess.sh` to run FSL on them. you will need to provide your input folder. For my experiments, just `cd` to the Resting_FMRI folder and run `bash apply_preprocess.sh ./extracted_02_20_2026`
3. the experimental pipeline should do the rest

Cool tool for visualizing MRI data: https://mangoviewer.com/