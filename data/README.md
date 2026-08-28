# data

This is where the raw connectivity data matrices should be in order to train the ML methods.

Study data was extracted from the Boston Children's Hospital's electronic health record and cannot be shared publicly to protect the privacy of the subjects.

## Preprocessing

Raw fMRI must be preprocessed with the [CONN toolbox](https://web.conn-toolbox.org/) before it can be used by the experiments in this repo. The steps below follow `prepare_data (redacted).ipynb`:

1. **Structural + functional images are loaded into CONN's GUI** and run through CONN's [default preprocessing pipeline](https://web.conn-toolbox.org/fmri-methods/preprocessing-pipeline), followed by the [default denoising pipeline](https://web.conn-toolbox.org/fmri-methods/denoising-pipeline). Settings used:
   - Normalization to **MNI152** space
   - Slice-timing correction, functional realignment, outlier identification
   - Smoothing kernel: **8 mm FWHM**
   - Bandpass filter: **[0.008 Hz, 0.09 Hz]**
   - Output files carry the standard CONN prefix **`dswau`** (denoised, smoothed, warped/normalized, realigned/slice-time corrected).
2. The `dswau*.nii` outputs are copied out of CONN's working folders and renamed by stripping the prefix (see the notebook's final copy step), landing in a `final_fmri_data/` (or similarly named) directory.
3. Functional connectivity matrices are then computed from the preprocessed volumes, following `prepare_data (redacted).ipynb`, which:
   - Parcellates each volume with the **Harvard-Oxford atlas** (48 cortical ROIs; subcortical ROIs are excluded to keep a favorable feature-to-sample ratio),
   - Computes a **correlation-based** functional connectivity matrix per scan (`nilearn`'s `NiftiLabelsMasker` + `ConnectivityMeasure`),
   - Keeps only the **lower triangular** portion (1,128 unique connectivity features).

   The resulting matrices are what `experiments/utils.py`'s `load_functional_connectivity()` expects.

For the foundation-model (NeuroSTORM) pipeline, the same CONN-preprocessed volumes are further resampled/scaled to NeuroSTORM's expected input — see `run_foundational.sh` in `experiments/` for adapting fMRI images into NeuroSTORM input shape.