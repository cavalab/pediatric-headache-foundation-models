"""
Shared utilities for NeuroSTORM-based foundational model experiments.

Handles model loading, fMRI preprocessing, and GAP embedding extraction.
All preprocessing mirrors the logic documented in the notebook
'off the shelf clf.ipynb'.
"""

import argparse
import os
import re
import sys
import glob

import numpy as np
import nibabel as nib
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from utils import read_data


# Spatial / temporal preprocessing
# ---------------------------------------------------------------------------
# Note: fMRI preprocessing is now handled entirely with FSL.
# See data/Resting_FMRI/apply_preprocess.sh for the FSL preprocessing script.
def parse_voxel_size(value):
    parts = [p.strip() for p in value.split(',')]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "--target_voxel_size must be three comma-separated values, e.g. '2.2,2.2,1.5'"
        )
    try:
        return tuple(float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--target_voxel_size values must be numeric"
        ) from exc


def select_middle_96(img):
    """
    Center-crop or pad spatial dimensions to exactly 96x96x96.
    Uses interpolation to resize to target if current size doesn't allow proper cropping.
    
    Args:
        img: nibabel image
    
    Returns:
        cropped_img: nibabel image with 96x96x96 spatial dims
    """
    data = img.get_fdata(dtype=np.float32)
    
    # If any dimension is not 96, resample to exactly 96x96x96
    if data.shape[:3] != (96, 96, 96):
        # For 4D data, keep time dimension; for 3D, reshape for interpolation
        if data.ndim == 4:
            data_tensor = torch.from_numpy(data).permute(3, 0, 1, 2).unsqueeze(1)
        else:
            data_tensor = torch.from_numpy(data).unsqueeze(0).unsqueeze(0)
        
        # Interpolate to 96x96x96
        resampled_tensor = F.interpolate(data_tensor, size=(96, 96, 96) if data.ndim == 3 else (96, 96, 96),
                                         mode='trilinear', align_corners=False)
        
        if data.ndim == 4:
            cropped_data = resampled_tensor.squeeze(1).permute(1, 2, 3, 0).numpy()
        else:
            cropped_data = resampled_tensor.squeeze(0).squeeze(0).numpy()
    else:
        cropped_data = data
    
    cropped_img = nib.Nifti1Image(cropped_data, affine=img.affine)
    return cropped_img


def spatial_resampling(img, target_voxel_size=(2, 2, 1.5)):
    """
    Resample spatial dims to target_voxel_size.

    NOTE: official NeuroSTORM uses (2,2,2). We use (2,2,1.5) so that our data
    (90x90x60) produces a usable 96-voxel crop after select_middle_96.
    
    Args:
        img: nibabel image
        target_voxel_size: tuple of (x, y, z) voxel sizes
    
    Returns:
        resampled_img: nibabel image with resampled data
    """
    data = img.get_fdata(dtype=np.float32)
    header = img.header
    
    current_voxel_size = header.get_zooms()[:3]
    scale_factors = [c / t for c, t in zip(current_voxel_size, target_voxel_size)]
    new_dims = [int(np.round(dim * scale)) for dim, scale in zip(data.shape[:3], scale_factors)]
    # print(new_dims)

    # Tira casaco
    if data.ndim == 4:
        data_tensor = torch.from_numpy(data).permute(3, 0, 1, 2).unsqueeze(1)
    else:
        data_tensor = torch.from_numpy(data).unsqueeze(0).unsqueeze(0)

    # Interpola
    resampled_tensor = F.interpolate(data_tensor, size=new_dims,
                                     mode='trilinear', align_corners=False)

    # Bota casaco
    if data.ndim == 4:
        resampled_data = resampled_tensor.squeeze(1).permute(1, 2, 3, 0).numpy()
    else:
        resampled_data = resampled_tensor.squeeze(0).squeeze(0).numpy()
    
    # Update affine to reflect new voxel sizes
    new_affine = img.affine.copy()
    for i in range(3):
        sign = np.sign(new_affine[i, i]) if new_affine[i, i] != 0 else 1
        new_affine[i, i] = sign * target_voxel_size[i]
    
    # Create new NIfTI image with resampled data and updated affine
    resampled_img = nib.Nifti1Image(resampled_data, affine=new_affine)

    return resampled_img


def temporal_resampling(img, target_time_resolution=0.8, seq_len=20):
    """
    Resample temporal dim to target_time_resolution, then center-crop seq_len frames.
    Matches official NeuroSTORM preprocessing_volume.py.
    
    Args:
        img: nibabel image with temporal dimension
        target_time_resolution: target TR in seconds
        seq_len: number of frames to keep after resampling
    
    Returns:
        resampled_img: nibabel image with resampled temporal data
    """
    data = img.get_fdata(dtype=np.float32)
    header = img.header
    
    current_tr = header.get_zooms()[3]
    scale_factor = current_tr / target_time_resolution
    original_t = data.shape[3]
    new_t = max(int(np.round(original_t * scale_factor)), seq_len)

    x, y, z, t = data.shape
    data_reshaped = data.reshape(-1, t).astype(np.float32)
    data_tensor = torch.from_numpy(data_reshaped).unsqueeze(0)
    resampled_tensor = F.interpolate(data_tensor, size=new_t,
                                     mode='linear', align_corners=False)
    resampled_data = resampled_tensor.squeeze(0).numpy().reshape(x, y, z, new_t)

    start = (new_t - seq_len) // 2
    resampled_data = resampled_data[:, :, :, start:start + seq_len]
    
    resampled_img = nib.Nifti1Image(resampled_data, affine=img.affine)
    return resampled_img


def preprocess_fmri(img, target_t=20, temporal_sampling='tr_based', verbose=True,
                    preprocessing_steps=None, target_voxel_size=(2, 2, 1.5)):
    """
    Resample one fMRI volume (nibabel image) to model-ready shape (96,96,96,target_t)
    and return a float32 torch.Tensor.

    Args:
        img: nibabel image
        target_t: target number of temporal frames
        temporal_sampling: 'tr_based' | 'downsample' | 'center_crop'.
        verbose: print step information
        preprocessing_steps: list of preprocessing steps to apply. Default is the standard
                            NeuroSTORM pipeline: ['spatial_resample', 'temporal_resample', 
                            'select_middle', 'znorm']. Set to None to use default.
                            Available steps:
                            - 'spatial_resample': spatial resampling to target_voxel_size
                            - 'temporal_resample': temporal resampling based on TR
                            - 'select_middle': center-crop to 96x96x96 spatial dims
                            - 'znorm': z-score normalization
        target_voxel_size: tuple of (x, y, z) voxel sizes for spatial resampling.
                          Default (2, 2, 1.5).
    """

    # Default preprocessing pipeline (current behavior)
    if preprocessing_steps is None:
        preprocessing_steps = ['spatial_resample', 'temporal_resample', 'select_middle', 'znorm']
    
    current_img = img

    if verbose:
        data = current_img.get_fdata(dtype=np.float32)
        print(f"  voxel size: {current_img.header.get_zooms()[:3]}  input shape: {data.shape}", end="")

    # Apply preprocessing steps in order. All steps work with nibabel images.
    for step in preprocessing_steps:
        if step == 'spatial_resample':
            current_img = spatial_resampling(current_img, target_voxel_size=target_voxel_size)
            if verbose:
                data = current_img.get_fdata(dtype=np.float32)
                print(f"\n  Spatial resample (voxel size: {target_voxel_size}) → {data.shape}", end="")
        
        elif step == 'temporal_resample':
            data = current_img.get_fdata(dtype=np.float32)
            if temporal_sampling == 'tr_based':
                # By setting target time resolution to 0.8 we go from 120 to 20 timestamps
                current_img = temporal_resampling(current_img,
                                                target_time_resolution=0.8, seq_len=target_t)
                if verbose:
                    print(f"\n  Temporal resample (TR-based, seq_len={target_t}) → {current_img.get_fdata(dtype=np.float32).shape}", end="")
            elif temporal_sampling == 'downsample':
                indices = np.linspace(0, data.shape[3] - 1, target_t).round().astype(int)
                resampled_data = data[:, :, :, indices]
                current_img = nib.Nifti1Image(resampled_data, affine=current_img.affine)
                if verbose:
                    print(f"\n  Temporal downsample ({target_t} frames) → {resampled_data.shape}", end="")
            elif temporal_sampling == 'center_crop':
                t = data.shape[3]
                start = (t - target_t) // 2
                cropped_data = data[:, :, :, start:start + target_t]
                current_img = nib.Nifti1Image(cropped_data, affine=current_img.affine)
                if verbose:
                    print(f"\n  Temporal center-crop ({target_t} frames) → {cropped_data.shape}", end="")
            else:
                raise ValueError(f"Unknown temporal_sampling: {temporal_sampling}")
        
        elif step == 'select_middle':
            current_img = select_middle_96(current_img)
            if verbose:
                data = current_img.get_fdata(dtype=np.float32)
                print(f"\n  Select middle 96x96x96 → {data.shape}", end="")
        
        elif step == 'znorm':
            # z-score normalization (official NeuroSTORM approach)
            data = current_img.get_fdata(dtype=np.float32)
            background = (data == 0)
            brain_vals = data[~background]
            assert brain_vals.size > 0, "No non-background voxels found."
            mu, sigma = brain_vals.mean(), brain_vals.std() + 1e-8
            data_norm = (data - mu) / sigma
            data_norm[background] = data_norm[~background].min()
            current_img = nib.Nifti1Image(data_norm, affine=current_img.affine)
            if verbose:
                print(f"\n  Z-norm (μ={mu:.1f}, σ={sigma:.1f}) → {data_norm.shape}", end="")
        
        else:
            raise ValueError(f"Unknown preprocessing step: {step}")

    # Extract final data and validate
    final_data = current_img.get_fdata(dtype=np.float32)
    
    if final_data.shape[:3] != (96, 96, 96):
        raise RuntimeError(
            f"Spatial dims {final_data.shape[:3]} != (96,96,96). "
            "Check your preprocessing_steps configuration."
        )
    if final_data.shape[3] != target_t:
        raise RuntimeError(f"Temporal dim {final_data.shape[3]} != {target_t}")

    if verbose:
        print(f"  → {final_data.shape}")

    return torch.tensor(final_data, dtype=torch.float32)


# ---------------------------------------------------------------------------
# NIfTI file discovery and loading
# ---------------------------------------------------------------------------

def _pid_from_path(path):
    m = re.search(r'(PEDML\_[0-9AB\+]+)', path)
    return m.group(1) if m else os.path.splitext(os.path.basename(path))[0]


def _strip_extensions(filename):
    """
    Strip known file extensions (.nii, .nii.gz, .csv) from filename.
    Returns the base name (e.g., PEDML_001A from PEDML_001A.nii.gz).
    """
    # Remove all known extensions in sequence
    name = filename
    for ext in ['.csv', '.nii.gz', '.nii']:
        if name.endswith(ext):
            name = name[:-len(ext)]
            break
    return name


def load_fmri_items(fmri_dir, demographics_csv, scores_csv, fc_path='',
                    require_shape=(90, 90, 60, 120), visit='A'):
    """
    Discover NIfTI files in fmri_dir and attach cohort/age/score labels.

    Parameters
    ----------
    visit : str, default='A'
        Visit filter: 'A' for first visit only, 'B' for second visit only, 
        'AB' for both visits, 'AorB' for A if available else B per patient,
        'BorA' for B if available else A per patient

    Returns a list of dicts with keys:
        pid, path, img, shape, cohort, age, sex, hit6_total, csi_total
    """

    if fc_path:
        # Load functional connectivity CSV files and extract sample IDs
        # This ensures we only use samples that have valid FC data
        # When using FC data, we don't need strict shape checking
        fc_files = sorted(glob.glob(os.path.join(fc_path, '*.csv')))
        valid_indexes = []
        for fc_file in fc_files:
            filename = os.path.basename(fc_file)
            # Extract sample ID from filename (e.g., {sid_demo}.csv)
            sample_id = filename.replace('.csv', '')
            valid_indexes.append(sample_id)
        require_shape = None  # Disable strict shape checking when using FC data

    demographics = pd.read_csv(
        demographics_csv,
        usecols=['sid_demo', 'cohort', 'age', 'sex']
    ).set_index('sid_demo')

    scores = pd.read_excel(
        scores_csv,
        usecols=['sid_demo', 'hit6_total', 'csi_total']
    ).set_index('sid_demo')

    files = sorted(glob.glob(os.path.join(fmri_dir, '*.nii*'))) # can be either .nii or .nii.gz
    
    # For 'AorB' mode, group files by patient and select A if available, else B
    if visit == 'AorB':
        from collections import defaultdict
        patient_files = defaultdict(lambda: {'A': None, 'B': None})
        for p in files:
            basename = os.path.basename(p)
            name = _strip_extensions(basename)  # Get just 'PEDML_001A' part
            if name and name[-1] in ['A', 'B']:
                visit_suffix = name[-1]
                patient_id = name[:-1]  # Remove visit suffix to get base patient ID
                patient_files[patient_id][visit_suffix] = p
        
        # Select files: prefer A if available, else B
        files = []
        for patient_id in sorted(patient_files.keys()):
            if patient_files[patient_id]['A'] is not None:
                files.append(patient_files[patient_id]['A'])
            elif patient_files[patient_id]['B'] is not None:
                files.append(patient_files[patient_id]['B'])
    
    # For 'BorA' mode, group files by patient and select B if available, else A
    elif visit == 'BorA':
        from collections import defaultdict
        patient_files = defaultdict(lambda: {'A': None, 'B': None})
        for p in files:
            basename = os.path.basename(p)
            name = _strip_extensions(basename)  # Get just 'PEDML_001A' part
            if name and name[-1] in ['A', 'B']:
                visit_suffix = name[-1]
                patient_id = name[:-1]  # Remove visit suffix to get base patient ID
                patient_files[patient_id][visit_suffix] = p
        
        # Select files: prefer B if available, else A
        files = []
        for patient_id in sorted(patient_files.keys()):
            if patient_files[patient_id]['B'] is not None:
                files.append(patient_files[patient_id]['B'])
            elif patient_files[patient_id]['A'] is not None:
                files.append(patient_files[patient_id]['A'])
    
    items = []
    for p in files:
        # Filter by visit suffix (A or B in filename)
        if visit not in ['AB', 'AorB', 'BorA']:
            basename = os.path.basename(p)
            name = _strip_extensions(basename)  # Get just 'PEDML_001A' part
            if name and name[-1] in ['A', 'B']:
                if name[-1] != visit:
                    continue  # Skip if visit doesn't match
            
        try:
            img = nib.load(p)
        except Exception as e:
            print(f"FAILED to load {p}: {e}")
            continue

        # Not using that --- it is better to just find a good setting for the
        # preprocessing to get our image close to 96x96x96, because different
        # preprocessing pipelines may generate different shapes
        # if require_shape is not None and img.shape != tuple(require_shape):
        #     print(f"SKIP {p}: shape {img.shape} != required {require_shape}")
        #     continue

        pid = _pid_from_path(p)

        # Skipping data if there is no FC results for the patient
        # (so results match)
        if fc_path:
            if pid not in valid_indexes:
                continue

        entry = {
            'pid': pid,
            'path': p,
            'img': img,
            'shape': img.shape,
            'cohort': None,
            'age': None,
            'sex': None,
            'hit6_total': None,
            'csi_total': None,
        }

        if pid in demographics.index:
            cohort_code = demographics.loc[pid, 'cohort']
            # cohort 5 = healthy control; all others are headache subtypes
            entry['cohort'] = 'control' if cohort_code == 5 else 'headache'
            entry['age'] = demographics.loc[pid, 'age']
            entry['sex'] = {1: 'M', 2: 'F'}.get(demographics.loc[pid, 'sex'], np.nan)

        for score in ['hit6_total', 'csi_total']:
            if pid in scores.index:
                entry[score] = scores.loc[pid, score]

        items.append(entry)

    print(f"Loaded {len(items)} fMRI files from {fmri_dir}")
    return items


# ---------------------------------------------------------------------------
# NeuroSTORM model loading
# ---------------------------------------------------------------------------

def load_neurostorm_model(neurostorm_path, device='cpu'):
    """
    Load NeuroSTORM backbone with pretrained MAE weights.

    Returns the model in eval mode with all params frozen (except output_head).
    """
    from argparse import Namespace

    ns_path = Path(neurostorm_path)
    if not ns_path.exists():
        raise FileNotFoundError(f"NeuroSTORM path not found: {neurostorm_path}")

    sys.path.insert(0, str(ns_path.absolute()))
    from models.load_model import load_model  # noqa: F401 (loaded after path insert)

    hparams = Namespace(
        img_size=[96, 96, 96, 20],
        sequence_length=120,
        patch_size=[6, 6, 6, 1],
        in_chans=1,
        embed_dim=36,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        c_multiplier=2,
        window_size=[4, 4, 4, 4],
        first_window_size=[8, 8, 8, 4],
        attn_drop_rate=0.0,
        drop_rate=0.0,
        last_layer_full_MSA=True,
        pretraining=False,
        num_classes=2,
    )

    model = load_model("neurostorm", hparams=hparams)

    checkpoint_path = ns_path / "pretrained_models" / "pt_fmrifound_mae_ratio0.8.ckpt"
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    state_dict = checkpoint['state_dict']

    new_state_dict = {}
    for k, v in state_dict.items():
        new_state_dict[k[6:] if k.startswith('model.') else k] = v

    model.load_state_dict(new_state_dict, strict=False)
    model.eval().to(device)

    for name, param in model.named_parameters():
        if 'output_head' not in name:
            param.requires_grad = False

    return model


# ---------------------------------------------------------------------------
# GAP embedding extraction
# ---------------------------------------------------------------------------

def extract_gap_embeddings(model, items, device='cpu', target_t=20,
                           temporal_sampling='tr_based', target_voxel_size=(2.2, 2.2, 1.5)):
    """
    Extract Global Average Pooling embeddings from the NeuroSTORM backbone.

    Args:
        model: NeuroSTORM model
        items: list of fMRI items to process
        device: torch device
        target_t: target number of temporal frames
        temporal_sampling: 'tr_based' | 'downsample' | 'center_crop'
        target_voxel_size: tuple of (x, y, z) voxel sizes for spatial resampling

    Returns
    -------
    embeddings : np.ndarray  shape (N_success, 288)
    valid_indices : list[int]  indices into `items` for successful subjects
    """
    embeddings, valid_indices = [], []

    # Use default preprocessing pipeline
    preprocessing_steps = None  # Use default

    for i, item in enumerate(items):
        try:
            tensor = (preprocess_fmri(item['img'],
                                      target_t=target_t,
                                      temporal_sampling=temporal_sampling,
                                      preprocessing_steps=preprocessing_steps,
                                      target_voxel_size=target_voxel_size)
                      .unsqueeze(0).unsqueeze(0).to(device))

            with torch.no_grad():
                features = model(tensor)               # (1, C, h, w, d, t)
                gap = features.mean(dim=[2, 3, 4, 5])  # (1, 288) — GAP

            embeddings.append(gap.squeeze(0).cpu().numpy())
            valid_indices.append(i)
        except Exception as e:
            print(f"  FAILED {item['pid']}: {e}")

    return np.stack(embeddings), valid_indices
