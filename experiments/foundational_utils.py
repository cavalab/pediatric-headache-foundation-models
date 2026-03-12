"""
Shared utilities for NeuroSTORM-based foundational model experiments.

Handles model loading, fMRI preprocessing, and GAP embedding extraction.
All preprocessing mirrors the logic documented in the notebook
'off the shelf clf.ipynb'.
"""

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


# ---------------------------------------------------------------------------
# Spatial / temporal preprocessing
# ---------------------------------------------------------------------------

def select_middle_96(vector):
    start_index, end_index = [], []
    for i in range(3):
        if vector.shape[i] > 96:
            start_index.append((vector.shape[i] - 96) // 2)
            end_index.append(start_index[-1] + 96)
        else:
            start_index.append(0)
            end_index.append(vector.shape[i])

    if len(vector.shape) == 3:
        return vector[start_index[0]:end_index[0],
                      start_index[1]:end_index[1],
                      start_index[2]:end_index[2]]
    elif len(vector.shape) == 4:
        return vector[start_index[0]:end_index[0],
                      start_index[1]:end_index[1],
                      start_index[2]:end_index[2], :]


def spatial_resampling(data, header, target_voxel_size=(2, 2, 1.5)):
    """
    Resample spatial dims to target_voxel_size.

    NOTE: official NeuroSTORM uses (2,2,2). We use (2,2,1.5) so that our data
    (90×90×60) produces a usable 96-voxel crop after select_middle_96.
    This differs from the training distribution; interpret results accordingly.
    """
    current_voxel_size = header.get_zooms()[:3]
    scale_factors = [c / t for c, t in zip(current_voxel_size, target_voxel_size)]
    new_dims = [int(np.round(dim * scale)) for dim, scale in zip(data.shape[:3], scale_factors)]

    data = data.astype(np.float32)
    if data.ndim == 4:
        data_tensor = torch.from_numpy(data).permute(3, 0, 1, 2).unsqueeze(1)
    else:
        data_tensor = torch.from_numpy(data).unsqueeze(0).unsqueeze(0)

    resampled_tensor = F.interpolate(data_tensor, size=new_dims,
                                     mode='trilinear', align_corners=False)
    if data.ndim == 4:
        return resampled_tensor.squeeze(1).permute(1, 2, 3, 0).numpy()
    else:
        return resampled_tensor.squeeze(0).squeeze(0).numpy()


def temporal_resampling(data, header, target_time_resolution=0.8, seq_len=20):
    """
    Resample temporal dim to target_time_resolution, then center-crop seq_len frames.
    Matches official NeuroSTORM preprocessing_volume.py.
    """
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
    return resampled_data[:, :, :, start:start + seq_len]


def preprocess_fmri(img, target_t=20, temporal_sampling='tr_based', verbose=False):
    """
    Resample one fMRI volume (nibabel image) to model-ready shape (96,96,96,target_t)
    and return a float32 torch.Tensor.

    temporal_sampling choices: 'tr_based' | 'downsample' | 'center_crop'
    """
    data = img.get_fdata(dtype=np.float32)
    header = img.header

    if verbose:
        print(f"  voxel size: {header.get_zooms()[:3]}  input shape: {data.shape}", end="")

    data = spatial_resampling(data, header)

    if temporal_sampling == 'tr_based':
        data = temporal_resampling(data, header,
                                   target_time_resolution=0.8, seq_len=target_t)
    elif temporal_sampling == 'downsample':
        indices = np.linspace(0, data.shape[3] - 1, target_t).round().astype(int)
        data = data[:, :, :, indices]
    elif temporal_sampling == 'center_crop':
        t = data.shape[3]
        start = (t - target_t) // 2
        data = data[:, :, :, start:start + target_t]
    else:
        raise ValueError(f"Unknown temporal_sampling: {temporal_sampling}")

    data = select_middle_96(data)

    if data.shape[:3] != (96, 96, 96):
        raise RuntimeError(
            f"Spatial dims {data.shape[:3]} != (96,96,96). "
            "Adjust target_voxel_size in spatial_resampling."
        )
    if data.shape[3] != target_t:
        raise RuntimeError(f"Temporal dim {data.shape[3]} != {target_t}")

    # z-score normalization (official NeuroSTORM approach)
    background = (data == 0)
    brain_vals = data[~background]
    assert brain_vals.size > 0, "No non-background voxels found."
    mu, sigma = brain_vals.mean(), brain_vals.std() + 1e-8
    data_norm = (data - mu) / sigma
    data_norm[background] = data_norm[~background].min()

    if verbose:
        print(f"  → {data.shape}  z-norm μ={mu:.1f} σ={sigma:.1f}")

    return torch.tensor(data_norm, dtype=torch.float32)


# ---------------------------------------------------------------------------
# NIfTI file discovery and loading
# ---------------------------------------------------------------------------

def _pid_from_path(path):
    m = re.search(r'(PEDML\_[0-9AB\+]+)', path)
    return m.group(1) if m else os.path.splitext(os.path.basename(path))[0]


def load_fmri_items(fmri_dir, demographics_csv, scores_csv, fc_path='',
                    require_shape=(90, 90, 60, 120)):
    """
    Discover NIfTI files in fmri_dir and attach cohort/age/score labels.

    Returns a list of dicts with keys:
        pid, path, img, shape, cohort, age, hit6_total, csi_total
    """

    if fc_path:
        # Load FR data and keeping only with the same indexes. We can go with
        # default values --- we just want the indexes
        data_control = pd.read_csv(f'{fc_path}/Control_Mar_26_25_tabular.csv', index_col=0).astype(np.float32)
        data_headache = pd.read_csv(f'{fc_path}/Headache_Mar_26_25_tabular.csv', index_col=0).astype(np.float32)
        valid_indexes = data_control.index.tolist() + data_headache.index.tolist()

    demographics = pd.read_csv(
        demographics_csv,
        usecols=['sid_demo', 'cohort', 'age']
    ).set_index('sid_demo')

    scores = pd.read_excel(
        scores_csv,
        usecols=['sid_demo', 'hit6_total', 'csi_total']
    ).set_index('sid_demo')

    files = sorted(glob.glob(os.path.join(fmri_dir, '*.nii*')))
    items = []
    for p in files:
        try:
            img = nib.load(p)
        except Exception as e:
            print(f"FAILED to load {p}: {e}")
            continue

        if require_shape is not None and img.shape != tuple(require_shape):
            print(f"SKIP {p}: shape {img.shape} != required {require_shape}")
            continue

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
            'hit6_total': None,
            'csi_total': None,
        }

        if pid in demographics.index:
            cohort_code = demographics.loc[pid, 'cohort']
            # cohort 5 = healthy control; all others are headache subtypes
            entry['cohort'] = 'control' if cohort_code == 5 else 'headache'
            entry['age'] = demographics.loc[pid, 'age']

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

    checkpoint_path = ns_path / "pretrained_models" / "pt_fmrifound_mae_ratio0.5.ckpt"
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
                           temporal_sampling='tr_based'):
    """
    Extract Global Average Pooling embeddings from the NeuroSTORM backbone.

    Returns
    -------
    embeddings : np.ndarray  shape (N_success, 288)
    valid_indices : list[int]  indices into `items` for successful subjects
    """
    embeddings, valid_indices = [], []

    for i, item in enumerate(items):
        try:
            tensor = (preprocess_fmri(item['img'],
                                      target_t=target_t,
                                      temporal_sampling=temporal_sampling)
                      .unsqueeze(0).unsqueeze(0).to(device))

            with torch.no_grad():
                features = model(tensor)               # (1, C, h, w, d, t)
                gap = features.mean(dim=[2, 3, 4, 5])  # (1, 288) — GAP

            embeddings.append(gap.squeeze(0).cpu().numpy())
            valid_indices.append(i)
        except Exception as e:
            print(f"  FAILED {item['pid']}: {e}")

    return np.stack(embeddings), valid_indices
