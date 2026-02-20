#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2025/06/02 13:11
#
#
import logging
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from awards.ard.const import CROP_END_INTV, CROP_START_INTV
from awards.ard.landsat.transformer.const import (
    BANDS,
    CHUNK_SIZE,
    CLASS_NAMES,
    DEF_D_MODEL,
    DEF_DEVICE,
    DEF_DROPOUT,
    DEF_N_HEAD,
    DEF_N_LAYERS,
    SEED,
    VIS,
)
from awards.common import const
from awards.common.const import COL_ASPECT30, COL_DEM30, COL_SLOPE30, COL_TGT
from awards.rf.core.basic import RANDOM_STATE
from awards.util import dl_util

logger = logging.getLogger(__name__)


def seed_worker(worker_id):
    worker_seed = SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def collate_fn(batch):
    x_seqs, x_statics, labels = zip(*batch)
    # Pad sequences to max length in batch
    max_len = max(x.shape[0] for x in x_seqs)
    x_seq_padded = torch.stack([F.pad(x, (0, 0, 0, max_len - x.shape[0])) for x in x_seqs])
    x_static = torch.stack(x_statics)
    if not all(x is None for x in labels):
        labels = torch.tensor(labels, dtype=torch.long)
    return x_seq_padded, x_static, labels


def print_metrics(y_true, y_pred, class_names=CLASS_NAMES, msg=""):
    # Generate the report as a dict
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    # Convert to DataFrame
    df_report = pd.DataFrame(report_dict).transpose()

    # Round for display
    df_report = df_report.round(3)

    logger.debug(f"{msg} | Classification Report:")
    print(df_report.to_string())

    # Your true and predicted labels
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Format as DataFrame
    df_cm = pd.DataFrame(cm, index=[f"True {name}" for name in class_names],
                         columns=[f"Pred {name}" for name in class_names])

    logger.debug(f"{msg} | Confusion Matrix:")
    print(df_cm.to_string())


def weighted_cross_entropy_loss(y_train, device):
    # Example: y_train is a 1D tensor or array of class labels
    class_counts = np.bincount(y_train)  # e.g., array([90000, 5000, 5000]) for Other, Corn, Soy
    # Inverse frequency (common method)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum()  # Normalize to sum to 1
    logger.info(f"weighted_cross_entropy_loss, class_weights: {class_weights}")

    # OR: use log-smoothing if some classes are very rare
    # class_weights = np.log1p(total_count / class_counts)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights_tensor)
    return criterion


def cal_f1(y_true, y_pred, msg):
    # Assuming y_true and y_pred are filtered to include all three classes
    f1_corn = f1_score(y_true, y_pred, labels=[1], average='macro')  # 1 = Corn
    f1_soy = f1_score(y_true, y_pred, labels=[2], average='macro')  # 2 = Soy
    ave_f1_corn_soy = (f1_corn + f1_soy) / 2

    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')
    macro_f1_corn_soy, weighted_f1_corn_soy = f1_without_others(y_true, y_pred)
    logger.info(f"{msg} | "
                f"F1_Corn: {f1_corn:.4f} | F1_Soy: {f1_soy:.4f} | Average F1 Corn/Soy: {ave_f1_corn_soy:.4f} | "
                f"Macro F1: {macro_f1:.4f} | Macro F1 over Corn/Soy: {macro_f1_corn_soy:.4f} | "
                f"Weighted F1: {weighted_f1:.4f} | Weighted F1 over Corn/Soy: {weighted_f1_corn_soy:.4f}")

    return f1_corn, f1_soy, ave_f1_corn_soy, macro_f1, weighted_f1, macro_f1_corn_soy, weighted_f1_corn_soy


# ---- Positional Encoding ----
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        self.pe = pe.unsqueeze(0)  # shape (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)].to(x.device)
        return x


class CropTransformer(nn.Module):
    def __init__(self, in_channels, static_dim, n_classes,
                 d_model=DEF_D_MODEL, nhead=DEF_N_HEAD, num_layers=DEF_N_LAYERS, dropout=DEF_DROPOUT):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model)
        )
        self.pos_enc = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,  # reduced from 2048
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model + static_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes)
        )

    def forward(self, x_seq, x_static):
        x = self.input_proj(x_seq)  # (N, T, d_model)
        x = self.pos_enc(x)  # (N, T, d_model)
        x = self.transformer(x)  # (N, T, d_model)
        x = x.mean(dim=1)  # (N, d_model)
        x = torch.cat([x, x_static], dim=-1)  # (N, d_model + static_dim )
        return self.classifier(x)


# ---- Fixed Truncation Dataset for Evaluation ----
class FixedDOYTruncatedDataset(Dataset):
    def __init__(self, X_seq, X_static, y, trunc_len, doy):
        self.X_seq = X_seq[:, :trunc_len, :]
        self.X_static = X_static
        self.y = y
        self.doy = doy

    def __len__(self):
        return len(self.X_static)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X_seq[idx], self.X_static[idx], None, self.doy
        else:
            return self.X_seq[idx], self.X_static[idx], self.y[idx], self.doy


# ---- Evaluation Function ----
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb_seq, xb_static, yb in loader:
            xb_seq, xb_static, yb = pad_batch_tensor(xb_seq, xb_static, yb, device)
            logits = model(xb_seq, xb_static)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    return correct / total


def prepare_inputs(df: pd.DataFrame, start_intv=CROP_START_INTV, end_intv=CROP_END_INTV, shuffle=False):
    """
    Efficiently prepare inputs for a Transformer model from a full DataFrame.

    Returns:
        X_seq:    torch.FloatTensor of shape (N, 18, 13)
        X_static: torch.FloatTensor of shape (N, 8)
        y:        torch.LongTensor or None
    """
    # shuffle
    if shuffle:
        df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # time_steps = list(range(13, 31))  # DOY 130–300
    time_steps = list(range(start_intv, end_intv + 1))  # DOY 130–300
    n_time = len(time_steps)

    # 1. Replace NoData (-32768) with 0 in-place to avoid copy
    df.replace(const.Int16_NoData, 0, inplace=True)
    rows_with_value = df[(df == const.Int16_NoData).any(axis=1)]
    if len(rows_with_value) > 0:
        raise ValueError("there are -32768 in the input")

    # 2. Prepare time-series input (N, 18, 15), must order time_steps first
    all_features = BANDS + VIS  # total n_bands = len(BAND_NAMES) + len(VI_NAMES)
    n_bands = len(all_features)

    seq_cols = [f"{t}.{feat}" for t in time_steps for feat in all_features]
    X_seq_np = df[seq_cols].to_numpy(dtype=np.float32).reshape(-1, n_time, n_bands)

    # Identify feature indices
    band_idx = [i for i, feat in enumerate(all_features) if feat in BANDS]
    vi_idx = [i for i, feat in enumerate(all_features) if feat in VIS]

    # Normalize separately
    X_seq_np[:, :, band_idx] /= 40000.0
    X_seq_np[:, :, vi_idx] /= 10000.0

    # 3. Prepare static features (N, 8)
    # the highest point in the contiguous United States (the lower 48 states) is Mount Whitney,
    # located in the Sierra Nevada range of California. Its elevation is 14,505 feet (4,421 meters).
    # slope and aspect have a scale factor of 100
    dem = df[COL_DEM30].to_numpy(dtype=np.float32) / 4500.0
    aspect = df[COL_ASPECT30].to_numpy(dtype=np.float32) / 100 / 360.0
    slope = df[COL_SLOPE30].to_numpy(dtype=np.float32) / 100 / 90.0

    X_static_np = np.stack(
        [dem, aspect, slope],
        axis=1
    )

    # 4. Labels
    y = None
    if COL_TGT in df.columns:
        y_np = df[COL_TGT].to_numpy(dtype=np.int64)
        y = torch.from_numpy(y_np)

    # 5. Convert to torch tensors
    X_seq = torch.from_numpy(X_seq_np).float()
    X_static = torch.from_numpy(X_static_np).float()

    return X_seq, X_static, y


class InputDataset(Dataset):
    def __init__(self, X_seq, X_static, y):
        self.X_seq = X_seq
        self.X_static = X_static
        self.y = y

    def __len__(self):
        return len(self.X_static)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X_seq[idx], self.X_static[idx], None
        else:
            return self.X_seq[idx], self.X_static[idx], self.y[idx]


def predict_with_tensor(model, input_dataloader: DataLoader, device=DEF_DEVICE):
    model.eval()
    model.to(device)
    all_preds = []
    with torch.no_grad():
        for j, (xb_seq, xb_static, _) in enumerate(input_dataloader):
            xb_seq = xb_seq.to(device)
            xb_static = xb_static.to(device)
            outputs = model(xb_seq, xb_static)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
    return all_preds


# ---- prepare data by chunk
def load_data_from_csv(csv, chunksize=CHUNK_SIZE, shuffle=True, start_intv=CROP_START_INTV, end_intv=CROP_END_INTV):
    logger.info(f"load_data_from_csv, csv: {csv}, chunksize: {chunksize}")
    X_seq_list, X_static_list, y_list = [], [], []

    for i, chunk in enumerate(pd.read_csv(csv, chunksize=chunksize)):
        dl_util.log_memory_usage(f"chunk {i} start")
        X_seq, X_static, y = prepare_inputs(chunk, start_intv=start_intv, end_intv=end_intv, shuffle=shuffle)
        X_seq_list.append(X_seq)
        X_static_list.append(X_static)
        if y is not None:
            y_list.append(y)

        dl_util.log_memory_usage(f"chunk {i} end")

    # Final full tensors (optional)
    X_seq = torch.cat(X_seq_list)
    X_static = torch.cat(X_static_list)
    y = torch.cat(y_list) if y_list else None
    return X_seq, X_static, y


# ---- prepare data by years
def load_data_by_years_from_csv(csv, years, chunksize=CHUNK_SIZE, shuffle=True, start_intv=CROP_START_INTV, end_intv=CROP_END_INTV):
    logger.info(f"load_data_by_years_from_csv, csv: {csv}, years: {years}, chunksize: {chunksize}")
    X_seq_list, X_static_list, y_list = [], [], []

    for i, chunk in enumerate(pd.read_csv(csv, chunksize=chunksize)):
        dl_util.log_memory_usage(f"chunk {i} start")
        chunk_yr = chunk[chunk['year'].isin(years)]
        X_seq, X_static, y = prepare_inputs(chunk_yr, start_intv=start_intv, end_intv=end_intv, shuffle=shuffle)
        X_seq_list.append(X_seq)
        X_static_list.append(X_static)
        if y is not None:
            y_list.append(y)

        dl_util.log_memory_usage(f"chunk {i} end")

    # Final full tensors (optional)
    X_seq = torch.cat(X_seq_list)
    X_static = torch.cat(X_static_list)
    y = torch.cat(y_list) if y_list else None
    return X_seq, X_static, y


# ---- EarlyStopping utility ----
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001, mode='max', save_path=None):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.save_path = save_path
        self.best_state_dict = None

    def __call__(self, current_score, model):
        if self.best_score is None:
            self.best_score = current_score
            if self.save_path:
                torch.save(model.state_dict(), self.save_path)
                self.best_state_dict = torch.load(self.save_path, weights_only=True)
        elif (
                (self.mode == 'min' and current_score < self.best_score - self.min_delta) or
                (self.mode == 'max' and current_score > self.best_score + self.min_delta)
        ):
            self.best_score = current_score
            self.counter = 0
            if self.save_path:
                torch.save(model.state_dict(), self.save_path)
                self.best_state_dict = torch.load(self.save_path, weights_only=True)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total trainable parameters: {total_params:,}")


def f1_without_others(y_true, y_pred):
    # Ensure inputs are arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Assume y_true and y_pred are numpy arrays
    mask = (y_true != 0)  # Filter out 'Other' class (label 0)
    y_true_filtered = y_true[mask]
    y_pred_filtered = y_pred[mask]

    # Ensure arrays
    y_true_filtered = np.atleast_1d(y_true_filtered)
    y_pred_filtered = np.atleast_1d(y_pred_filtered)

    # Safe computation: only if both classes present in y_true
    valid_labels = sorted(set(y_true_filtered) | set(y_pred_filtered))
    # logger.debug(f"valid_labels: {valid_labels}")
    if len(valid_labels) >= 2:
        macro_f1 = f1_score(y_true_filtered, y_pred_filtered, labels=valid_labels, average='macro')
        weighted_f1 = f1_score(y_true_filtered, y_pred_filtered, labels=valid_labels, average='weighted')
    else:
        macro_f1 = 0  # or set to 0.0 if you prefer
        weighted_f1 = 0
    return macro_f1, weighted_f1


def pad_batch_tensor(xb_seq, xb_static, yb, device):
    xb_seq = pad_sequence(xb_seq, batch_first=True).to(device)
    xb_static = torch.stack(xb_static).to(device)

    if all(x is None for x in yb):
        yb = None
    else:
        # Ensure yb is a proper 1D tensor
        yb = torch.tensor(yb, dtype=torch.long).to(device)

    return xb_seq, xb_static, yb

