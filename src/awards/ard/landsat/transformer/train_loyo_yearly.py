#!/usr/bin/env python
# coding: utf-8

import argparse
import logging
import sys
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from awards.ard.landsat.transformer.const import (
    DEF_DEVICE,
    DEF_DROPOUT,
    DEF_N_LAYERS,
    GEN,
    N_CHANNEL,
    N_CLASS,
    N_EPOCH,
    N_STATIC,
    N_WORKER,
    PERSISTENT_WORKERS,
    YEAR_17_23,
)
from awards.ard.landsat.transformer.core import (
    CropTransformer,
    cal_f1,
    collate_fn,
    load_data_by_years_from_csv,
    print_metrics,
    seed_worker,
    weighted_cross_entropy_loss,
)
from awards.transformer.core import EarlyStopping
from awards.util import dl_util, file_util

logger = logging.getLogger(__name__)


def train(val_year, lr, batch_size, d_model, n_layers, run_name, in_csv, outdir,
          num_workers=N_WORKER, persistent_workers=PERSISTENT_WORKERS, device=DEF_DEVICE, dropout=DEF_DROPOUT,
          without_overwrite=False):
    model_path = f"{outdir}/loyo.{run_name}.model"
    out_csv = f"{outdir}/loyo.{run_name}.stat_per_epoch.csv"
    if not without_overwrite and file_util.exists(model_path) and file_util.exists(out_csv):
        logger.warning(f"outputs exist, skip. model: {model_path}, stat: {out_csv}")
        return

    train_years = [y for y in YEAR_17_23 if y != val_year]
    logger.info(f"----- Fold: Validate on {val_year}, Training on {train_years} ----")

    X_seq_train, X_static_train, y_train = load_data_by_years_from_csv(in_csv, train_years)
    X_seq_val, X_static_val, y_val = load_data_by_years_from_csv(in_csv, [val_year], shuffle=False)
    logger.info(f"X_seq_train shape: {X_seq_train.shape}, X_static_train shape: {X_static_train.shape}, "
                f"X_seq_val shape: {X_seq_val.shape}, X_static_val shape: {X_static_val.shape}")

    # ---- Datasets and Loaders ----
    logger.info(f"X_seq_train shape: {X_seq_train.shape}, X_static_train shape: {X_static_train.shape}, "
                f"X_seq_val shape: {X_seq_val.shape}, X_static_val shape: {X_static_val.shape}")

    logger.info("generate train/val datasets")
    train_dataset = TensorDataset(X_seq_train, X_static_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
                              num_workers=num_workers, pin_memory=True, persistent_workers=persistent_workers,
                              worker_init_fn=seed_worker, generator=GEN)

    val_dataset = TensorDataset(X_seq_val, X_static_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                            num_workers=num_workers, pin_memory=True, persistent_workers=persistent_workers,
                            worker_init_fn=seed_worker, generator=GEN)

    # ---- initialize model
    logger.info("initialize model")
    model = CropTransformer(in_channels=N_CHANNEL, static_dim=N_STATIC, n_classes=N_CLASS, d_model=d_model,
                            num_layers=n_layers, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = weighted_cross_entropy_loss(y_train, device)

    logger.info("generate early stopper")
    early_stopper = EarlyStopping(patience=10, min_delta=0.0005, mode='max', save_path=model_path)

    f1_corn_dict = {val_year: []}
    f1_soy_dict = {val_year: []}
    av_f1_finals = {val_year: []}
    train_losses = {val_year: []}
    val_losses = {val_year: []}

    logger.info("train in epochs")
    for epoch in range(1, N_EPOCH + 1):
        logger.info(f"train epoch: {epoch}")
        dl_util.log_memory_usage(f"epoch {epoch}")
        model.train()
        epoch_train_losses = []
        for xb_seq, xb_static, yb, in train_loader:
            xb_seq = xb_seq.to(device)
            xb_static = xb_static.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb_seq, xb_static)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_train_losses.append(loss.item())

        avg_train_loss = np.mean(epoch_train_losses)
        train_losses[val_year].append(avg_train_loss)

        logger.info(f"val epoch: {epoch}")
        model.eval()

        epoch_val_losses = []
        all_preds, all_targets = [], []
        with torch.no_grad():
            for xb_seq, xb_static, yb in val_loader:
                xb_seq = xb_seq.to(device)
                xb_static = xb_static.to(device)
                yb = yb.to(device)
                outputs = model(xb_seq, xb_static)
                loss = criterion(outputs, yb)
                epoch_val_losses.append(loss.item())

                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(yb.cpu().numpy())
        logger.info(f"Target class distribution: {Counter(all_targets)}")
        logger.info(f"Predicted class distribution: {Counter(all_preds)}")

        f1_corn, f1_soy, ave_f1_corn_soy, macro_f1, weighted_f1, macro_f1_corn_soy, weighted_f1_corn_soy = \
            cal_f1(all_targets, all_preds, msg=f"Epoch {epoch}")
        print_metrics(all_targets, all_preds, msg=f"Epoch {epoch}")

        avg_val_loss = np.mean(epoch_val_losses)
        val_losses[val_year].append(avg_val_loss)

        f1_corn_dict[val_year].append(f1_corn)
        f1_soy_dict[val_year].append(f1_soy)
        av_f1_finals[val_year].append(ave_f1_corn_soy)

        logger.info(f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                    f"f1_corn: {round(f1_corn, 4)}, f1_soy: {round(f1_soy, 4)}, ave_f1_corn_soy: {round(ave_f1_corn_soy, 4)}")
        # test.no early.stop
        if epoch > 5:  # warm start and only use early-stopping after epoch 5
            early_stopper(ave_f1_corn_soy, model)
            if early_stopper.early_stop:
                logger.info(f"Early stopping triggered at epoch {epoch}, best_score: {early_stopper.best_score:4f}")
                break
        else:
            logger.warning(f"Epoch {epoch} | skip early_stopper")
        dl_util.log_memory_usage(f"epoch {epoch} end")

    # ------------------------------ Load best model
    logger.info(f"best model: {early_stopper.save_path}")

    # Aggregate results
    stat_df = pd.DataFrame({"val_year": [], "epoch": [], "train_loss": [], "val_loss": [], "ave_f1_corn_soy": []})
    for epoch, (tr_loss, vl_loss, f1_corn, f1_soy, ave_f1_corn_soy) in \
            enumerate(zip(train_losses[val_year], val_losses[val_year],
                          f1_corn_dict[val_year], f1_soy_dict[val_year], av_f1_finals[val_year])):
        stat_df = pd.concat([stat_df, pd.DataFrame([{
            "val_year": val_year, "epoch": epoch + 1, "train_loss": tr_loss, "val_loss": vl_loss,
            "f1_corn": f1_corn, "f1_soy": f1_soy, "ave_f1_corn_soy": ave_f1_corn_soy,
        }])])

    stat_df.to_csv(out_csv, index=False)


def do(val_year, learning_rate, batch_size, d_model, n_layers, in_csv, outdir, num_workers, persistent_workers, device,
       dropout):
    run_name = f"lr{learning_rate}_bs{batch_size}_dm{d_model}_dp{dropout}_val{val_year}"
    logger.info(f"Running {run_name}")

    train(
        val_year=val_year,
        lr=learning_rate,
        batch_size=batch_size,
        d_model=d_model,
        n_layers=n_layers,
        run_name=run_name,
        in_csv=in_csv,
        outdir=outdir,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        device=device,
        dropout=dropout
    )

    logger.info(f"{run_name} done")


def main():
    parser = argparse.ArgumentParser(description="train transformer")
    parser.add_argument("-i",
                        "--in_csv",
                        required=True,
                        help="input csv file")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    parser.add_argument("-learning_rate",
                        "--learning_rate",
                        required=True,
                        type=float,
                        help="learning_rate")
    parser.add_argument("-batch_size",
                        "--batch_size",
                        required=True,
                        type=int,
                        help="batch_size")
    parser.add_argument("-d_model",
                        "--d_model",
                        required=True,
                        type=int,
                        help="d_model")
    parser.add_argument("-d",
                        "--device",
                        required=False,
                        default=DEF_DEVICE,
                        help="device")
    parser.add_argument("-n_layers",
                        "--n_layers",
                        required=False,
                        type=int,
                        default=DEF_N_LAYERS,
                        help="num_layers")
    parser.add_argument("-y",
                        "--val_year",
                        required=True,
                        type=int,
                        help="leaving-out validation year")
    parser.add_argument("-num_workers",
                        "--num_workers",
                        required=False,
                        type=int,
                        default=N_WORKER,
                        help="num_layers")
    parser.add_argument("-dropout",
                        "--dropout",
                        required=False,
                        type=float,
                        default=DEF_DROPOUT,
                        help="dropout")
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    in_csv = args.in_csv
    outdir = args.outdir
    learning_rate = args.learning_rate
    batch_size = args.batch_size
    d_model = args.d_model
    device = args.device
    val_year = args.val_year
    n_layers = args.n_layers
    num_workers = args.num_workers
    dropout = args.dropout

    file_util.mkdir(outdir)

    if device is not None and device != DEF_DEVICE:
        device = torch.device(device)
    if num_workers > 0:
        persistent_workers = True
    else:
        persistent_workers = PERSISTENT_WORKERS

    logger.info(f"current device: {device}")
    do(val_year, learning_rate, batch_size, d_model, n_layers, in_csv, outdir, num_workers, persistent_workers, device,
       dropout)


if __name__ == '__main__':
    try:
        logger.info("train_loyo_yearly starting...")
        begin_time = datetime.now()
        main()

        logger.info("train_loyo_yearly all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
