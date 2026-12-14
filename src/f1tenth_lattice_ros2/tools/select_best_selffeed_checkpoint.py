#!/usr/bin/env python3
"""
Select the checkpoint with the lowest self-fed steering RMSE
from <model_stem>_loss.csv, copy it to <best_out_path>, and print the selection summary.
"""

import argparse
import os
import shutil
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", help="Base model path, e.g. .../ego_norm_ds30_all75_hscale1_ep100.pth")
    parser.add_argument("best_out_path", help="Output path for best self-val model")
    args = parser.parse_args()

    stem, ext = os.path.splitext(args.model_path)
    loss_csv = f"{stem}_loss.csv"
    df = pd.read_csv(loss_csv)
    sf_df = df.dropna(subset=["val_selffeed_steer_rmse_deg", "val_selffeed_loss"])
    if sf_df.empty:
        raise SystemExit(f"No self-fed validation scores in {loss_csv}")

    print("=" * 75)
    print(f"Self-Feeding Validation Summary for {os.path.basename(args.model_path)}")
    print("=" * 75)
    for _, row in sf_df.iterrows():
        ep = int(row["epoch"])
        sf_loss = float(row["val_selffeed_loss"])
        sf_steer = float(row.get("val_selffeed_steer_rmse_deg", 0.0))
        sf_speed = float(row.get("val_selffeed_speed_rmse_mps", 0.0))
        print(f"  Epoch {ep:03d} | val_selffeed_loss: {sf_loss:.6f} | steer RMSE: {sf_steer:.3f} deg | speed RMSE: {sf_speed:.3f} m/s")

    best_row = sf_df.loc[sf_df["val_selffeed_steer_rmse_deg"].idxmin()]
    best_ep = int(best_row["epoch"])
    best_loss = float(best_row["val_selffeed_loss"])
    best_steer = float(best_row.get("val_selffeed_steer_rmse_deg", 0.0))
    best_speed = float(best_row.get("val_selffeed_speed_rmse_mps", 0.0))

    cand_ckpt = f"{stem}_ep{best_ep:03d}{ext}"
    if not os.path.exists(cand_ckpt):
        raise FileNotFoundError(cand_ckpt)

    print("-" * 75)
    print(f"🎯 Selected Best Self-Val Checkpoint (by Steer RMSE): Epoch {best_ep:03d} ({os.path.basename(cand_ckpt)})")
    print(f"   steer RMSE = {best_steer:.3f} deg | speed RMSE = {best_speed:.3f} m/s (val_selffeed_loss = {best_loss:.6f})")
    print("=" * 75)

    # Backup teacher-forced best if overwriting base model_path
    if os.path.exists(args.model_path) and os.path.abspath(cand_ckpt) != os.path.abspath(args.model_path):
        teacher_backup = f"{stem}_best_teacher{ext}"
        if not os.path.exists(teacher_backup):
            shutil.copy2(args.model_path, teacher_backup)
        shutil.copy2(cand_ckpt, args.model_path)

    shutil.copy2(cand_ckpt, args.best_out_path)
    print(f"✅ Copied best self-val checkpoint to:\n   - {args.best_out_path}\n   - {args.model_path}")


if __name__ == "__main__":
    main()
