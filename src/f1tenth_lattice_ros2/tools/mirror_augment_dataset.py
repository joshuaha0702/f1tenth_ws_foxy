#!/usr/bin/env python3
"""
Mirror flip augmentation for F1Tenth training CSVs:
- steer -> -steer
- lidar_i -> lidar_{359 - i}
- desired_speed, odom_speed, time unchanged
"""

import sys
import os
import glob
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

def mirror_file(csv_file):
    if "_mirror" in csv_file:
        return
    out_file = csv_file.replace(".csv", "_mirror.csv")
    if os.path.exists(out_file):
        return

    df = pd.read_csv(csv_file)
    df_mirror = df.copy()

    # Invert steering angle
    df_mirror["steer"] = -df["steer"]

    # Invert LiDAR beams: beam i <-> beam (359 - i)
    lidar_cols = [f"lidar_{i}" for i in range(360)]
    flipped_cols = [f"lidar_{359 - i}" for i in range(360)]
    df_mirror[lidar_cols] = df[flipped_cols].values

    df_mirror.to_csv(out_file, index=False)

def main():
    if len(sys.argv) < 2:
        print("Usage: mirror_augment_dataset.py <dataset_dir>")
        sys.exit(1)

    target_dir = sys.argv[1]
    csv_files = glob.glob(os.path.join(target_dir, "**", "*.csv"), recursive=True)
    raw_files = [f for f in csv_files if "_mirror" not in f]

    print(f"Applying mirror augmentation to {len(raw_files)} files in {target_dir}...")
    with ProcessPoolExecutor() as executor:
        list(executor.map(mirror_file, raw_files))
    print(f"Successfully generated {len(raw_files)} mirror files!")

if __name__ == "__main__":
    main()
