#!/usr/bin/env python3
"""
Assemble Real-Car166-Clip 8,000 Dataset (Steer in [-0.28, +0.28] rad, Speed in [0.5, 2.0] m/s):
1. Base 3,600 CW episodes (excluding 12 OOD hold-outs and excluding all synthetic_stop):
    - 1,200 ep: Solo all75 (sorted by lowest |steer|>0.28 fraction)
    - 1,200 ep: FSM aggressive overtaking (sorted by lowest |steer|>0.28 fraction)
    - 1,200 ep: Narrow H2H (sorted by lowest |steer|>0.28 fraction -> removes the top 440 high-steering episodes!)
2. Real Track 200 raw CW episodes (collected with max_steering_angle = 0.28 rad, speed >= 0.5 m/s):
    - 50 ep: 1015 H2H
    - 50 ep: 1015 Solo
    - 50 ep: 1105 H2H
    - 50 ep: 1105 Solo
3. 2x Oversampling on Real Tracks -> 400 real CW episodes
4. Total 4,000 CW episodes
5. Full offline mirroring -> 4,000 CW + 4,000 CCW = 8,000 total episodes (50:50 symmetry)
"""

import os
import glob
import csv
import shutil

OOD_HOLD_OUTS = [
    'Simple_n04', 'Spline_n04', 'Freeform_n04',
    'Freeform_f04', 'Simple', 'Simple_augmented', 'Simple_v07', 'Simple_v15',
    'Spline_s04', 'interlagos_track', 'monza_track', 'silverstone_track'
]

def is_ood(filepath):
    base = os.path.basename(filepath)
    for ood in OOD_HOLD_OUTS:
        if base.startswith(ood + "_ep") or base.startswith(ood + "."):
            return True
        if ood == 'Simple' and base.startswith('Simple_ep'):
            return True
    return False

def score_episode(filepath, steer_limit=0.28):
    """Returns (fraction of steps exceeding steer_limit, max_abs_steer, filepath)."""
    try:
        with open(filepath, 'r') as fp:
            reader = csv.DictReader(fp)
            steers = [abs(float(row['steer'])) for row in reader]
        if not steers:
            return (1.0, 999.0, filepath)
        frac = sum(1 for s in steers if s > steer_limit) / len(steers)
        return (frac, max(steers), filepath)
    except Exception:
        return (1.0, 999.0, filepath)

def select_top_clean(pool_files, target_count=1200, name=""):
    scored = [score_episode(f) for f in pool_files]
    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    selected = [x[2] for x in scored[:target_count]]
    max_frac = scored[min(target_count - 1, len(scored) - 1)][0] if scored else 0.0
    avg_frac = sum(x[0] for x in scored[:target_count]) / max(1, len(selected))
    print(f"  [{name}] Selected {len(selected)} / {len(pool_files)} "
          f"(avg |steer|>0.28: {avg_frac*100:.2f}%, worst selected ep: {max_frac*100:.2f}%)")
    return selected

DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../data"))
DEST_DIR = os.path.join(DATA_ROOT, "train_mix_real_car166_8000/car1")
os.makedirs(DEST_DIR, exist_ok=True)

if os.listdir(DEST_DIR):
    raise SystemExit(f"Refusing to replace existing dataset in {DEST_DIR}")

print("=" * 75)
print("Assembling Real-Car166 8,000 Dataset (Step 1: 4,000 Raw CW Episodes)")
print("=" * 75)

# 1. FSM Aggressive (1,200) - no synthetic_stop
fsm_pool = sorted([
    f for f in glob.glob(f'{DATA_ROOT}/recollect_fsm_v1/train_mix_clean/car1/*.csv')
    if '_mirror' not in f and 'synthetic' not in f and 'synth' not in f and not is_ood(f)
])
selected_fsm = select_top_clean(fsm_pool, 1200, "FSM Overtake")

# 2. Narrow H2H (1,200 out of 1,640) - removes the top 440 high-steering episodes
narrow_pool = sorted([
    f for f in glob.glob(f'{DATA_ROOT}/narrow_h2h/clean_csv/car1/*.csv')
    if '_mirror' not in f and not is_ood(f)
])
selected_narrow = select_top_clean(narrow_pool, 1200, "Narrow H2H")

# 3. Solo all75 (1,200 out of 1,498)
solo_pool = sorted([
    f for f in glob.glob(f'{DATA_ROOT}/solo_all75/clean_csv/car1/*.csv')
    if '_mirror' not in f and not is_ood(f)
])
selected_solo = select_top_clean(solo_pool, 1200, "Solo all75")

def link_file(src, prefix):
    base = os.path.basename(src)
    dest = os.path.join(DEST_DIR, f"{prefix}_{base}")
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)

for f in selected_fsm:
    link_file(f, "fsm")
for f in selected_narrow:
    link_file(f, "h2h")
for f in selected_solo:
    link_file(f, "solo")

# 4. Real Tracks (0.28 rad newly collected)
REAL_1015_H2H = f'{DATA_ROOT}/real_map_1015_h2h_028/map_20261015_142409/csv'
REAL_1015_SOLO = f'{DATA_ROOT}/real_map_1015_solo_028/map_20261015_142409/csv'
REAL_1105_H2H = f'{DATA_ROOT}/real_map_1105_h2h_028/map_20261105_194843/csv'
REAL_1105_SOLO = f'{DATA_ROOT}/real_map_1105_solo_028/map_20261105_194843/csv'

def get_clean_pool(csv_dir, max_count=50):
    files = sorted([f for f in glob.glob(os.path.join(csv_dir, "car1_*.csv")) if "_mirror" not in f])
    if len(files) < max_count:
        raise RuntimeError(f"Error: Only {len(files)} clean car1 episodes found in {csv_dir}, expected at least {max_count}!")
    return files[:max_count]

pool_1015_h2h = get_clean_pool(REAL_1015_H2H, 50)
pool_1015_solo = get_clean_pool(REAL_1015_SOLO, 50)
pool_1105_h2h = get_clean_pool(REAL_1105_H2H, 50)
pool_1105_solo = get_clean_pool(REAL_1105_SOLO, 50)

print(f"  [Real 1015 H2H]  {len(pool_1015_h2h)} / 50")
print(f"  [Real 1015 Solo] {len(pool_1015_solo)} / 50")
print(f"  [Real 1105 H2H]  {len(pool_1105_h2h)} / 50")
print(f"  [Real 1105 Solo] {len(pool_1105_solo)} / 50")

def link_real_oversampled(file_list, prefix, oversample=2):
    count = 0
    for f in file_list:
        base = os.path.basename(f)
        for k in range(oversample):
            dest = os.path.join(DEST_DIR, f"real_{prefix}_copy{k}_{base}")
            try:
                os.link(f, dest)
            except OSError:
                shutil.copy2(f, dest)
            count += 1
    return count

c_1015_h2h = link_real_oversampled(pool_1015_h2h, "1015_h2h", 2)
c_1015_solo = link_real_oversampled(pool_1015_solo, "1015_solo", 2)
c_1105_h2h = link_real_oversampled(pool_1105_h2h, "1105_h2h", 2)
c_1105_solo = link_real_oversampled(pool_1105_solo, "1105_solo", 2)

total_real = c_1015_h2h + c_1015_solo + c_1105_h2h + c_1105_solo
print(f"Total oversampled real episodes added: {total_real} (Expected: 400)")

total_cw = len(glob.glob(os.path.join(DEST_DIR, "*.csv")))
print("=" * 75)
print(f"Phase 1 Complete: {total_cw} CW episodes assembled at {DEST_DIR} (Expected: 4,000)")
print("=" * 75)
