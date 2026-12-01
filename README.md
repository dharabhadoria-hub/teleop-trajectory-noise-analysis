# Teleoperation Trajectory — Noise Analysis & Smoothing

Analysis of a recorded teleoperation end-effector pose log (`data/log3.csv`,
27,738 samples ≈ 555 s at ~30 Hz; columns `stamp_secs, stamp_nsecs, pos_x..z, ori_x..w`).

`analyze_log.py`:
1. builds a time axis and reports the sample rate,
2. plots raw position, quaternion orientation and the 3D path,
3. smooths with a Savitzky–Golay filter (window in **seconds**, default 1 s),
   keeping quaternions sign-continuous and re-normalised,
4. prints a per-axis noise estimate and saves figures + `data/log3_smoothed.csv`.

## Run
```bash
pip install -r requirements.txt
python analyze_log.py                          # defaults: data/log3.csv, 1 s window
python analyze_log.py data/log3.csv --window-sec 2 --show
```

Result on `log3.csv` (1 s window): position noise std ≈ 0.10 mm (x), 0.10 mm (y), 0.15 mm (z).

## Changes in this cleanup
- Merged `noiselog3.py` (raw plots) and `smooth_log3.py` (smoothed plots) into one script.
- The old fixed window of 8001 samples was ≈265 s at 30 Hz — about half the recording —
  which flattened the real motion. The window is now specified in seconds.
- Smoothed quaternions are re-normalised (independently filtered components are not unit length).
