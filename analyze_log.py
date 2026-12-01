#!/usr/bin/env python3
"""
analyze_log.py — plot and smooth a teleoperation pose log.

Input CSV columns:
    stamp_secs, stamp_nsecs, pos_x, pos_y, pos_z, ori_x, ori_y, ori_z, ori_w

What it does
    1. Builds a time axis (s, starting at 0) and reports the sample rate.
    2. Plots raw position, orientation (quaternion) and the 3D path.
    3. Smooths everything with a Savitzky-Golay filter whose window is given
       in SECONDS (converted to samples using the measured sample rate).
       Quaternions are made sign-continuous before filtering and re-normalised
       afterwards, so the smoothed orientation is still a valid unit quaternion.
    4. Saves figures to figures/ and the smoothed data to data/<name>_smoothed.csv.

Usage
    python analyze_log.py                       # data/log3.csv, 1 s window
    python analyze_log.py data/log3.csv --window-sec 2 --show
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

REQUIRED = ["stamp_secs", "stamp_nsecs", "pos_x", "pos_y", "pos_z",
            "ori_x", "ori_y", "ori_z", "ori_w"]
POS = ["pos_x", "pos_y", "pos_z"]
QUAT = ["ori_x", "ori_y", "ori_z", "ori_w"]


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}; found {list(df.columns)}")
    t = df["stamp_secs"] + df["stamp_nsecs"] * 1e-9
    df["timestamp"] = t - t.iloc[0]
    return df


def make_quat_continuous(q: np.ndarray) -> np.ndarray:
    """Flip signs so consecutive quaternions lie in the same hemisphere (q ≡ -q)."""
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def smooth(df: pd.DataFrame, window_sec: float, polyorder: int) -> tuple[pd.DataFrame, int]:
    dt = float(np.median(np.diff(df["timestamp"].to_numpy())))
    win = int(round(window_sec / dt))
    win = max(win, polyorder + 2)
    if win % 2 == 0:
        win += 1
    if win > len(df):
        win = len(df) if len(df) % 2 else len(df) - 1

    out = df.copy()
    for c in POS:
        out[c] = savgol_filter(df[c].to_numpy(), win, polyorder)

    q = make_quat_continuous(df[QUAT].to_numpy())
    q = savgol_filter(q, win, polyorder, axis=0)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    out[QUAT] = q
    return out, win


def plot(df: pd.DataFrame, title: str, prefix: Path, plt) -> None:
    t = df["timestamp"].to_numpy()

    fig, ax = plt.subplots(figsize=(12, 5))
    for c in POS:
        ax.plot(t, df[c].to_numpy(), label=c, lw=1)
    ax.set(title=f"Position — {title}", xlabel="Time (s)", ylabel="Position (m)")
    ax.legend(); ax.grid(True, ls="--", alpha=0.6)
    fig.tight_layout(); fig.savefig(f"{prefix}_position.png", dpi=150)

    fig, ax = plt.subplots(figsize=(12, 5))
    for c in QUAT:
        ax.plot(t, df[c].to_numpy(), label=c, lw=1)
    ax.set(title=f"Orientation (quaternion) — {title}", xlabel="Time (s)", ylabel="Component")
    ax.legend(); ax.grid(True, ls="--", alpha=0.6)
    fig.tight_layout(); fig.savefig(f"{prefix}_orientation.png", dpi=150)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    x, y, z = (df[c].to_numpy() for c in POS)
    ax.plot(x, y, z, lw=1, label="path")
    ax.plot([x[0]], [y[0]], [z[0]], "go", ms=8, label="start")
    ax.plot([x[-1]], [y[-1]], [z[-1]], "rs", ms=8, label="end")
    ax.set(title=f"3D path — {title}", xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    ax.legend()
    fig.tight_layout(); fig.savefig(f"{prefix}_path3d.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", default="data/log3.csv")
    ap.add_argument("--window-sec", type=float, default=1.0,
                    help="Savitzky-Golay window length in seconds (default 1.0)")
    ap.add_argument("--polyorder", type=int, default=2)
    ap.add_argument("--show", action="store_true", help="open plot windows")
    args = ap.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(args.csv)
    df = load(path)
    dt = float(np.median(np.diff(df["timestamp"].to_numpy())))
    print(f"{path}: {len(df)} samples, {df['timestamp'].iloc[-1]:.1f} s, ~{1/dt:.1f} Hz")

    sm, win = smooth(df, args.window_sec, args.polyorder)
    print(f"Savitzky-Golay window: {win} samples (~{win*dt:.2f} s), order {args.polyorder}")

    figdir = Path("figures"); figdir.mkdir(exist_ok=True)
    plot(df, "raw", figdir / f"{path.stem}_raw", plt)
    plot(sm, "smoothed", figdir / f"{path.stem}_smoothed", plt)

    noise = (df[POS] - sm[POS]).std()
    print("Position noise estimate (std of raw - smoothed, m):")
    print(noise.to_string())

    out_csv = path.with_name(f"{path.stem}_smoothed.csv")
    sm.drop(columns="timestamp").to_csv(out_csv, index=False)
    print(f"Saved smoothed data -> {out_csv}; figures -> {figdir}/")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
