"""Post-process feature parquets: add movie identity, temporal position, and event detection columns."""

import argparse
import os

import numpy as np
import pandas as pd

OUTPUT_DIR = "output"

# Columns to compute frame-to-frame deltas for
DELTA_COLUMNS = {
    "motion_energy": "motion_energy_delta",
    "luminance_mean": "luminance_delta",
    "n_faces": "n_faces_delta",
    "depth_mean": "depth_mean_delta",
}

ROLLING_WINDOW_SEC = 5.0


def enrich_movie(movie_name: str, output_dir: str) -> None:
    """Add derived Task Family B columns to a movie's feature parquet."""
    parquet_path = os.path.join(output_dir, movie_name, "features.parquet")
    if not os.path.exists(parquet_path):
        print(f"  Skipping {movie_name}: {parquet_path} not found")
        return

    df = pd.read_parquet(parquet_path)
    total_frames = len(df)
    print(f"  {movie_name}: {total_frames} frames")

    # --- B.1: Movie identity ---
    df["movie_name"] = movie_name

    # --- B.2: Temporal position ---
    df["position_in_movie"] = df["frame_idx"] / max(total_frames - 1, 1)
    df["position_sin"] = np.sin(2 * np.pi * df["position_in_movie"])
    df["position_cos"] = np.cos(2 * np.pi * df["position_in_movie"])

    # --- B.4: Event detection features ---
    # Infer FPS from timestamp differences
    ts_diff = df["timestamp_s"].diff().dropna()
    fps = 1.0 / ts_diff.median() if len(ts_diff) > 0 and ts_diff.median() > 0 else 24.0
    window = max(int(ROLLING_WINDOW_SEC * fps), 1)

    # Frame-to-frame deltas
    for src_col, dst_col in DELTA_COLUMNS.items():
        if src_col in df.columns:
            df[dst_col] = df[src_col].diff().fillna(0.0)

    # Rolling statistics on motion energy
    if "motion_energy" in df.columns:
        df["motion_energy_rmean_5s"] = (
            df["motion_energy"].rolling(window, min_periods=1).mean()
        )
        df["motion_energy_rstd_5s"] = (
            df["motion_energy"].rolling(window, min_periods=1).std().fillna(0.0)
        )

    # Scene cut density (cuts per 5s window)
    if "scene_cut" in df.columns:
        df["scene_cut_density_5s"] = (
            df["scene_cut"].astype(float).rolling(window, min_periods=1).sum()
        )

    # Composite narrative event score: z-scored sum of absolute deltas
    delta_cols = [c for c in DELTA_COLUMNS.values() if c in df.columns]
    if delta_cols:
        abs_deltas = df[delta_cols].abs()
        # Z-score each delta column, then average
        z_scores = abs_deltas.apply(
            lambda col: (col - col.mean()) / col.std() if col.std() > 0 else 0.0
        )
        df["narrative_event_score"] = z_scores.mean(axis=1)
    else:
        df["narrative_event_score"] = 0.0

    # Save enriched parquet
    out_path = os.path.join(output_dir, movie_name, "features_enriched.parquet")
    df.to_parquet(out_path, index=False)
    print(f"  Saved {out_path} ({len(df)} rows, {len(df.columns)} columns)")


def main():
    parser = argparse.ArgumentParser(
        description="Enrich feature parquets with Task Family B columns"
    )
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()

    print("Enriching feature parquets...")
    for movie_name in sorted(os.listdir(args.output_dir)):
        movie_dir = os.path.join(args.output_dir, movie_name)
        if os.path.isdir(movie_dir) and not movie_name.startswith("."):
            enrich_movie(movie_name, args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
