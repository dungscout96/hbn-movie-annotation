# Plan: Task Family B — Stimulus-Driven Dynamics Features

## Context

The user has an EEG movie annotation pipeline (`annotate.py`) that extracts per-frame visual features (24 columns + 512-dim CLIP embeddings) from 4 movies. They now need features for **Task Family B: Stimulus-driven dynamics**:

1. **Movie clip classification** — which movie is the subject watching?
2. **Temporal position regression** — where in the clip?
3. **Frame retrieval via cross-modal alignment** — CLIP + V-JEPA2 embeddings
4. **Event detection** — scene changes, emotional peaks, narrative junctures

**What already exists:**
- CLIP embeddings (512-dim) in `output/<movie>/clip_embeddings.npz`
- `scene_cut` (bool), `motion_energy` in parquet
- V-JEPA2 video features cached in `/u/dtyoung/Documents/tribev2/cache/` (The_Present done; user will run remaining 3 movies)

**What's missing:** movie identity labels, normalized temporal position, V-JEPA2 embeddings as .npz, temporal dynamics features for event detection.

---

## Deliverables

### A. `enrich_features.py` — Post-processing script (no GPU)

Reads each `output/<movie>/features.parquet`, adds derived columns, writes `features_enriched.parquet` (preserving originals).

#### New columns (12 total)

| Column | Type | Derivation | Task |
|--------|------|------------|------|
| `movie_name` | str | directory name | B.1 classification |
| `position_in_movie` | float [0,1] | `frame_idx / (total_frames - 1)` | B.2 regression |
| `position_sin` | float | `sin(2*pi*position)` | B.2 positional encoding |
| `position_cos` | float | `cos(2*pi*position)` | B.2 positional encoding |
| `motion_energy_delta` | float | `.diff()` of motion_energy | B.4 events |
| `luminance_delta` | float | `.diff()` of luminance_mean | B.4 events |
| `n_faces_delta` | float | `.diff()` of n_faces | B.4 events |
| `depth_mean_delta` | float | `.diff()` of depth_mean | B.4 events |
| `motion_energy_rmean_5s` | float | rolling mean (5s window) | B.4 baseline |
| `motion_energy_rstd_5s` | float | rolling std (5s window) | B.4 variability |
| `scene_cut_density_5s` | float | rolling sum of scene_cut over 5s | B.4 cut rate |
| `narrative_event_score` | float | composite z-score of |deltas| | B.4 event peaks |

#### Implementation
- Infer FPS from median of `timestamp_s.diff()`
- Window size = `int(5.0 * fps)` for 5-second rolling features
- Fill NaN edges (from `.diff()` / `.rolling()`) with 0
- CLI: `python enrich_features.py [--output-dir output]`
- Dependencies: pandas, numpy only (no GPU needed)

---

### B. `export_vjepa2.py` — Extract V-JEPA2 embeddings from TRIBE cache

Reads the V-JEPA2 features already cached by TRIBE v2 and saves them as simple .npz files in the movie annotation output directories.

#### Cache format (already computed)
- Location: `/u/dtyoung/Documents/tribev2/cache/neuralset.extractors.video.HuggingFaceVideo._get_data,release/...`
- Format: memory-mapped numpy arrays indexed by JSONL metadata
- Shape per movie chunk: `(T, 20, 1408)` — T timesteps at 2Hz, 20 layers, 1408-dim V-JEPA2 ViT-G
- Each JSONL entry has: `filename`, `offset`, `shape`, `dtype`, `frequency`, `duration`, `#key` (contains movie path)

#### Implementation
1. Scan JSONL index files in the cache directory
2. For each movie, find matching entries by movie filepath in `#key`
3. Read memory-mapped arrays, concatenate chunks for the same movie
4. Apply layer aggregation (mean across the 20 layers → shape `(T, 1408)`) to get a single embedding per timestep
5. Save as `output/<movie>/vjepa2_embeddings.npz` with:
   - `embeddings`: shape `(T, 1408)` float32
   - `timestamps`: shape `(T,)` float64 — time in seconds (at 2Hz)
   - `frequency`: scalar (2.0)
6. CLI: `python export_vjepa2.py [--cache-dir /u/dtyoung/Documents/tribev2/cache] [--output-dir output]`

**Note:** This reads directly from cache files (no GPU, no model loading). Requires Step C to populate the cache first.

---

### C. Run V-JEPA2 extraction for all 4 movies (GPU, Slurm)

Create `extract_vjepa2.py` in the tribev2 directory to process all 4 movies through TRIBE v2's feature extraction pipeline (populating the cache that Step B reads from).

#### `extract_vjepa2.py` (in `/u/dtyoung/Documents/tribev2/`)
Based on existing `test.py` pattern:
```python
from tribev2 import TribeModel
model = TribeModel.from_pretrained("facebook/tribev2", cache_folder="./cache")
for movie in ["The_Present", "despicable_me", "diary_of_a_whimpy_kid", "fun_with_fractals"]:
    path = f"/u/dtyoung/movie_annotation/movies/{movie}.mp4"
    df = model.get_events_dataframe(video_path=path)
    preds, segments = model.predict(events=df)
    print(f"{movie}: {preds.shape}")
```

#### `submit_vjepa2.sh` (in `/u/dtyoung/Documents/tribev2/`)
- Same Slurm config as existing `delta.slurm` (gpuA40x4, bbnv-delta-gpu, 40GB, 16 CPUs)
- Walltime: 1 hour (4 movies x ~9 min each ≈ 36 min)
- Runs: `srun uv run extract_vjepa2.py`

**After this completes**, run `export_vjepa2.py` (Step B) to convert cache → .npz files.

---

### D. Integrate into `annotate.py` for future runs

Add `movie_name` and `position_in_movie` directly into the per-frame records during processing.

#### Changes to `annotate.py`
1. **Line 90-92** (CPU features loop): Add `movie_name` and `position_in_movie` to each record
   - `movie_name` from the function parameter (already available)
   - `position_in_movie = frame_idx / max(total_frames - 1, 1)`
2. No other changes — V-JEPA2 extraction remains separate (TRIBE v2 pipeline), and temporal dynamics are post-hoc (need full movie context)

---

## Files to create/modify

| File | Action | GPU? |
|------|--------|------|
| `enrich_features.py` | **Create** — add temporal/event columns to parquet | No |
| `export_vjepa2.py` | **Create** — read TRIBE cache → .npz files | No |
| `tribev2/extract_vjepa2.py` | **Create** — run V-JEPA2 on all 4 movies | Yes (Slurm) |
| `tribev2/submit_vjepa2.sh` | **Create** — Slurm script for V-JEPA2 extraction | — |
| `annotate.py` | **Modify** — add movie_name + position_in_movie (2 lines) | — |

---

## Critical files to reference

- [annotate.py](annotate.py) — main pipeline, integration points at lines 90-92
- [features/clip_features.py](features/clip_features.py) — pattern for embedding output format (.npz with embeddings + indices)
- [features/motion.py](features/motion.py) — source of motion_energy, scene_cut being derived from
- TRIBE cache JSONL: `tribev2/cache/neuralset.extractors.video.HuggingFaceVideo._get_data,release/.../`*`-info.jsonl`

---

## Execution order

1. **Create** `enrich_features.py` and run locally (no GPU) → `features_enriched.parquet` for all 4 movies
2. **Create** `tribev2/extract_vjepa2.py` + `tribev2/submit_vjepa2.sh` → submit Slurm job to extract V-JEPA2 for all 4 movies
3. **After Slurm job completes**: Create and run `export_vjepa2.py` → `vjepa2_embeddings.npz` for all 4 movies
4. **Modify** `annotate.py` with movie_name + position_in_movie for future runs

## Verification

1. `python enrich_features.py` — confirm `features_enriched.parquet` has 36 columns (24 + 12 new)
2. Spot-check: `position_in_movie` ranges exactly [0, 1]; `narrative_event_score` spikes near `scene_cut=True` frames
3. After Slurm job: `python export_vjepa2.py` — confirm `vjepa2_embeddings.npz` shape `(T, 1408)` for all 4 movies
4. `python annotate.py --movie The_Present` — verify `movie_name` and `position_in_movie` columns in new parquet
