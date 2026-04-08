"""Export V-JEPA2 embeddings from TRIBE v2 cache to .npz files."""

import argparse
import json
import os
import re

import numpy as np

DEFAULT_CACHE_DIR = "/u/dtyoung/Documents/tribev2/cache"
MOVIES_DIR = "/u/dtyoung/movie_annotation/movies"
OUTPUT_DIR = "output"

# The video feature cache subdirectory pattern
VIDEO_CACHE_PREFIX = "neuralset.extractors.video.HuggingFaceVideo._get_data"

MOVIES = [
    "The_Present",
    "despicable_me",
    "diary_of_a_whimpy_kid",
    "fun_with_fractals",
]


def find_video_cache_dir(cache_dir: str) -> str | None:
    """Find the V-JEPA2 video feature cache directory."""
    for name in os.listdir(cache_dir):
        if name.startswith(VIDEO_CACHE_PREFIX):
            subdir = os.path.join(cache_dir, name)
            # Look for the actual config directory (contains data/)
            for entry in os.listdir(subdir):
                entry_path = os.path.join(subdir, entry)
                if os.path.isdir(entry_path) and os.path.exists(
                    os.path.join(entry_path, "data")
                ):
                    return entry_path
    return None


def parse_cache_key(key: str) -> tuple[str, float, float]:
    """Parse a cache key like '/path/to/movie.mp4_0.00_60.00' into (filepath, start, duration)."""
    match = re.match(r"^(.+\.mp4)_([0-9.]+)_([0-9.]+)$", key)
    if not match:
        raise ValueError(f"Cannot parse cache key: {key}")
    return match.group(1), float(match.group(2)), float(match.group(3))


def load_entries(cache_dir: str) -> list[dict]:
    """Load all JSONL entries from a cache directory."""
    entries = []
    for fname in os.listdir(cache_dir):
        if fname.endswith("-info.jsonl"):
            jsonl_path = os.path.join(cache_dir, fname)
            with open(jsonl_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
    return entries


def export_movie(
    movie_name: str, entries: list[dict], cache_dir: str, output_dir: str
) -> None:
    """Export V-JEPA2 embeddings for a single movie."""
    movie_path = os.path.join(MOVIES_DIR, f"{movie_name}.mp4")

    # Find all chunks for this movie
    chunks = []
    for entry in entries:
        filepath, start, duration = parse_cache_key(entry["#key"])
        if os.path.basename(filepath) == f"{movie_name}.mp4":
            chunks.append((start, duration, entry))

    if not chunks:
        print(f"  {movie_name}: no cached features found, skipping")
        return

    # Sort by start time
    chunks.sort(key=lambda x: x[0])

    # Load and concatenate embeddings
    all_embeddings = []
    all_timestamps = []
    frequency = chunks[0][2]["frequency"]

    for start, duration, entry in chunks:
        data_info = entry["data"]
        data_path = os.path.join(cache_dir, data_info["filename"])
        shape = tuple(data_info["shape"])
        dtype = data_info["dtype"]
        offset = data_info["offset"]

        # Memory-map the array: shape (T, 20, 1408)
        arr = np.memmap(data_path, dtype=dtype, mode="r", offset=offset, shape=shape)

        # Average across layers: (T, 20, 1408) -> (T, 1408)
        embeddings = np.mean(arr, axis=1)
        all_embeddings.append(embeddings)

        # Generate timestamps for this chunk
        n_steps = shape[0]
        timestamps = start + np.arange(n_steps) / frequency
        all_timestamps.append(timestamps)

    embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
    timestamps = np.concatenate(all_timestamps, axis=0).astype(np.float64)

    # Save
    out_dir = os.path.join(output_dir, movie_name)
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, "vjepa2_embeddings.npz")
    np.savez(npz_path, embeddings=embeddings, timestamps=timestamps, frequency=frequency)
    print(f"  {movie_name}: saved {npz_path} (shape: {embeddings.shape}, {len(timestamps)} timesteps at {frequency}Hz)")


def main():
    parser = argparse.ArgumentParser(
        description="Export V-JEPA2 embeddings from TRIBE v2 cache"
    )
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    video_cache = find_video_cache_dir(args.cache_dir)
    if video_cache is None:
        print(f"No V-JEPA2 video cache found in {args.cache_dir}")
        return

    print(f"Cache directory: {video_cache}")
    entries = load_entries(video_cache)
    print(f"Found {len(entries)} cached chunks\n")

    for movie in MOVIES:
        export_movie(movie, entries, video_cache, args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
