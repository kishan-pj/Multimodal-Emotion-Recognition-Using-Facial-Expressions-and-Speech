"""Extract 26 MFCC statistics per MELD utterance (13 means + 13 stds).

Run from the root of the local dissertation repository:
    python src/preprocessing/extract_audio_features.py --split all --limit 10
    python src/preprocessing/extract_audio_features.py --split all

Inputs:
    data/processed/metadata/{train,dev,test}_manifest.csv
    data/processed/audio/{train,dev,test}/diaX_uttY.wav
Outputs:
    data/processed/features/{train,dev,test}_mfcc.csv
    reports/preprocessing/{train,dev,test}_mfcc_issues.csv (if needed)

Safe to resume: completed records in each feature CSV are skipped. Original
annotations, video clips and WAV files are not modified.
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
METADATA_DIR = PROJECT / "data" / "processed" / "metadata"
AUDIO_DIR = PROJECT / "data" / "processed" / "audio"
FEATURE_DIR = PROJECT / "data" / "processed" / "features"
REPORT_DIR = PROJECT / "reports" / "preprocessing"

SAMPLE_RATE = 16000
N_MFCC = 13
SPLITS = ("train", "dev", "test")
BASE_COLS = [
    "Video_ID", "Dialogue_ID", "Utterance_ID", "Speaker",
    "Emotion", "Duration_Seconds",
]
FEATURE_COLS = [
    name
    for i in range(1, N_MFCC + 1)
    for name in (f"MFCC_{i}_mean", f"MFCC_{i}_std")
]
COLUMNS = BASE_COLS + FEATURE_COLS


def save_rows(path: Path, rows: list[dict]) -> None:
    """Write a checkpoint atomically, preserving consistent column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.drop_duplicates(subset=["Video_ID"], keep="last")
    temporary_path = path.with_suffix(".tmp")
    df.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def process_split(split: str, limit: int | None, checkpoint_every: int) -> None:
    manifest_path = METADATA_DIR / f"{split}_manifest.csv"
    output_path = FEATURE_DIR / f"{split}_mfcc.csv"
    issues_path = REPORT_DIR / f"{split}_mfcc_issues.csv"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing metadata manifest: {manifest_path}")

    manifest = pd.read_csv(manifest_path)
    required = {"Status", "Dialogue_ID", "Utterance_ID", "Speaker", "Emotion"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"{manifest_path.name} missing columns: {sorted(missing)}")

    manifest = manifest.loc[manifest["Status"] == "Passed"]
    if limit is not None:
        manifest = manifest.head(limit)

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        previous = pd.read_csv(output_path)
        bad_columns = set(COLUMNS) - set(previous.columns)
        if bad_columns:
            raise ValueError(
                f"Existing {output_path.name} is missing columns: {sorted(bad_columns)}. "
                "Move it aside before running this script."
            )
        rows = previous[COLUMNS].to_dict(orient="records")
        done = set(previous["Video_ID"].astype(str))
    else:
        rows = []
        done = set()

    issues = []
    succeeded = skipped = failed = 0
    print(f"\n===== {split.upper()} | selected {len(manifest)} =====", flush=True)

    for _, record in manifest.iterrows():
        dialogue_id = int(record["Dialogue_ID"])
        utterance_id = int(record["Utterance_ID"])
        video_id = f"dia{dialogue_id}_utt{utterance_id}"
        wav_file = AUDIO_DIR / split / f"{video_id}.wav"

        if video_id in done:
            skipped += 1
            continue

        if not wav_file.is_file():
            failed += 1
            issues.append({"Video_ID": video_id, "Issue": "Missing WAV file"})
            continue

        try:
            audio, sr = librosa.load(str(wav_file), sr=SAMPLE_RATE, mono=True)
            if len(audio) == 0 or not np.all(np.isfinite(audio)):
                raise ValueError("Empty audio or non-finite samples")

            # 25 ms window, 10 ms hop at 16 kHz; pad very short clips.
            if len(audio) < 400:
                audio = np.pad(audio, (0, 400 - len(audio)))

            mfcc = librosa.feature.mfcc(
                y=audio, sr=sr, n_mfcc=N_MFCC,
                n_fft=400, hop_length=160,
            )
            means = np.mean(mfcc, axis=1)
            stds = np.std(mfcc, axis=1)

            item = {
                "Video_ID": video_id,
                "Dialogue_ID": dialogue_id,
                "Utterance_ID": utterance_id,
                "Speaker": record["Speaker"],
                "Emotion": record["Emotion"],
                "Duration_Seconds": round(len(audio) / sr, 4),
            }
            for k in range(N_MFCC):
                item[f"MFCC_{k+1}_mean"] = float(means[k])
                item[f"MFCC_{k+1}_std"] = float(stds[k])

            rows.append(item)
            done.add(video_id)
            succeeded += 1

            if succeeded % checkpoint_every == 0:
                save_rows(output_path, rows)
                print(f"  New features: {succeeded}; already done: {skipped}", flush=True)

        except Exception as error:
            failed += 1
            issues.append({"Video_ID": video_id, "Issue": str(error)})
            print(f"  Failed {video_id}: {error}", flush=True)

    save_rows(output_path, rows)
    if issues:
        pd.DataFrame(issues).to_csv(issues_path, index=False)
        print(f"Issues saved: {issues_path}")
    elif issues_path.exists():
        # Avoid leaving an old issues report that could imply current failures.
        issues_path.unlink()

    print(f"Newly processed: {succeeded}")
    print(f"Already processed: {skipped}")
    print(f"Failed/missing WAV: {failed}")
    print(f"Total feature rows saved: {len(done)}")
    print(f"Feature CSV: {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be at least 1")

    selected = SPLITS if args.split == "all" else (args.split,)
    for split in selected:
        process_split(split, args.limit, args.checkpoint_every)
    print("\nMFCC extraction finished.")


if __name__ == "__main__":
    main()
