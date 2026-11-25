
import argparse
import subprocess
from pathlib import Path

import pandas as pd
import imageio_ffmpeg

# ==========================================
# 1. Project directories
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

METADATA_DIR = PROJECT / "data/processed/metadata"
AUDIO_DIR = PROJECT / "data/processed/audio"

SPLITS = ["train", "dev", "test"]
SAMPLE_RATE = 16000

# ==========================================
# 2. Command-line arguments
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["train", "dev", "test", "all"],
    default="all"
)

parser.add_argument(
    "--limit",
    type=int,
    default=None
)

args = parser.parse_args()

if args.limit is not None and args.limit <= 0:
    parser.error("--limit must be positive")

selected_splits = (
    SPLITS if args.split == "all"
    else [args.split]
)

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

# ==========================================
# 3. Process each dataset split
# ==========================================

for split in selected_splits:

    print(f"\n===== {split.upper()} =====")

    manifest = METADATA_DIR / f"{split}_manifest.csv"

    df = pd.read_csv(manifest)
    df = df[df["Status"] == "Passed"]

    if args.limit is not None:
        df = df.head(args.limit)

    output_dir = AUDIO_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)

    extracted = 0
    skipped = 0
    failed = 0

    # ======================================
    # 4. Extract audio from videos
    # ======================================

    for _, row in df.iterrows():

        dialogue_id = int(row["Dialogue_ID"])
        utterance_id = int(row["Utterance_ID"])

        video_id = f"dia{dialogue_id}_utt{utterance_id}"

        video_path = PROJECT / str(row["Video_Path"])
        audio_path = output_dir / f"{video_id}.wav"

        # Skip previously extracted WAV files
        if (
            audio_path.is_file()
            and audio_path.stat().st_size > 44
        ):
            skipped += 1
            continue

        if not video_path.is_file():
            failed += 1
            print(f"Missing video: {video_id}")
            continue

        command = [
            ffmpeg,
            "-nostdin",
            "-loglevel", "error",
            "-y",
            "-i", str(video_path),
            "-vn",
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            str(audio_path)
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True
            )

            if (
                result.returncode == 0
                and audio_path.is_file()
                and audio_path.stat().st_size > 44
            ):
                extracted += 1

            else:
                failed += 1
                audio_path.unlink(missing_ok=True)
                print(f"Failed: {video_id}")
                print(result.stderr[-300:])

        except Exception as error:
            failed += 1
            audio_path.unlink(missing_ok=True)
            print(f"Error: {video_id} - {error}")

        processed = extracted + skipped + failed

        if processed % 500 == 0:
            print(f"Processed: {processed}/{len(df)}")

    print(f"Total selected: {len(df)}")
    print(f"Newly extracted: {extracted}")
    print(f"Already existing: {skipped}")
    print(f"Failed: {failed}")

print("\nAudio extraction finished!")
