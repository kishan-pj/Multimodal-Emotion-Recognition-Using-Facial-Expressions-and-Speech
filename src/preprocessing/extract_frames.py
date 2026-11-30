
import argparse
from pathlib import Path

import cv2
import pandas as pd

# ======================================
# 1. Project directories
# ======================================

PROJECT = Path(__file__).resolve().parents[2]

METADATA_DIR = PROJECT / "data/processed/metadata"
OUTPUT_DIR = PROJECT / "data/processed/frames"

# ======================================
# 2. Arguments
# ======================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["train", "dev", "test", "all"],
    default="all"
)

parser.add_argument(
    "--limit",
    type=int,
    default=10,
    help="Videos per split; 0 means all"
)

parser.add_argument(
    "--frames",
    type=int,
    default=3
)

args = parser.parse_args()

if args.limit < 0 or args.frames < 1:
    parser.error("Invalid limit or frame count")

splits = (
    ["train", "dev", "test"]
    if args.split == "all"
    else [args.split]
)

# ======================================
# 3. Process each dataset
# ======================================

for split in splits:

    print(f"\n===== {split.upper()} =====")

    manifest = pd.read_csv(
        METADATA_DIR / f"{split}_manifest.csv"
    )

    df = manifest[manifest["Status"] == "Passed"]

    if args.limit > 0:
        df = df.head(args.limit)

    extracted = 0
    skipped = 0
    failed = 0

    for _, row in df.iterrows():

        video_id = (
            f"dia{int(row['Dialogue_ID'])}"
            f"_utt{int(row['Utterance_ID'])}"
        )

        video_path = PROJECT / str(row["Video_Path"])

        frame_dir = OUTPUT_DIR / split / video_id
        frame_dir.mkdir(parents=True, exist_ok=True)

        # Keep frames already extracted
        if list(frame_dir.glob("*.jpg")):
            skipped += 1
            continue

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            failed += 1
            print("Cannot open:", video_id)
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or total_frames <= 0:
            failed += 1
            cap.release()
            continue

        # Sample frames throughout each clip
        indices = sorted(set(
            min(
                total_frames - 1,
                int(
                    (i + 0.5)
                    * total_frames
                    / args.frames
                )
            )
            for i in range(args.frames)
        ))

        saved = 0

        for frame_index in indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index
            )

            success, frame = cap.read()

            if not success:
                continue

            timestamp_ms = round(
                frame_index / fps * 1000
            )

            filename = (
                f"frame_{frame_index:06d}"
                f"_t{timestamp_ms:06d}ms.jpg"
            )

            if cv2.imwrite(
                str(frame_dir / filename),
                frame
            ):
                saved += 1

        cap.release()

        if saved > 0:
            extracted += 1
        else:
            failed += 1
            print("No frames saved:", video_id)

    print("Selected:", len(df))
    print("Newly processed videos:", extracted)
    print("Already processed:", skipped)
    print("Failed:", failed)

print("\nFrame extraction finished!")
