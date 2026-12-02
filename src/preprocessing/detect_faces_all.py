
import argparse
from pathlib import Path

import cv2
import pandas as pd
from retinaface import RetinaFace

PROJECT = Path(__file__).resolve().parents[2]

METADATA_DIR = PROJECT / "data/processed/metadata"
FRAMES_DIR = PROJECT / "data/processed/frames"
FACES_DIR = PROJECT / "data/processed/faces"
REPORT_DIR = PROJECT / "reports/preprocessing"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

for split in splits:

    print(f"\n===== {split.upper()} =====")

    manifest = pd.read_csv(
        METADATA_DIR / f"{split}_manifest.csv"
    )

    df = manifest[
        manifest["Status"] == "Passed"
    ]

    if args.limit > 0:
        df = df.head(args.limit)

    records = []
    summaries = []

    for _, row in df.iterrows():

        video_id = (
            f"dia{int(row['Dialogue_ID'])}"
            f"_utt{int(row['Utterance_ID'])}"
        )

        frame_folder = FRAMES_DIR / split / video_id
        face_folder = FACES_DIR / split / video_id

        face_folder.mkdir(parents=True, exist_ok=True)

        frame_files = sorted(
            frame_folder.glob("*.jpg")
        )

        # Select up to 3 frames across the clip
        n = min(args.frames, len(frame_files))

        if n == 1:
            indices = [len(frame_files) // 2]
        elif n > 1:
            indices = sorted(set(
                round(i * (len(frame_files) - 1) / (n - 1))
                for i in range(n)
            ))
        else:
            indices = []

        selected_frames = [
            frame_files[i] for i in indices
        ]

        faces_saved = 0
        errors = 0

        for frame_file in selected_frames:

            image = cv2.imread(str(frame_file))

            if image is None:
                errors += 1
                continue

            height, width = image.shape[:2]

            try:
                detections = RetinaFace.detect_faces(
                    str(frame_file),
                    threshold=0.90
                )

            except Exception as error:
                print(f"Error: {video_id} - {error}")
                errors += 1
                continue

            if not isinstance(detections, dict):
                continue

            for face_num, detection in enumerate(
                detections.values(), start=1
            ):

                x1, y1, x2, y2 = map(
                    int,
                    detection["facial_area"]
                )

                x1 = max(0, min(x1, width))
                x2 = max(0, min(x2, width))
                y1 = max(0, min(y1, height))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = image[y1:y2, x1:x2]

                filename = (
                    f"{frame_file.stem}"
                    f"_face{face_num:02d}.jpg"
                )

                face_path = face_folder / filename

                if not cv2.imwrite(str(face_path), crop):
                    errors += 1
                    continue

                faces_saved += 1

                records.append({
                    "Split": split,
                    "Video_ID": video_id,
                    "Frame_Path": frame_file.relative_to(
                        PROJECT
                    ).as_posix(),
                    "Face_Path": face_path.relative_to(
                        PROJECT
                    ).as_posix(),
                    "Confidence": float(
                        detection["score"]
                    ),
                    "X1": x1,
                    "Y1": y1,
                    "X2": x2,
                    "Y2": y2,
                    "Speaker_Match": "Unverified"
                })

        summaries.append({
            "Split": split,
            "Video_ID": video_id,
            "Frames_Checked": len(selected_frames),
            "Faces_Detected": faces_saved,
            "Errors": errors
        })

        print(
            f"{video_id}: "
            f"{faces_saved} faces detected"
        )

    # Save detection report
    columns = [
        "Split", "Video_ID", "Frame_Path",
        "Face_Path", "Confidence",
        "X1", "Y1", "X2", "Y2",
        "Speaker_Match"
    ]

    pd.DataFrame(
        records, columns=columns
    ).to_csv(
        REPORT_DIR / f"face_detection_{split}.csv",
        index=False
    )

    pd.DataFrame(summaries).to_csv(
        REPORT_DIR / f"face_detection_summary_{split}.csv",
        index=False
    )

    print(f"\nVideos processed: {len(df)}")
    print(f"Faces detected: {len(records)}")

print("\nRetinaFace detection completed!")
