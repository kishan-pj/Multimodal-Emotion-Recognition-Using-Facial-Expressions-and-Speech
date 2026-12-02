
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

FACE_COLUMNS = [
    "Split", "Video_ID", "Frame_Path",
    "Face_Path", "Confidence",
    "X1", "Y1", "X2", "Y2", "Speaker_Match"
]

SUMMARY_COLUMNS = [
    "Split", "Video_ID", "Frames_Checked",
    "Faces_Detected", "Errors"
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["train", "dev", "test"],
    default="train"
)

parser.add_argument(
    "--limit", type=int, default=100
)

parser.add_argument(
    "--frames", type=int, default=3
)

args = parser.parse_args()

if args.limit < 1 or args.frames < 1:
    parser.error("Limit and frames must be positive")

split = args.split

detection_file = (
    REPORT_DIR / f"face_detection_{split}.csv"
)

summary_file = (
    REPORT_DIR / f"face_detection_summary_{split}.csv"
)


def load_report(path, columns):
    if path.exists():
        return pd.read_csv(path).to_dict("records")
    return []


def save_report(path, records, columns):
    # Write a temporary file before replacing the report
    temporary = path.with_name(path.name + ".tmp")

    pd.DataFrame(
        records, columns=columns
    ).to_csv(temporary, index=False)

    temporary.replace(path)


faces = load_report(detection_file, FACE_COLUMNS)
summaries = load_report(summary_file, SUMMARY_COLUMNS)

summary_lookup = {
    str(row["Video_ID"]): row
    for row in summaries
}

manifest = pd.read_csv(
    METADATA_DIR / f"{split}_manifest.csv"
)

manifest = manifest[
    manifest["Status"] == "Passed"
].head(args.limit)

newly_processed = 0
skipped = 0
failed = 0

print(f"\n===== {split.upper()} =====")
print("Selected videos:", len(manifest))

for _, row in manifest.iterrows():

    video_id = (
        f"dia{int(row['Dialogue_ID'])}"
        f"_utt{int(row['Utterance_ID'])}"
    )

    previous = summary_lookup.get(video_id)

    if previous is not None:

        existing_faces = [
            face for face in faces
            if face["Video_ID"] == video_id
        ]

        expected = int(previous["Faces_Detected"])

        complete = (
            int(previous["Errors"]) == 0
            and int(previous["Frames_Checked"]) > 0
            and len(existing_faces) == expected
            and all(
                (PROJECT / face["Face_Path"]).is_file()
                for face in existing_faces
            )
        )

        if complete:
            skipped += 1
            continue

    frame_dir = FRAMES_DIR / split / video_id
    face_dir = FACES_DIR / split / video_id

    face_dir.mkdir(parents=True, exist_ok=True)

    frame_files = sorted(frame_dir.glob("*.jpg"))

    n = min(args.frames, len(frame_files))

    indices = (
        sorted(set(
            round(i * (len(frame_files) - 1) / (n - 1))
            for i in range(n)
        ))
        if n > 1 else ([0] if n == 1 else [])
    )

    selected_frames = [frame_files[i] for i in indices]

    new_faces = []
    errors = 0

    if not selected_frames:
        errors += 1

    for frame_path in selected_frames:

        image = cv2.imread(str(frame_path))

        if image is None:
            errors += 1
            continue

        height, width = image.shape[:2]

        try:
            detections = RetinaFace.detect_faces(
                str(frame_path), threshold=0.90
            )

        except Exception as error:
            print("Detection error:", video_id, error)
            errors += 1
            continue

        if not isinstance(detections, dict):
            continue

        for number, detection in enumerate(
            detections.values(), start=1
        ):

            x1, y1, x2, y2 = map(
                int, detection["facial_area"]
            )

            x1 = max(0, min(x1, width))
            x2 = max(0, min(x2, width))
            y1 = max(0, min(y1, height))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            crop = image[y1:y2, x1:x2]

            filename = (
                f"{frame_path.stem}"
                f"_face{number:02d}.jpg"
            )

            face_path = face_dir / filename

            if not cv2.imwrite(str(face_path), crop):
                errors += 1
                continue

            new_faces.append({
                "Split": split,
                "Video_ID": video_id,
                "Frame_Path": frame_path.relative_to(
                    PROJECT
                ).as_posix(),
                "Face_Path": face_path.relative_to(
                    PROJECT
                ).as_posix(),
                "Confidence": float(detection["score"]),
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2,
                "Speaker_Match": "Unverified"
            })

    # Replace previous report entries only for this video
    faces = [
        face for face in faces
        if face["Video_ID"] != video_id
    ] + new_faces

    summary_lookup[video_id] = {
        "Split": split,
        "Video_ID": video_id,
        "Frames_Checked": len(selected_frames),
        "Faces_Detected": len(new_faces),
        "Errors": errors
    }

    newly_processed += 1

    if errors:
        failed += 1

    print(
        f"{video_id}: {len(new_faces)} faces, "
        f"{errors} errors"
    )

    # Save progress every 20 newly processed videos
    if newly_processed % 20 == 0:

        save_report(
            detection_file, faces, FACE_COLUMNS
        )

        save_report(
            summary_file,
            list(summary_lookup.values()),
            SUMMARY_COLUMNS
        )

        print("Progress saved.")

# Save remaining results
save_report(detection_file, faces, FACE_COLUMNS)

save_report(
    summary_file,
    list(summary_lookup.values()),
    SUMMARY_COLUMNS
)

print("\n===== SUMMARY =====")
print("Newly processed:", newly_processed)
print("Already processed:", skipped)
print("Videos with errors:", failed)
print("Face records:", len(faces))
print("\nDetection finished!")
