
from pathlib import Path

import cv2
import pandas as pd
from retinaface import RetinaFace

# ==========================================
# 1. Project directories
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

MANIFEST = (
    PROJECT / "data/processed/metadata/train_manifest.csv"
)

FRAMES_DIR = PROJECT / "data/processed/frames/train"

FACES_DIR = PROJECT / "data/processed/faces/train"
FACES_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR = PROJECT / "reports/preprocessing"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. Settings
# ==========================================

MAX_VIDEOS = 5
CONFIDENCE = 0.90

# ==========================================
# 3. Load usable video records
# ==========================================

df = pd.read_csv(MANIFEST)
df = df[df["Status"] == "Passed"].head(MAX_VIDEOS)

records = []

# ==========================================
# 4. Process extracted frames
# ==========================================

for _, row in df.iterrows():

    dialogue_id = int(row["Dialogue_ID"])
    utterance_id = int(row["Utterance_ID"])

    video_id = f"dia{dialogue_id}_utt{utterance_id}"

    frame_folder = FRAMES_DIR / video_id
    output_folder = FACES_DIR / video_id

    output_folder.mkdir(parents=True, exist_ok=True)

    frame_files = sorted(frame_folder.glob("*.jpg"))

    print(f"\nProcessing: {video_id}")
    print(f"Frames found: {len(frame_files)}")

    face_count = 0

    for frame_file in frame_files:

        image = cv2.imread(str(frame_file))

        if image is None:
            print(f"Cannot read: {frame_file.name}")
            continue

        height, width = image.shape[:2]

        try:
            detections = RetinaFace.detect_faces(
                str(frame_file),
                threshold=CONFIDENCE
            )

        except Exception as error:
            print(f"Detection error: {error}")
            continue

        if not isinstance(detections, dict):
            continue

        for face_number, detection in enumerate(
            detections.values(), start=1
        ):

            x1, y1, x2, y2 = map(
                int, detection["facial_area"]
            )

            # Keep coordinates within the frame
            x1 = max(0, min(x1, width))
            x2 = max(0, min(x2, width))
            y1 = max(0, min(y1, height))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            face = image[y1:y2, x1:x2]

            face_name = (
                f"{frame_file.stem}"
                f"_face{face_number:02d}.jpg"
            )

            face_path = output_folder / face_name

            if not cv2.imwrite(str(face_path), face):
                continue

            face_count += 1

            records.append({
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

    print(f"Faces saved: {face_count}")

# ==========================================
# 5. Save detection report
# ==========================================

columns = [
    "Video_ID", "Frame_Path", "Face_Path",
    "Confidence", "X1", "Y1", "X2", "Y2",
    "Speaker_Match"
]

report = pd.DataFrame(records, columns=columns)

report.to_csv(
    REPORT_DIR / "face_detection_report.csv",
    index=False
)

print("\nFace detection completed!")
print("Total face crops:", len(report))
print("Saved to:", FACES_DIR)
