
from pathlib import Path
import cv2
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]

REPORT = PROJECT / "reports/preprocessing/face_detection_report.csv"

OUTPUT = PROJECT / "reports/preprocessing/face_review"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(REPORT)

for (video_id, frame_path), group in df.groupby(
    ["Video_ID", "Frame_Path"], sort=False
):

    image = cv2.imread(str(PROJECT / frame_path))

    if image is None:
        print("Cannot read:", frame_path)
        continue

    for _, row in group.iterrows():

        x1 = int(row["X1"])
        y1 = int(row["Y1"])
        x2 = int(row["X2"])
        y2 = int(row["Y2"])

        face_id = Path(row["Face_Path"]).stem.split("_face")[-1]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"Face {face_id}",
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    folder = OUTPUT / video_id
    folder.mkdir(parents=True, exist_ok=True)

    save_path = folder / Path(frame_path).name

    cv2.imwrite(str(save_path), image)

print("Face review images created!")
print("Saved to:", OUTPUT)
