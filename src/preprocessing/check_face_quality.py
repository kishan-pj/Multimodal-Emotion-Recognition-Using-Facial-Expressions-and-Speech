
import argparse
from pathlib import Path

import cv2
import pandas as pd

# ==========================================
# 1. Project directories
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT / "reports/preprocessing"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. Quality settings
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["train", "dev", "test", "all"],
    default="all"
)

parser.add_argument(
    "--min-size",
    type=int,
    default=64
)

parser.add_argument(
    "--blur-threshold",
    type=float,
    default=60.0
)

args = parser.parse_args()

splits = (
    ["train", "dev", "test"]
    if args.split == "all"
    else [args.split]
)

summary = []

# ==========================================
# 3. Process each dataset split
# ==========================================

for split in splits:

    print(f"\n===== {split.upper()} =====")

    detection_file = (
        REPORT_DIR / f"face_detection_{split}.csv"
    )

    if not detection_file.exists():
        print("Detection report not found.")
        continue

    detections = pd.read_csv(detection_file)

    records = []
    frame_sizes = {}

    for _, row in detections.iterrows():

        face_path = PROJECT / str(row["Face_Path"])
        frame_path = PROJECT / str(row["Frame_Path"])

        record = {
            "Split": split,
            "Video_ID": row["Video_ID"],
            "Face_Path": row["Face_Path"],
            "Frame_Path": row["Frame_Path"],
            "Crop_Width": None,
            "Crop_Height": None,
            "Blur_Score": None,
            "Small_Face": False,
            "Potential_Blur": False,
            "Near_Frame_Edge": False,
            "Review_Flags": "",
            "Quality_Status": "Needs_Manual_Review",
            "Speaker_Match": "Unverified",
            "Manual_Face_View": "Not_Reviewed"
        }

        image = cv2.imread(str(face_path))

        if image is None:
            record["Review_Flags"] = "Missing_Or_Unreadable"
            records.append(record)
            continue

        # ==================================
        # 4. Face dimensions
        # ==================================

        height, width = image.shape[:2]

        small_face = min(width, height) < args.min_size

        # ==================================
        # 5. Blur measurement
        # ==================================

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        blur_score = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

        potential_blur = (
            blur_score < args.blur_threshold
        )

        # ==================================
        # 6. Check proximity to frame edge
        # ==================================

        frame_key = str(frame_path)

        if frame_key not in frame_sizes:

            frame = cv2.imread(str(frame_path))

            frame_sizes[frame_key] = (
                frame.shape[:2]
                if frame is not None
                else None
            )

        frame_size = frame_sizes[frame_key]
        near_edge = False

        if frame_size is not None:

            frame_h, frame_w = frame_size

            x1 = int(row["X1"])
            y1 = int(row["Y1"])
            x2 = int(row["X2"])
            y2 = int(row["Y2"])

            margin = 3

            near_edge = (
                x1 <= margin
                or y1 <= margin
                or x2 >= frame_w - margin
                or y2 >= frame_h - margin
            )

        # ==================================
        # 7. Collect quality flags
        # ==================================

        flags = []

        if small_face:
            flags.append("Small_Face")

        if potential_blur:
            flags.append("Potential_Blur")

        if near_edge:
            flags.append("Near_Frame_Edge")

        # A preliminary pass is NOT proof
        # of correct facial visibility.
        status = (
            "Needs_Manual_Review"
            if flags
            else "Unverified_Candidate"
        )

        record.update({
            "Crop_Width": width,
            "Crop_Height": height,
            "Blur_Score": round(float(blur_score), 2),
            "Small_Face": small_face,
            "Potential_Blur": potential_blur,
            "Near_Frame_Edge": near_edge,
            "Review_Flags": "; ".join(flags),
            "Quality_Status": status
        })

        records.append(record)

    # ======================================
    # 8. Save quality report
    # ======================================

    result = pd.DataFrame(records)

    output_file = (
        REPORT_DIR / f"face_quality_{split}.csv"
    )

    result.to_csv(output_file, index=False)

    flagged = (
        result["Quality_Status"]
        == "Needs_Manual_Review"
    ).sum()

    candidates = (
        result["Quality_Status"]
        == "Unverified_Candidate"
    ).sum()

    print("Face records assessed:", len(result))
    print("Flagged for review:", flagged)
    print("Unverified candidates:", candidates)
    print("Report saved:", output_file)

    summary.append({
        "Split": split,
        "Total_Faces": len(result),
        "Flagged_For_Review": int(flagged),
        "Unverified_Candidates": int(candidates)
    })

# ==========================================
# 9. Save summary
# ==========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    REPORT_DIR / "face_quality_summary.csv",
    index=False
)

print("\n===== QUALITY SUMMARY =====")
print(summary_df.to_string(index=False))

print("\nFace quality assessment completed!")
