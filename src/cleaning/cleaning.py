
import pandas as pd
from pathlib import Path

# ==========================================
# 1. Define project directories
# ==========================================

project_path = Path(__file__).resolve().parents[2]

data_path = project_path / "data" / "raw" / "MELD"
validation_path = project_path / "reports" / "validation"

processed_path = project_path / "data" / "processed" / "metadata"
processed_path.mkdir(parents=True, exist_ok=True)

report_path = project_path / "reports" / "cleaning"
report_path.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Define MELD dataset splits
# ==========================================

datasets = {
    "Train": ("train_sent_emo.csv", "train"),
    "Validation": ("dev_sent_emo.csv", "dev"),
    "Test": ("test_sent_emo.csv", "test")
}


# ==========================================
# 3. Read validation issue reports
# ==========================================

issue_lookup = {}

reports = [
    ("invalid_videos.csv", "Video"),
    ("audio_issues.csv", "Video"),
    ("missing_videos.csv", "Expected_Video")
]

for filename, video_column in reports:

    report_file = validation_path / filename

    if not report_file.is_file():
        raise FileNotFoundError(report_file)

    report = pd.read_csv(report_file)

    for _, row in report.iterrows():

        dataset = str(row["Dataset"])
        video = str(row[video_column]).lower()

        key = (dataset, video)

        if filename == "missing_videos.csv":
            issue = "Missing video"
        else:
            issue = str(row["Issue"])

        issue_lookup.setdefault(key, set()).add(issue)


# ==========================================
# 4. Create cleaned metadata manifests
# ==========================================

summary = []

for dataset_name, (csv_file, folder) in datasets.items():

    print(f"\n===== {dataset_name.upper()} =====")

    df = pd.read_csv(data_path / csv_file)

    video_folder = data_path / folder

    # Find actual videos, excluding macOS metadata
    video_lookup = {}

    for path in video_folder.rglob("*.mp4"):

        if path.name.startswith("._"):
            continue

        video_lookup.setdefault(
            path.stem.lower(), []
        ).append(path)

    video_paths = []
    statuses = []
    reasons = []

    for _, row in df.iterrows():

        video_name = (
            f"dia{int(row['Dialogue_ID'])}"
            f"_utt{int(row['Utterance_ID'])}.mp4"
        )

        matches = video_lookup.get(
            Path(video_name).stem.lower(), []
        )

        issues = set(
            issue_lookup.get(
                (dataset_name, video_name.lower()),
                set()
            )
        )

        if not matches:
            issues.add("Missing video")
            video_path = ""

        elif len(matches) > 1:
            issues.add("Multiple matching files")
            video_path = ""

        else:
            video_path = matches[0].relative_to(
                project_path
            ).as_posix()

        video_paths.append(video_path)

        statuses.append(
            "Excluded" if issues else "Passed"
        )

        reasons.append("; ".join(sorted(issues)))

    # Add validation information
    df["Video_Path"] = video_paths
    df["Status"] = statuses
    df["Exclusion_Reason"] = reasons

    # Save manifest
    output_file = processed_path / f"{folder}_manifest.csv"

    df.to_csv(output_file, index=False)

    passed = (df["Status"] == "Passed").sum()
    excluded = (df["Status"] == "Excluded").sum()

    print("Total records:", len(df))
    print("Passed:", passed)
    print("Excluded:", excluded)

    summary.append({
        "Dataset": dataset_name,
        "Total_Records": len(df),
        "Passed": int(passed),
        "Excluded": int(excluded)
    })


# ==========================================
# 5. Save cleaning summary
# ==========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    report_path / "cleaning_summary.csv",
    index=False
)

print("\n===== CLEANING SUMMARY =====")
print(summary_df.to_string(index=False))

print("\nMetadata cleaning completed successfully!")
