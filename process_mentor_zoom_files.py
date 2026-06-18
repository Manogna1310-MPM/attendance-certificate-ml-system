from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
DATA_DIR = Path("data/raw_zoom")
OUTPUT_DIR = Path("outputs/mentor_sample")
PLOTS_DIR = OUTPUT_DIR / "plots"
MIN_MINUTES_FOR_DAILY_PRESENT = 45
CERTIFICATE_PERCENT = 80.0
def load_zoom_exports() -> pd.DataFrame:
    files = sorted(DATA_DIR.glob("meetinglistdetails_*.csv"))
    if not files:
        raise FileNotFoundError("No mentor Zoom CSV files found in data/raw_zoom")
    frames = []
    for file in files:
        frame = pd.read_csv(file)
        frame["source_file"] = file.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
def preprocess_zoom_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = raw.copy()
    raw["Email"] = raw["Email"].astype(str).str.strip().str.lower()
    raw["Name (original name)"] = raw["Name (original name)"].astype(str).str.strip()
    raw["session_date"] = pd.to_datetime(
        raw["Start time"],
        format="%m/%d/%Y %I:%M:%S %p",
        errors="coerce",
    ).dt.date
    raw["Duration (minutes)"] = pd.to_numeric(raw["Duration (minutes)"], errors="coerce").fillna(0)
    participant_rows = raw[
        raw["Email"].notna()
        & (raw["Email"] != "")
        & (raw["Email"] != "nan")
        & raw["Topic"].notna()
        & raw["ID"].notna()
    ].copy()
    session_keys = ["Topic", "ID", "session_date", "Email"]
    daily = (
        participant_rows.groupby(session_keys, as_index=False)
        .agg(
            student_name=("Name (original name)", "first"),
            total_duration_minutes=("Duration (minutes)", "sum"),
            reconnect_count=("Join time", "count"),
            first_join=("Join time", "min"),
            last_leave=("Leave time", "max"),
        )
    )
    daily["daily_attendance"] = np.where(
        daily["total_duration_minutes"] >= MIN_MINUTES_FOR_DAILY_PRESENT,
        1,
        0,
    )
    sessions_by_topic = (
        daily[["Topic", "ID", "session_date"]]
        .drop_duplicates()
        .groupby("Topic", as_index=False)
        .size()
        .rename(columns={"size": "total_sessions_in_topic"})
    )
    sessions_by_topic["required_sessions_for_80_percent"] = np.ceil(
        sessions_by_topic["total_sessions_in_topic"] * CERTIFICATE_PERCENT / 100
    ).astype(int)
    summary = (
        daily.groupby(["Topic", "Email"], as_index=False)
        .agg(
            student_name=("student_name", "first"),
            sessions_attended=("daily_attendance", "sum"),
            total_minutes=("total_duration_minutes", "sum"),
            total_reconnects=("reconnect_count", "sum"),
        )
    )
    summary = summary.merge(sessions_by_topic, on="Topic", how="left")
    summary["attendance_percentage"] = (
        summary["sessions_attended"] / summary["total_sessions_in_topic"] * 100
    ).round(2)
    summary["certificate_status_for_sample"] = np.where(
        summary["sessions_attended"] >= summary["required_sessions_for_80_percent"],
        "Certified",
        "Not Certified",
    )
    summary["network_issue_score"] = (
        summary["total_reconnects"] / summary["total_sessions_in_topic"]
    ).round(2)
    return daily, summary
def create_plots(summary: pd.DataFrame) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    summary["attendance_percentage"].hist(bins=20, color="#2563eb", edgecolor="white")
    plt.axvline(CERTIFICATE_PERCENT, color="#dc2626", linestyle="--", label="80% cutoff")
    plt.title("Mentor Sample: Attendance Percentage Distribution")
    plt.xlabel("Attendance Percentage")
    plt.ylabel("Number of Students")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "mentor_attendance_distribution.png", dpi=160)
    plt.close()
    colors = summary["certificate_status_for_sample"].map(
        {"Certified": "#16a34a", "Not Certified": "#dc2626"}
    )
    plt.figure(figsize=(9, 5))
    plt.scatter(
        summary["attendance_percentage"],
        summary["network_issue_score"],
        c=colors,
        alpha=0.7,
        edgecolors="white",
        linewidths=0.4,
    )
    plt.axvline(CERTIFICATE_PERCENT, color="#111827", linestyle="--", linewidth=1)
    plt.title("Mentor Sample: Certified vs Not Certified")
    plt.xlabel("Attendance Percentage")
    plt.ylabel("Network Issue Score")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "mentor_certified_scatter.png", dpi=160)
    plt.close()
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_zoom_exports()
    daily, summary = preprocess_zoom_data(raw)
    create_plots(summary)
    raw.to_csv(OUTPUT_DIR / "mentor_raw_merged_zoom.csv", index=False)
    daily.to_csv(OUTPUT_DIR / "mentor_processed_daily_attendance.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "mentor_certificate_summary.csv", index=False)
    print("Mentor Zoom sample processed successfully.")
    print(f"Raw rows: {len(raw)}")
    print(f"Processed unique student-session rows: {len(daily)}")
    print(f"Student-topic records in sample: {len(summary)}")
    print(f"Unique student emails in sample: {summary['Email'].nunique()}")
    print(f"Sessions in sample: {daily[['Topic', 'ID', 'session_date']].drop_duplicates().shape[0]}")
    print(summary["certificate_status_for_sample"].value_counts().to_string())
if __name__ == "__main__":
    main()
