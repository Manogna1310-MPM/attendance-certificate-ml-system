# Attendance Certificate ML System

This milestone project builds an administrator-side attendance system for Zoom session data.

## Problem Statement

The program has 980 students and 40 online sessions. Manual attendance is difficult, especially because students may disconnect and reconnect due to network issues. The system must merge daily attendance sheets, remove duplicate reconnect records, calculate attendance percentage, and decide certificate eligibility.

Certificate rule:

```text
Certified if attendance >= 80%
40 sessions x 80% = 32 sessions
Certified if sessions attended >= 32
```

## Algorithm

1. Collect Zoom attendance logs for each session.
2. Merge all 40 daily CSV files.
3. Group duplicate reconnect rows by `session_no` and `student_id`.
4. Add total duration for the session.
5. Mark daily attendance as present if the total duration is at least 45 minutes.
6. Count total present sessions for each student.
7. Calculate attendance percentage.
8. Mark certificate status:
   - `Certified` if attended sessions >= 32
   - `Not Certified` otherwise

## Machine Learning Model

The official certificate result is rule-based, but an ML model is trained to classify whether a student will be certified based on attendance behavior.

Features used:

- `sessions_attended`
- `attendance_percentage`
- `avg_minutes_per_session`
- `network_issue_score`

Algorithms compared:

- Logistic Regression
- Random Forest Classifier

The best model is saved as:

```text
outputs/attendance_certificate_model.pkl
```

## Outputs

After running the code, the `outputs` folder contains:

- `daily_sheets/` - 40 daily Zoom-style CSV sheets
- `raw_zoom_attendance_logs.csv` - merged raw Zoom data with duplicates
- `processed_daily_attendance_39200_rows.csv` - 980 x 40 processed attendance rows
- `student_certificate_summary.csv` - final student-wise certificate status
- `model_comparison_report.csv` - ML algorithm comparison
- `attendance_certificate_system.xlsx` - Excel workbook
- `plots/attendance_distribution.png`
- `plots/certified_counts.png`
- `plots/certified_vs_uncertified_scatter.png`
- `attendance_certificate_model.pkl`

## Mentor Zoom Sample Files

The mentor CSV files are stored in:

```text
data/raw_zoom/
```

To process the real Zoom sample files:

```bash
python process_mentor_zoom_files.py
```

This creates:

- `outputs/mentor_sample/mentor_raw_merged_zoom.csv`
- `outputs/mentor_sample/mentor_processed_daily_attendance.csv`
- `outputs/mentor_sample/mentor_certificate_summary.csv`
- `outputs/mentor_sample/plots/mentor_attendance_distribution.png`
- `outputs/mentor_sample/plots/mentor_certified_scatter.png`

Note: the mentor files contain only sample days, so the final certificate logic is demonstrated on the available sessions. For the full project, the same logic is applied to all 40 sessions, where 32 attended sessions are required.

## How To Run

Install the required packages if needed:

```bash
pip install pandas numpy matplotlib scikit-learn
```

Run:

```bash
python attendance_ml_system.py
```

## Why This Is A Unique Approach

Instead of simply checking present or absent manually, this system handles real Zoom behavior:

- Students may reconnect multiple times.
- Duplicate rows are combined.
- Low-duration attendance is filtered.
- Network issue score is tracked.
- Certificate status is calculated automatically.
- ML model is trained for administrator-level prediction and analysis.
