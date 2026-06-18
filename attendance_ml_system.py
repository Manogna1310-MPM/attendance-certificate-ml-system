from __future__ import annotations
import pickle
import random
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
RANDOM_SEED = 42
N_STUDENTS = 980
N_SESSIONS = 40
CERTIFICATE_MIN_ATTENDANCE = 32
CERTIFICATE_MIN_PERCENT = 80.0
SESSION_MINUTES = 90
MIN_MINUTES_FOR_DAILY_PRESENT = 45
OUTPUT_DIR = Path("outputs")
DAILY_DIR = OUTPUT_DIR / "daily_sheets"
PLOTS_DIR = OUTPUT_DIR / "plots"
MODEL_PATH = OUTPUT_DIR / "attendance_certificate_model.pkl"
def setup() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
def make_students() -> pd.DataFrame:
    departments = ["CSE", "ECE", "EEE", "MECH", "CIVIL", "AIML", "DS"]
    years = [1, 2, 3, 4]
    rows = []
    for i in range(1, N_STUDENTS + 1):
        rows.append(
            {
                "student_id": f"STU{i:04d}",
                "student_name": f"Student {i:04d}",
                "department": random.choice(departments),
                "year": random.choice(years),
            }
        )
    return pd.DataFrame(rows)
def generate_zoom_logs(students: pd.DataFrame) -> pd.DataFrame:
    rows = []
    student_probabilities = {
        student_id: np.clip(np.random.normal(0.84, 0.13), 0.35, 0.99)
        for student_id in students["student_id"]
    }
    for session_no in range(1, N_SESSIONS + 1):
        session_date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=session_no - 1)
        for _, student in students.iterrows():
            attended = np.random.rand() < student_probabilities[student["student_id"]]
            if not attended:
                continue
            reconnect_count = np.random.choice(
                [1, 2, 3, 4],
                p=[0.72, 0.18, 0.07, 0.03],
            )
            total_minutes = int(np.clip(np.random.normal(74, 17), 5, SESSION_MINUTES))
            split_minutes = np.random.multinomial(
                total_minutes,
                [1 / reconnect_count] * reconnect_count,
            )
            for reconnect_no, minutes in enumerate(split_minutes, start=1):
                join_offset = int(np.random.randint(0, max(1, SESSION_MINUTES - minutes + 1)))
                rows.append(
                    {
                        "session_no": session_no,
                        "session_date": session_date.date(),
                        "student_id": student["student_id"],
                        "student_name": student["student_name"],
                        "department": student["department"],
                        "year": student["year"],
                        "join_time": f"{9 + join_offset // 60:02d}:{join_offset % 60:02d}",
                        "duration_minutes": int(minutes),
                        "reconnect_no": reconnect_no,
                    }
                )
    return pd.DataFrame(rows)
def save_daily_sheets(raw_logs: pd.DataFrame) -> None:
    for session_no, sheet in raw_logs.groupby("session_no"):
        sheet.to_csv(DAILY_DIR / f"session_{session_no:02d}.csv", index=False)
def merge_daily_sheets() -> pd.DataFrame:
    files = sorted(DAILY_DIR.glob("session_*.csv"))
    if not files:
        raise FileNotFoundError("No daily attendance sheets found in outputs/daily_sheets")
    return pd.concat((pd.read_csv(file) for file in files), ignore_index=True)
def preprocess_attendance(raw_logs: pd.DataFrame, students: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = (
        raw_logs.groupby(["session_no", "student_id"], as_index=False)
        .agg(
            total_duration_minutes=("duration_minutes", "sum"),
            reconnect_count=("reconnect_no", "count"),
        )
    )
    grouped["daily_attendance"] = np.where(
        grouped["total_duration_minutes"] >= MIN_MINUTES_FOR_DAILY_PRESENT,
        1,
        0,
    )
    all_pairs = pd.MultiIndex.from_product(
        [range(1, N_SESSIONS + 1), students["student_id"]],
        names=["session_no", "student_id"],
    ).to_frame(index=False)
    daily_attendance = all_pairs.merge(grouped, on=["session_no", "student_id"], how="left")
    daily_attendance["total_duration_minutes"] = daily_attendance["total_duration_minutes"].fillna(0).astype(int)
    daily_attendance["reconnect_count"] = daily_attendance["reconnect_count"].fillna(0).astype(int)
    daily_attendance["daily_attendance"] = daily_attendance["daily_attendance"].fillna(0).astype(int)
    daily_attendance = daily_attendance.merge(students, on="student_id", how="left")
    summary = (
        daily_attendance.groupby(["student_id", "student_name", "department", "year"], as_index=False)
        .agg(
            sessions_attended=("daily_attendance", "sum"),
            total_minutes=("total_duration_minutes", "sum"),
            total_reconnects=("reconnect_count", "sum"),
        )
    )
    summary["total_sessions"] = N_SESSIONS
    summary["attendance_percentage"] = (summary["sessions_attended"] / N_SESSIONS * 100).round(2)
    summary["certificate_status"] = np.where(
        summary["sessions_attended"] >= CERTIFICATE_MIN_ATTENDANCE,
        "Certified",
        "Not Certified",
    )
    summary["certified_label"] = np.where(summary["certificate_status"] == "Certified", 1, 0)
    summary["avg_minutes_per_session"] = (summary["total_minutes"] / N_SESSIONS).round(2)
    summary["network_issue_score"] = (summary["total_reconnects"] / N_SESSIONS).round(2)

    return daily_attendance, summary
def create_visualizations(summary: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 5))
    summary["attendance_percentage"].hist(bins=20, color="#2563eb", edgecolor="white")
    plt.axvline(CERTIFICATE_MIN_PERCENT, color="#dc2626", linestyle="--", label="80% certificate cutoff")
    plt.title("Attendance Percentage Distribution")
    plt.xlabel("Attendance Percentage")
    plt.ylabel("Number of Students")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "attendance_distribution.png", dpi=160)
    plt.close()
    counts = summary["certificate_status"].value_counts()
    plt.figure(figsize=(6, 4))
    plt.bar(counts.index, counts.values, color=["#16a34a", "#f97316"])
    plt.title("Certified vs Not Certified Students")
    plt.xlabel("Certificate Status")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "certified_counts.png", dpi=160)
    plt.close()
    colors = summary["certified_label"].map({1: "#16a34a", 0: "#dc2626"})
    plt.figure(figsize=(9, 5))
    plt.scatter(
        summary["attendance_percentage"],
        summary["network_issue_score"],
        c=colors,
        alpha=0.75,
        edgecolors="white",
        linewidths=0.4,
    )
    plt.axvline(CERTIFICATE_MIN_PERCENT, color="#111827", linestyle="--", linewidth=1)
    plt.title("Scatter Plot: Certified vs Not Certified Groups")
    plt.xlabel("Attendance Percentage")
    plt.ylabel("Network Issue Score: Avg Reconnects per Session")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "certified_vs_uncertified_scatter.png", dpi=160)
    plt.close()
def train_ml_model(summary: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame]:
    features = [
        "sessions_attended",
        "attendance_percentage",
        "avg_minutes_per_session",
        "network_issue_score",
    ]
    x = summary[features]
    y = summary["certified_label"]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(random_state=RANDOM_SEED)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=6,
                        random_state=RANDOM_SEED,
                        class_weight="balanced",
                    ),
                )
            ]
        ),
    }
    reports = []
    best_name = ""
    best_model = None
    best_accuracy = -1.0
    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        reports.append(
            {
                "algorithm": name,
                "accuracy": round(accuracy, 4),
                "confusion_matrix": str(confusion_matrix(y_test, predictions).tolist()),
                "classification_report": classification_report(y_test, predictions),
            }
        )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_name = name
            best_model = model
    with MODEL_PATH.open("wb") as file:
        pickle.dump(
            {
                "model_name": best_name,
                "model": best_model,
                "features": features,
                "certificate_rule": "Certified if sessions_attended >= 32 out of 40",
            },
            file,
        )
    return best_model, pd.DataFrame(reports)
def column_name(index: int) -> str:
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name
def dataframe_to_sheet_xml(df: pd.DataFrame) -> str:
    rows = [list(df.columns)] + df.astype(object).where(pd.notna(df), "").values.tolist()
    xml_rows = []
    for row_index, row in enumerate(rows, start=1):
        cells = []
        for col_index, value in enumerate(row, start=1):
            cell_reference = f"{column_name(col_index)}{row_index}"
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                cells.append(f'<c r="{cell_reference}"><v>{value}</v></c>')
            else:
                safe_value = escape(str(value))
                cells.append(f'<c r="{cell_reference}" t="inlineStr"><is><t>{safe_value}</t></is></c>')
        xml_rows.append(f'<row r="{row_index}">{"".join(cells)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(xml_rows)}</sheetData>'
        '</worksheet>'
    )
def write_simple_xlsx(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    workbook_sheets = []
    workbook_rels = []
    content_overrides = [
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
    ]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as xlsx:
        xlsx.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        for sheet_id, (sheet_name, df) in enumerate(sheets.items(), start=1):
            safe_sheet_name = escape(sheet_name[:31])
            workbook_sheets.append(f'<sheet name="{safe_sheet_name}" sheetId="{sheet_id}" r:id="rId{sheet_id}"/>')
            workbook_rels.append(
                f'<Relationship Id="rId{sheet_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{sheet_id}.xml"/>'
            )
            content_overrides.append(
                f'<Override PartName="/xl/worksheets/sheet{sheet_id}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
            xlsx.writestr(f"xl/worksheets/sheet{sheet_id}.xml", dataframe_to_sheet_xml(df))
        xlsx.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            f'{"".join(content_overrides)}'
            "</Types>",
        )
        xlsx.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(workbook_sheets)}</sheets>'
            "</workbook>",
        )
        xlsx.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(workbook_rels)}'
            "</Relationships>",
        )
def export_outputs(
    raw_logs: pd.DataFrame,
    daily_attendance: pd.DataFrame,
    summary: pd.DataFrame,
    model_report: pd.DataFrame,
) -> None:
    raw_logs.to_csv(OUTPUT_DIR / "raw_zoom_attendance_logs.csv", index=False)
    daily_attendance.to_csv(OUTPUT_DIR / "processed_daily_attendance_39200_rows.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "student_certificate_summary.csv", index=False)
    model_report.to_csv(OUTPUT_DIR / "model_comparison_report.csv", index=False)
    write_simple_xlsx(
        OUTPUT_DIR / "attendance_certificate_system.xlsx",
        {
            "Raw_Zoom_Sample": raw_logs.head(5000),
            "Daily_Attendance": daily_attendance,
            "Certificate_Summary": summary,
            "ML_Model_Report": model_report,
        },
    )
def main() -> None:
    setup()
    students = make_students()
    raw_logs = generate_zoom_logs(students)
    save_daily_sheets(raw_logs)
    merged_logs = merge_daily_sheets()
    daily_attendance, summary = preprocess_attendance(merged_logs, students)
    create_visualizations(summary)
    _, model_report = train_ml_model(summary)
    export_outputs(merged_logs, daily_attendance, summary, model_report)
    certified_count = int((summary["certificate_status"] == "Certified").sum())
    not_certified_count = int((summary["certificate_status"] == "Not Certified").sum())
    print("Attendance ML System completed successfully.")
    print(f"Raw Zoom rows after reconnect duplicates: {len(merged_logs)}")
    print(f"Processed attendance rows: {len(daily_attendance)}")
    print(f"Certified students: {certified_count}")
    print(f"Not certified students: {not_certified_count}")
    print(f"Model saved at: {MODEL_PATH}")
    print(f"Excel workbook saved at: {OUTPUT_DIR / 'attendance_certificate_system.xlsx'}")
if __name__ == "__main__":
    main()
