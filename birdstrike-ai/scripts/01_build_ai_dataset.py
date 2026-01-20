"""
Build AI-ready bird strike documents from raw FAA Excel data.

Input:
- data/raw/Strikes_Report_2020_2023.xlsx

Output:
- data/ai_ready/ai_strike_documents.jsonl
"""

import pandas as pd

# Load raw Excel file
file_path = "data/raw/Strikes_Report_2020_2023.xlsx"
df = pd.read_excel(file_path)

# Select relevant columns
ai_df = df[
    [
        "REPORT_NR",
        "INCIDENT_DATE",
        "STATE",
        "AIRPORT",
        "AC_CLASS",
        "PHASE_OF_FLIGHT",
        "DAMAGE_LEVEL",
        "COST_REPAIRS",
        "COST_OTHER",
        "EFFECT",
        "OTHER_SPECIFY",
        "EFFECT_OTHER",
    ]
].copy()

# Rename columns to AI-friendly names
ai_df.rename(
    columns={
        "REPORT_NR": "strike_id",
        "INCIDENT_DATE": "incident_date",
        "STATE": "state",
        "AIRPORT": "airport",
        "AC_CLASS": "aircraft_class",
        "PHASE_OF_FLIGHT": "flight_phase",
        "DAMAGE_LEVEL": "damage_level",
        "COST_REPAIRS": "cost_repairs",
        "COST_OTHER": "cost_other",
    },
    inplace=True,
)

# Combine narrative text fields
ai_df["incident_text"] = (
    ai_df[["EFFECT", "OTHER_SPECIFY", "EFFECT_OTHER"]]
    .fillna("")
    .agg(" ".join, axis=1)
    .str.strip()
)

# Drop rows with no narrative text
ai_df = ai_df[ai_df["incident_text"] != ""]

# Drop original text columns
ai_df.drop(columns=["EFFECT", "OTHER_SPECIFY", "EFFECT_OTHER"], inplace=True)

# Basic cleanup
ai_df["incident_date"] = pd.to_datetime(ai_df["incident_date"], errors="coerce")
ai_df["cost_repairs"] = pd.to_numeric(ai_df["cost_repairs"], errors="coerce").fillna(0)
ai_df["cost_other"] = pd.to_numeric(ai_df["cost_other"], errors="coerce").fillna(0)

# Save as JSON Lines
output_path = "data/ai_ready/ai_strike_documents.jsonl"
ai_df.to_json(output_path, orient="records", lines=True)

print("AI dataset created")
print("Rows:", len(ai_df))
print("Saved to:", output_path)
