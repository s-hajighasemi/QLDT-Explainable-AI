"""Data check reported in the Blood Transfusion example of the revised manuscript:
the attribute Monetary equals 250 x Frequency for every record of blood.csv."""
import csv

with open("blood.csv", newline="") as f:
    rows = list(csv.DictReader(f))
n_ok = sum(int(r["Monetary"]) == 250 * int(r["Frequency"]) for r in rows)
print(f"records: {len(rows)}; Monetary == 250 x Frequency: {n_ok}")
