import csv
rows = [r for r in csv.reader(open(r"analysis/deepseek/work/lbmap_submissions_all.csv", encoding="utf-8")) if len(r) >= 6][1:]
sc = [r for r in rows if r[5] and r[4] == "SubmissionStatus.COMPLETE"]
print("rows", len(rows), "scored", len(sc), "zero-score probes", sum(1 for r in sc if float(r[5]) == 0.0))
print("date range", rows[-1][2][:10], "->", rows[0][2][:10])
