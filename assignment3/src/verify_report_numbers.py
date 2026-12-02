import csv
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"

m2 = json.loads((R / "m2_results.json").read_text(encoding="utf-8"))
m3 = json.loads((R / "m3_results.json").read_text(encoding="utf-8"))
ft = json.loads((R / "m3_finetune_gmu.json").read_text(encoding="utf-8"))
ea = json.loads((R / "m3_error_analysis.json").read_text(encoding="utf-8"))
z = np.load(R / "m3_predictions.npz")

ok = fail = 0


def check(label, a, b, tol=1e-6):
    global ok, fail
    good = abs(a - b) <= tol
    print(("  OK   " if good else "  FAIL ") + f"{label}: {a} vs {b}")
    ok, fail = (ok + 1, fail) if good else (ok, fail + 1)


print("== 1. CSV vs JSON agreement (params, metrics, time) ==")
for json_name, csv_name, key in (
    ("m2", "m2_results.csv", m2),
    ("m3", "m3_results.csv", m3),
    ("ft", "m3_finetune_gmu.csv", ft),
):
    rows = list(csv.DictReader(open(R / csv_name, encoding="utf-8")))
    for jrow, crow in zip(key["results"], rows):
        check(f"{json_name}:{jrow['model']} params", jrow["params"], int(crow["params"]), 0)
        check(f"{json_name}:{jrow['model']} macroF1", round(jrow["test_macro_f1"], 10),
              round(float(crow["test_macro_f1"]), 10), 1e-9)
        check(f"{json_name}:{jrow['model']} time_s", round(jrow["train_time_s"], 4),
              round(float(crow["train_time_s"]), 4), 1e-3)

print("\n== 2. macro-F1 equals the mean of the 23 per-class F1 values ==")
for name, pcf, macro in (
    ("m2 image", m2["per_class_f1"]["image"], m2["results"][0]["test_macro_f1"]),
    ("m2 text", m2["per_class_f1"]["text"], m2["results"][1]["test_macro_f1"]),
    ("m2 fusion", m2["per_class_f1"]["fusion"], m2["results"][2]["test_macro_f1"]),
    ("m3 image_only", m3["per_class_f1"]["image_only"], m3["results"][0]["test_macro_f1"]),
    ("m3 text_only", m3["per_class_f1"]["text_only"], m3["results"][1]["test_macro_f1"]),
    ("m3 simple_fusion", m3["per_class_f1"]["simple_fusion"], m3["results"][2]["test_macro_f1"]),
    ("m3 gmu_no_dropout", m3["per_class_f1"]["gmu_no_dropout"], m3["results"][3]["test_macro_f1"]),
    ("m3 gmu_dropout", m3["per_class_f1"]["gmu_dropout"], m3["results"][4]["test_macro_f1"]),
):
    check(f"{name} mean(per_class) == macro", float(np.mean(pcf)), macro, 1e-5)

print("\n== 3. exact match recomputed from m3_predictions.npz ==")
targets = z["targets"]
print(f"  targets shape {targets.shape}; test support per class sums to {int(targets.sum())}")
for cname, key in (("image_only", 0), ("text_only", 1), ("simple_fusion", 2),
                   ("gmu_no_dropout", 3), ("gmu_dropout", 4)):
    pred = z[f"pred_{cname}"]
    em = float((pred == targets).all(axis=1).mean())
    check(f"{cname} exact_match (npz vs json)", em, m3["results"][key]["test_exact_match"], 1e-9)
    print(f"       mean predicted labels/movie = {pred.sum(axis=1).mean():.4f}")

print("\n== 4. per-class test support used in Table 'perclass' ==")
sup = targets.sum(axis=0).astype(int)
print(f"  support: n={len(sup)} min={sup.min()} max={sup.max()} "
      f"ratio={sup.max()/sup.min():.1f} total={sup.sum()}")
for g, s in zip(m3["genres"], sup):
    pass
print(f"  Drama={sup[m3['genres'].index('Drama')]} Comedy={sup[m3['genres'].index('Comedy')]} "
      f"Short={sup[m3['genres'].index('Short')]} Film-Noir={sup[m3['genres'].index('Film-Noir')]}")

print("\n== 5. support_analysis consistency (m3_results.json vs m3_error_analysis.json) ==")
same = ea["support_analysis"] == m3["support_analysis"]
print(("  OK   " if same else "  FAIL ") + "support_analysis identical in both files")
ok, fail = (ok + 1, fail) if same else (ok, fail + 1)
for name, d in m3["support_analysis"].items():
    tot = sum(d.values())
    good = tot == 7805
    print(("  OK   " if good else "  FAIL ") + f"{name}: parts sum to {tot} (test n=7805)")
    ok, fail = (ok + 1, fail) if good else (ok, fail + 1)
    print(f"       net gain a_only - b_only = {d['a_only'] - d['b_only']}, "
          f"ratio b_only/a_only = {d['b_only']/d['a_only']:.2f}")

print("\n== 6. error_counts consistency ==")
same_ea = ea["error_counts"] == m3["error_counts"]
print(("  OK   " if same_ea else "  FAIL ") + "error_counts identical in both files")
for name in ("image_only", "text_only", "gmu_no_dropout"):
    drama = next(e for e in m3["error_counts"][name] if e["genre"] == "Drama")
    print(f"  {name:15s} Drama FP={drama['false_positive']:5d} FN={drama['false_negative']:4d} "
          f"total={drama['total']}")
red = 1 - 1504 / 2623
print(f"  Drama FP reduction image_only -> gmu_no_dropout = {red*100:.1f}%")

print("\n== 7. split sizes and totals ==")
sp = m2["splits"]
print(f"  splits {sp}; sum={sum(sp.values())} (25959 - 6 duplicates = 25953)")
dup_rows = list(csv.DictReader(open(R / "dedup_dropped_indices.csv", encoding="utf-8")))
exact_rows = list(csv.DictReader(open(R / "exact_duplicate_records.csv", encoding="utf-8")))
print(f"  exact_duplicate_records.csv: {len(exact_rows)} pairs; "
      f"dedup_dropped_indices.csv: {len(dup_rows)} pairs")
straddle = [r for r in dup_rows if r["split_id1"] != r["split_id2"]]
print(f"  pairs straddling two splits (leakage channels): {len(straddle)} -> "
      + ", ".join(f"{r['kept_split']}/{r['dropped_split']}" for r in straddle))

print("\n== 8. compute totals quoted in the report ==")
t_m2 = sum(r["train_time_s"] for r in m2["results"])
t_m3 = sum(r["train_time_s"] for r in m3["results"])
t_ft = sum(r["train_time_s"] for r in ft["results"])
print(f"  M2 total {t_m2:.1f}s  M3 total {t_m3:.1f}s  joint {t_ft:.1f}s")
print(f"  grand total {t_m2+t_m3+t_ft:.1f}s = {(t_m2+t_m3+t_ft)/60:.1f} min = "
      f"{(t_m2+t_m3+t_ft)/3600:.2f} GPU-hours")
print(f"  ratio to 3h estimate = {3*3600/(t_m2+t_m3+t_ft):.1f}x, to 5h = {5*3600/(t_m2+t_m3+t_ft):.1f}x")
gmu_time = m3["results"][3]["train_time_s"]
print(f"  joint/frozen-GMU time ratio = {t_ft/gmu_time:.2f}x ({gmu_time:.1f}s)")
print(f"  params: joint/GMU = {ft['results'][0]['params']/m3['results'][3]['params']:.1f}x, "
      f"joint/simple-fusion = {ft['results'][0]['params']/m3['results'][2]['params']:.0f}x")

print("\n== 9. dev minus test gaps quoted in tab:behaviour ==")
pairs = [
    ("Image R-18", m2["history"]["image"], 0, m2),
    ("DistilBERT", m2["history"]["text"], 1, m2),
    ("Fusion M2", m2["history"]["fusion"], 2, m2),
    ("Image R-50", m3["history"]["image"], 0, m3),
    ("BERT", m3["history"]["text"], 1, m3),
    ("Fusion M3", m3["history"]["simple_fusion"], 2, m3),
    ("GMU", m3["history"]["gmu_no_dropout"], 3, m3),
    ("GMU+d", m3["history"]["gmu_dropout"], 4, m3),
]
for name, hist, idx, src in pairs:
    be = hist["best_epoch"]
    dev = hist["val_macro_f1"][be - 1]
    test = src["results"][idx]["test_macro_f1"]
    print(f"  {name:12s} best_ep={be:2d}/{len(hist['train_loss']):2d} dev={dev:.4f} "
          f"test={test:.4f} gap={test-dev:+.4f}")

print(f"\n{'='*60}\nchecked {ok} assertions, {fail} failure(s)")
sys.exit(1 if fail else 0)
