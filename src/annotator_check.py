"""Skin-type annotation disagreement and the FST VI gap (notebook 10). CPU, no training."""
import glob, os, re
import numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint

IN = os.environ.get("INPUT_ROOT", "/kaggle/input")
csvs = glob.glob(f"{IN}/**/*.csv", recursive=True)
seed_dirs = sorted({os.path.dirname(f) for f in csvs if re.search(r"/probs_seed0\.csv$", f)})
def src(d):
    try: return str(pd.read_csv(f"{d}/probs_seed0.csv", nrows=3).path.iloc[0]).lower()
    except Exception: return ""
PROB_DIR = ([d for d in seed_dirs if "original" in src(d)] or seed_dirs)[0]
LAB = next(c for c in csvs if {"md5hash", "fitzpatrick_scale", "fitzpatrick_centaur"} <= set(pd.read_csv(c, nrows=1).columns))
print("predictions from:", PROB_DIR); print("labels from:", LAB)

ds = []
for f in sorted(glob.glob(f"{PROB_DIR}/probs_seed[0-9].csv")):
    d = pd.read_csv(f); d["h"] = d.path.map(lambda p: os.path.splitext(os.path.basename(p))[0]); ds.append(d)
# seed-averaged score per test image, as in Table III
A = pd.concat(ds).groupby("h").agg(prob=("prob", "mean"), y=("y", "first"), fst=("fst", "first")).reset_index()
lab = pd.read_csv(LAB).drop_duplicates("md5hash").set_index("md5hash")
A["fc"] = pd.to_numeric(A.h.map(lab["fitzpatrick_centaur"]), errors="coerce")
A["dx"] = A.h.map(lab["label"])
B = A[A.fc.between(1, 6)].copy(); B["fc"] = B.fc.astype(int)
print(len(A), "test images;", len(A) - len(B), "without a valid second label")

dist = (B.fst - B.fc).abs()
print(f"exact agreement {(dist == 0).mean():.3f}; within one level {(dist <= 1).mean():.3f}; two or more apart {(dist >= 2).mean():.3f}")
print("(computed on test images with both labels)\n")
print("all test images: rows = fitzpatrick_scale, columns = fitzpatrick_centaur"); print(pd.crosstab(B.fst, B.fc))
print("\nmalignant test images"); print(pd.crosstab(B[B.y == 1].fst, B[B.y == 1].fc))

def sens(x):
    m = x[x.y == 1]; k = int((m.prob >= .5).sum()); n = len(m)
    if n == 0: return "  -"
    lo, hi = proportion_confint(k, n, method="wilson"); return f"{k/n:.2f} [{lo:.2f},{hi:.2f}] n={n}"
print(f"{'FST':4s} {'Scale AI labels':26s} {'Centaur Labs labels':26s} {'both agree':26s}")
for t in range(1, 7):
    print(f"{t:<4d} {sens(A[A.fst == t]):26s} {sens(B[B.fc == t]):26s} {sens(B[(B.fst == t) & (B.fc == t)]):26s}")
for name, X, col in (("Scale AI", A, "fst"), ("Centaur Labs", B, "fc"), ("both agree", B[B.fst == B.fc], "fst")):
    m = X[X.y == 1]; L = m[m[col] <= 3]; V = m[m[col] == 6]
    print(f"I-III minus VI sensitivity, {name:12s}: {(L.prob >= .5).mean() - (V.prob >= .5).mean():+.3f}")

V = B[(B.fst == 6) & (B.y == 1)]
print(f"{len(A[(A.fst == 6) & (A.y == 1)])} malignant FST VI images; {len(V)} have a Centaur Labs label\n")
for t, g in V.groupby("fc"): print(f"  Centaur Labs FST {t}: {len(g):3d} images, detected {(g.prob >= .5).mean():.2f}")
C = V[V.fc <= 4]
print(f"\nConflicting (Centaur Labs FST I-IV): {len(C)} images, detected {(C.prob >= .5).mean():.2f}")
print(f"Agreeing (Centaur Labs FST VI):      {(V.fc == 6).sum()} images, detected {(V[V.fc == 6].prob >= .5).mean():.2f}")
print("\nConflicting images (open these to inspect):")
print(C.sort_values("fc")[["h", "fc", "dx", "prob"]].rename(columns={"h": "md5hash", "fc": "centaur"}).round(3).to_string(index=False))
