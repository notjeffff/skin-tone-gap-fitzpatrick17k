"""Holm-corrected contrasts and repeated all-type CV summary (notebook 09). CPU, no training."""
import glob, os, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

IN = os.environ.get("INPUT_ROOT", "/kaggle/input"); NB = int(os.environ.get("NBOOT", 5000))
allf = glob.glob(f"{IN}/**/*.csv", recursive=True)
rng = np.random.default_rng(0)

seed_dirs = sorted({os.path.dirname(f) for f in allf if re.search(r"/probs_seed0\.csv$", f)})
def src(d):
    try: return str(pd.read_csv(f"{d}/probs_seed0.csv", nrows=3).path.iloc[0]).lower()
    except Exception: return ""
orig = [d for d in seed_dirs if "original" in src(d)]
LIGHT_DIR = (orig or [None])[0]
print("light-only predictions:", LIGHT_DIR)

# all-type CV: probs_seed{R}_cv{k}.csv (R = repeat); keep one folder per repeat
CV = {}
for f in allf:
    m = re.search(r"/probs_seed(\d+)_cv(\d)\.csv$", f)
    if m: CV.setdefault(int(m.group(1)), {}).setdefault(os.path.dirname(f), []).append(f)
CV = {r: sorted(max(v.values(), key=len)) for r, v in CV.items()}
for r, fs in sorted(CV.items()): print(f"all-type repeat {r}: {len(fs)} folds")

sens = lambda p, y: float((p[y == 1] >= .5).mean())
auc = lambda p, y: float(roc_auc_score(y, p))
G = {"I-III": [1, 2, 3], "IV-V": [4, 5], "VI": [6], "IV-VI": [4, 5, 6]}
def contrast(P, lo, hi, st, nb=NB):
    L = P[P.fst.isin(G[lo])]; H = P[P.fst.isin(G[hi])]
    pl, yl, ph, yh = L.prob.values, L.y.values, H.prob.values, H.y.values
    pt = st(pl, yl) - st(ph, yh); bs = np.empty(nb)
    for b in range(nb):
        i = rng.integers(0, len(yl), len(yl)); j = rng.integers(0, len(yh), len(yh))
        bs[b] = st(pl[i], yl[i]) - st(ph[j], yh[j])
    p = max(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), 1 / nb)
    return pt, *np.percentile(bs, [2.5, 97.5]), p
PAIRS = [("I-III", "VI"), ("IV-V", "VI"), ("I-III", "IV-V")]

def holm_table(P, title):
    rows = []
    for lo, hi in PAIRS:
        for name, st in (("sensitivity", sens), ("AUC", auc)):
            pt, l, h, p = contrast(P, lo, hi, st, NB if name == "sensitivity" else 2000)
            rows.append(dict(contrast=f"{lo} minus {hi}", metric=name, gap=pt, ci_lo=l, ci_hi=h, p=p))
    T = pd.DataFrame(rows); T["p_holm"] = multipletests(T.p, method="holm")[1]
    print("=" * 80); print(title); print("=" * 80); print(T.round(4).to_string(index=False)); print()
    return T

if LIGHT_DIR:
    ds = [pd.read_csv(f) for f in sorted(glob.glob(f"{LIGHT_DIR}/probs_seed[0-9].csv"))]
    for d in ds: d["h"] = d.path.map(lambda p: os.path.splitext(os.path.basename(p))[0])
    PL = pd.concat(ds).groupby("h").agg(prob=("prob", "mean"), y=("y", "first"), fst=("fst", "first")).reset_index()
    TL = holm_table(PL, "LIGHT-ONLY TRAINING (seed-averaged scores, as in Table III)")
if 0 in CV:
    PC = pd.concat([pd.read_csv(f) for f in CV[0]], ignore_index=True)
    TC = holm_table(PC, "ALL-TYPE TRAINING, notebook 05 (pooled out-of-fold, as in Table III)")

R = []
for r, fs in sorted(CV.items()):
    P = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    row = dict(repeat=r, folds=len(fs), images=P.path.nunique())
    for t in range(1, 7):
        x = P[P.fst == t]; row[f"sens_{t}"] = sens(x.prob.values, x.y.values); row[f"auc_{t}"] = auc(x.prob.values, x.y.values)
    for lo, hi in PAIRS + [("I-III", "IV-VI")]:
        L = P[P.fst.isin(G[lo])]; H = P[P.fst.isin(G[hi])]
        row[f"sens {lo}-{hi}"] = sens(L.prob.values, L.y.values) - sens(H.prob.values, H.y.values)
        row[f"auc {lo}-{hi}"] = auc(L.prob.values, L.y.values) - auc(H.prob.values, H.y.values)
    R.append(row)
R = pd.DataFrame(R).set_index("repeat")
pd.set_option("display.width", 250)
print("PER REPEAT (paper, repeat 0: sens I-VI .73 .74 .77 .77 .65 .48; AUC VI .85; I-III minus VI +0.27 / +0.07)")
print(R.round(3).T.to_string())
if len(R) > 1:
    S = pd.DataFrame({"mean": R.mean(), "min": R.min(), "max": R.max(), "sd": R.std()}).drop(["folds", "images"])
    print("\nACROSS REPEATS"); print(S.round(3).to_string())
    print("\nFST VI gap positive in every repeat (I-III minus VI sensitivity):", bool((R["sens I-III-VI"] > 0).all()))
