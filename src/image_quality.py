"""Image quality, lighting and skin colour vs the FST VI gap (notebook 07). CPU, no training."""
import glob, os, re, time
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage, stats
from skimage.color import rgb2lab
import statsmodels.formula.api as smf

IN = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
csvs = glob.glob(f"{IN}/**/*.csv", recursive=True)

# saved light-only predictions from notebook 01 (original images, not the background-removed copy)
seed_dirs = sorted({os.path.dirname(f) for f in csvs if re.search(r"/probs_seed0\.csv$", f)})
def src(d):
    try: return str(pd.read_csv(f"{d}/probs_seed0.csv", nrows=3).path.iloc[0]).lower()
    except Exception: return ""
orig = [d for d in seed_dirs if "original" in src(d)]
PROB_DIR = (orig or seed_dirs)[0]
print("predictions from:", PROB_DIR)

# Fitzpatrick17k label CSV (needs url and fitzpatrick_scale)
LAB = None
for c in csvs:
    try: cols = pd.read_csv(c, nrows=1).columns
    except Exception: continue
    if {"md5hash", "fitzpatrick_scale", "url", "label"} <= set(cols): LAB = c; break
print("labels from:", LAB)

imgs = {}
for p in glob.glob(f"{IN}/**/*.jpg", recursive=True) + glob.glob(f"{IN}/**/*.png", recursive=True):
    if "original" in p.lower() or "finalfitz" in p.lower(): imgs.setdefault(os.path.splitext(os.path.basename(p))[0], p)
print(len(imgs), "original images found")

# seed-averaged score per test image, as in Table III
ds = []
for f in sorted(glob.glob(f"{PROB_DIR}/probs_seed[0-9].csv")):
    d = pd.read_csv(f); d["h"] = d.path.map(lambda p: os.path.splitext(os.path.basename(p))[0]); ds.append(d)
A = pd.concat(ds).groupby("h").agg(prob=("prob", "mean"), y=("y", "first"), fst=("fst", "first")).reset_index()
lab = pd.read_csv(LAB).drop_duplicates("md5hash").set_index("md5hash")
A["dx"] = A.h.map(lab["label"])
u = A.h.map(lab["url"]).fillna(A.h.map(lab["url_alphanum"]) if "url_alphanum" in lab else "")
A["site"] = np.where(u.astype(str).str.contains("dermaamin"), "dermaamin", "atlas")
def fam(s):
    s = str(s).lower()
    if "kaposi" in s: return "kaposi"
    if "squamous" in s: return "scc"
    if "basal cell" in s: return "bcc"
    if "melanoma" in s or "lentigo maligna" in s: return "melanoma"
    return "other"
A["fam"] = A.dx.map(fam)
A["grp"] = np.where(A.fst <= 3, "I-III", np.where(A.fst <= 5, "IV-V", "VI"))
A["det"] = (A.prob >= .5).astype(int)
print(len(A), "test images;", int(A.y.sum()), "malignant")

# per-image measurements (resized to at most 512 px on the long side)
def measure(path):
    im = Image.open(path); w, h = im.size; fsize = os.path.getsize(path)
    im = im.convert("RGB"); im.thumbnail((512, 512))
    x = np.asarray(im, dtype=np.float64) / 255.0
    L = rgb2lab(x); Lc, bc = L[..., 0], L[..., 2]
    gray = x.mean(2)
    H, W = Lc.shape; m = max(1, int(0.12 * min(H, W)))
    frame = np.zeros((H, W), bool); frame[:m] = frame[-m:] = True; frame[:, :m] = frame[:, -m:] = True
    ita = np.degrees(np.arctan2(Lc[frame] - 50, bc[frame]))           # ITA on the outer frame (surrounding skin)
    return dict(width=w, height=h, megapixels=w * h / 1e6, bits_per_pixel=8 * fsize / (w * h),
                brightness=Lc.mean(), contrast=Lc.std(),
                sharpness=np.log10(ndimage.laplace(gray).var() + 1e-8),
                saturation=np.sqrt(L[..., 1] ** 2 + bc ** 2).mean(),
                colour_cast_b=bc.mean(), dark_fraction=(Lc < 20).mean(),
                ita_frame=np.median(ita))
t = time.time(); rows = []; miss = 0
for i, h in enumerate(A.h):
    p = imgs.get(h)
    if p is None: miss += 1; continue
    try: rows.append(dict(h=h, **measure(p)))
    except Exception: miss += 1
    if i % 2000 == 0: print(i, f"{time.time() - t:.0f}s", flush=True)
F = pd.DataFrame(rows); D = A.merge(F, on="h")
D.to_csv(f"{OUT}/image_quality_features.csv", index=False)
print(len(D), "measured,", miss, "missing/unreadable")

FEATS = ["megapixels", "bits_per_pixel", "brightness", "contrast", "sharpness", "saturation", "colour_cast_b", "dark_fraction"]
M = D[D.y == 1].copy()
for c in FEATS + ["ita_frame"]: M["z_" + c] = (M[c] - M[c].mean()) / M[c].std()
M["grp"] = pd.Categorical(M.grp, ["I-III", "IV-V", "VI"])

print("=" * 78); print("1. MEDIAN OF EACH MEASURE BY SKIN GROUP (malignant test images)"); print("=" * 78)
print(M.groupby("grp", observed=True)[FEATS + ["ita_frame"]].median().round(3).T.to_string())
print("\nKruskal-Wallis p (do the groups differ?):")
for c in FEATS + ["ita_frame"]:
    if M[c].std() > 0: print(f"  {c:15s} p={stats.kruskal(*[g[c].values for _, g in M.groupby('grp', observed=True)]).pvalue:.3g}")

print("\n" + "=" * 78); print("2. WITHIN FST VI: MISSED vs DETECTED CANCERS (median, Mann-Whitney p)"); print("=" * 78)
V = M[M.grp == "VI"]
for c in FEATS + ["ita_frame"]:
    a, b = V[V.det == 1][c], V[V.det == 0][c]
    if M[c].std() > 0: print(f"  {c:15s} detected {a.median():8.3f}  missed {b.median():8.3f}  p={stats.mannwhitneyu(a, b).pvalue:.3g}  (n={len(a)}/{len(b)})")

print("\n" + "=" * 78); print("3. ODDS OF DETECTION, FST VI vs I-III, BEFORE AND AFTER ADJUSTMENT (logistic regression)"); print("=" * 78)
def orvi(formula, data=M):
    r = smf.logit(formula, data).fit(disp=0); k = [n for n in r.params.index if "VI]" in n][0]
    lo, hi = np.exp(r.conf_int().loc[k]); return np.exp(r.params[k]), lo, hi
# quality = properties of the photo itself; lighting/colour = also carry skin tone, so read those rows with care
QUAL = ["megapixels", "bits_per_pixel", "sharpness", "contrast", "colour_cast_b"]
LIGHT = ["brightness", "dark_fraction", "saturation"]
zq = " + ".join("z_" + c for c in QUAL if M[c].std() > 0)
zl = " + ".join("z_" + c for c in LIGHT if M[c].std() > 0)
for name, f in [("group only", "det ~ grp"),
                ("+ website + subtype (paper: 0.22-0.23)", "det ~ grp + C(site) + C(fam)"),
                ("+ image quality", f"det ~ grp + {zq}"),
                ("+ website + subtype + image quality", f"det ~ grp + C(site) + C(fam) + {zq}"),
                ("+ all above + lighting/exposure (*)", f"det ~ grp + C(site) + C(fam) + {zq} + {zl}")]:
    try: o, lo, hi = orvi(f); print(f"  {name:42s} OR {o:.2f} [{lo:.2f}, {hi:.2f}]")
    except Exception as e: print(f"  {name:42s} failed: {e}")
print("  (*) brightness and dark fraction partly measure skin tone itself, so this row over-adjusts.")

print("\n" + "=" * 78); print("4. CONTINUOUS SKIN COLOUR (ITA on the image frame)"); print("=" * 78)
rho, p = stats.spearmanr(D.fst, D.ita_frame); print(f"  FST vs ITA, all test images: Spearman rho {rho:.2f} (p={p:.2g})  (lower ITA = darker)")
print("  median ITA by FST:", D.groupby("fst").ita_frame.median().round(1).to_dict())
r = smf.logit("det ~ z_ita_frame", M).fit(disp=0)
print(f"  detection vs ITA (malignant, per 1 SD lighter): OR {np.exp(r.params['z_ita_frame']):.2f} "
      f"[{np.exp(r.conf_int().loc['z_ita_frame']).round(2).tolist()}], p={r.pvalues['z_ita_frame']:.3g}")
o, lo, hi = orvi("det ~ grp + z_ita_frame"); print(f"  FST VI OR adjusted for ITA: {o:.2f} [{lo:.2f}, {hi:.2f}]")
