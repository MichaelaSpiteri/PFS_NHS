# ============================================
# POPCMS — Early-Fusion (Intensity + Jacobian)
# Elastic-Net Logistic (saga)
# Temporal aggregation (baseline + slopes), FDR, CV metrics, VOI export
# With class-weight tuning + threshold tuning
#
# UPDATED:
#  - Runs 3 modes: fused / int / jac
#  - Plot title suffixes + saved filenames
#  - Violin plots for top 3 ENet features reinstated
#  - CV ROC + PR plots
#  - Full report per mode: logs + figures -> single PDF
# ============================================

# ---------- CONFIG ----------
TOP_K_VOI = 5
TOP_N_ENET = 20
TOPN_ENET_VIOLIN = 3

ROBUST_SLOPE = "ols"
LOG_VARIANCE_FOR_SLOPE = True

N_SPLITS = 5
N_REPEATS = 5
GRID_L1RATIO = [0.3, 0.5, 0.7, 0.9]
GRID_C = [0.25, 0.5, 1.0, 2.0]
ENET_POS_WEIGHT_GRID = [1, 2, 3, 4, 6, 8, 10]
ENET_MAX_ITER = 20000

# MODES we will run
MODES_TO_RUN = ["fused", "int", "jac"]

# ---------- OUTCOME CONFIG ----------
OUTCOME_RAW_COL = "ataxia_ynnotass"   # column in CMS_data.csv
OUTCOME_NAME    = "Ataxia"
OUTCOME_POS_RAW = 1                  # yes
OUTCOME_NEG_RAW = 2                  # no
OUTCOME_COL_BIN = "ATAXIA"           # internal binary column (0/1)


# ---------- GROUPING CONFIG ----------
CORTEX_GROUPS = {
    "Left_Anterior":   ["Left_I_IV", "Left_V"],
    "Left_VI":         ["Left_VI"],
    "Left_Crus":       ["Left_CrusI", "Left_CrusII"],
    "Left_PostA":      ["Left_VIIb", "Left_VIIIa", "Left_VIIIb"],
    "Left_PostB":      ["Left_IX", "Left_X"],

    "Right_Anterior":  ["Right_I_IV", "Right_V"],
    "Right_VI":        ["Right_VI"],
    "Right_Crus":      ["Right_CrusI", "Right_CrusII"],
    "Right_PostA":     ["Right_VIIb", "Right_VIIIa", "Right_VIIIb"],
    "Right_PostB":     ["Right_IX", "Right_X"],

    "Vermis_Anterior": ["Vermis_I_IV", "Vermis_V"],
    "Vermis_VI_VII":   ["Vermis_VI", "Vermis_VIIb", "Vermis_VII"],
    "Vermis_Posterior":["Vermis_VIIIa", "Vermis_VIIIb", "Vermis_IX", "Vermis_X"],
}

KEEP_INDIVIDUAL_PREFIXES = [
    "Left_Dentate", "Right_Dentate",
    "Left_Interposed", "Right_Interposed",
    "Left_Fastigial", "Right_Fastigial",
    "Left_ION", "Right_ION",
    "Left_RN", "Right_RN"
]

# ---------- IMPORTS ----------
import os, re, copy, sys, io, textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import scipy.io as sio
from scipy.ndimage import zoom, map_coordinates, sobel
from sklearn.linear_model import LinearRegression, TheilSenRegressor, HuberRegressor, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    balanced_accuracy_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, recall_score,
    roc_curve, precision_recall_curve, auc
)
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from matplotlib.backends.backend_pdf import PdfPages


# ---------- PATHS ----------
nifti_base  = '/Users/michaelaspiteri/Documents/POPCMS/NIFTI_SAMPLE_REGISTERED_SUIT'
byprod_base = '/Users/michaelaspiteri/Documents/POPCMS/NIFTI_SAMPLE_BYPRODUCTS_SUIT'
atlas_path  = '/Users/michaelaspiteri/Documents/POPCMS/Atlases/Cerebellum-SUIT-MRICroN/Cerebellum-SUIT.nii.gz'
lut_path    = '/Users/michaelaspiteri/Documents/POPCMS/Atlases/Cerebellum-SUIT-MRICroN/Cerebellum-SUIT.nii.txt'
left_ion_mask_path  = '/Users/michaelaspiteri/Documents/MATLAB/spm/toolbox/suit/templates/left_ION.nii.gz'
right_ion_mask_path = '/Users/michaelaspiteri/Documents/MATLAB/spm/toolbox/suit/templates/right_ION.nii.gz'
left_rn_mask_path   = '/Users/michaelaspiteri/Documents/MATLAB/spm/toolbox/suit/templates/left_rn.nii.gz'
right_rn_mask_path  = '/Users/michaelaspiteri/Documents/MATLAB/spm/toolbox/suit/templates/right_rn.nii.gz'
csv_path    = '/Users/michaelaspiteri/Documents/POPCMS/CMS_data.csv'
voi_dir     = '/Users/michaelaspiteri/Documents/POPCMS/TopFusedVOIs/'
os.makedirs(voi_dir, exist_ok=True)

# Base report directory
REPORT_BASE = Path('/Users/michaelaspiteri/Documents/POPCMS/reports')
REPORT_BASE.mkdir(parents=True, exist_ok=True)


METHODS_NARRATIVE = r"""
Overview.
This analysis tests whether longitudinal cerebellar MRI features predict the presence of postoperative speech impairment (POSI). Two MRI-derived modalities are used: (1) intensity features from registered SUIT-space NIfTIs and (2) log-Jacobian features reflecting local deformation from SUIT normalization fields. We evaluate three input settings: fused (intensity + Jacobian), intensity-only, and Jacobian-only. For each setting, features are computed per lobule, temporally summarized per patient, and used in an Elastic-Net logistic regression model.

Atlas and regions.
Lobular regions are defined using the SUIT cerebellar atlas. Additional nuclei masks (left/right ION and RN) are inserted into the atlas as new labels. For each atlas label, voxel indices are precomputed to speed up extraction. Cortical lobules are optionally grouped into anatomical composites (left/right anterior, VI, Crus, posterior A/B, vermis groups). Individual nuclei (Dentate, Interposed, Fastigial, ION, RN) are never grouped or dropped.

Per-scan feature extraction.
For each scan folder, acquisition time is inferred from the folder naming convention and mapped to days relative to surgery (−14, +1, +60, +360).

Intensity modality: the NIfTI is resampled to atlas resolution; for each lobule label we compute voxelwise mean and variance.

Jacobian modality: for that patient, a corresponding SUIT deformation *_snc.mat is loaded. The displacement field is interpolated to scan space, spatial derivatives are computed, and a Jacobian determinant map is formed. The log-Jacobian is resampled to atlas space and summarized per lobule (mean/variance). Scans missing either a NIfTI or deformation field are skipped for Jacobian extraction.

Interpolation and temporal aggregation.
Within each patient, lobular time series are linearly interpolated over acquisition days to reduce missingness. Patients without POSI labels are excluded. For each lobule and modality we compute two temporal summaries:

Baseline mean: the earliest available lobular mean value.

Slope mean: robust linear slope of lobular mean versus acquisition days.
These summaries yield one feature row per patient per modality. Grouped cortical composites and left-right asymmetry indices are then computed from the baseline/slope features.

Early fusion and preprocessing.
Depending on the run mode, we build X and y as:

fused: inner join of intensity and Jacobian patient tables on PatientID and POSI.

int / jac: single modality table only.
Before modeling, remaining NaNs in features are filled by the per-feature median. Features are standardized within each CV fold.

Modeling: Elastic-Net logistic regression.
We use logistic regression with Elastic-Net penalty (solver saga) to handle correlated lobular features and perform embedded feature selection. Hyperparameters are tuned via repeated stratified 5-fold CV:

l1_ratio ∈ {0.3, 0.5, 0.7, 0.9}

C ∈ {0.25, 0.5, 1.0, 2.0}

positive-class weights (POSI+) to account for imbalance.
The best model is chosen by highest mean balanced accuracy across repeats. Final metrics reported in the log include balanced accuracy, ROC-AUC, and PR-AUC.

Threshold tuning.
To prioritize sensitivity for POSI while maintaining clinical specificity, we tune a decision threshold on CV-held-out probabilities. The selected threshold maximizes POSI recall subject to a minimum specificity constraint (default ≥0.70). The tuned threshold is used for a descriptive final classification report.

Feature inspection and univariate testing.
After fitting the best ENet model on all patients, non-zero coefficients are ranked by absolute weight. We report the top-N features with human-readable lobule names. For each top feature, we run a Mann–Whitney U test between POSI groups and compute Cliff’s δ effect size. P-values are corrected using Benjamini–Hochberg FDR. The top three ENet features are visualized with violin plots showing group separation and MWU p-values.

VOI export.
To visualize the strongest anatomical contributors, ENet coefficient magnitudes are aggregated per lobule. The top-K lobules are written to a rank-coded NIfTI mask (rank 1 = most important) and a CSV legend. Export is skipped if no coefficient maps to a lobular feature.

Reporting.
Each modality mode produces a standalone report folder containing a console log, figures, and a single combined PDF. The PDF includes a title page, methods narrative, captured logs, and all saved figures (ROC, PR, ENet weights, violins), each with captions.
"""

# ============================================
# 0) REPORTING HELPERS (log capture, figure saving, pdf)
# ============================================
class TeeStdout:
    """Mirror prints to console AND a file."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()

def make_run_dirs(mode):
    run_dir = REPORT_BASE / f"run_{mode}"
    fig_dir = run_dir / "figures"
    run_dir.mkdir(exist_ok=True, parents=True)
    fig_dir.mkdir(exist_ok=True, parents=True)
    return run_dir, fig_dir

def save_fig(fig_dir, stem):
    """Save current matplotlib figure to fig_dir with stem."""
    out = fig_dir / f"{stem}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"[FIG] saved {out.name}")
    return out

def _add_text_pages(pdf, text, title="Console log", lines_per_page=48, fontsize=9):
    lines = text.splitlines()
    chunks = [lines[i:i+lines_per_page] for i in range(0, len(lines), lines_per_page)]
    for page_idx, chunk in enumerate(chunks, 1):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.suptitle(f"{title} (page {page_idx}/{len(chunks)})", fontsize=12, y=0.98)
        y = 0.94
        line_height = 0.018
        for ln in chunk:
            fig.text(0.05, y, ln, ha="left", va="top", fontsize=fontsize, family="monospace")
            y -= line_height
            if y < 0.05:
                break
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

def _add_figure_page(pdf, img_path, caption=""):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.05, 0.22, 0.90, 0.73])
    img = plt.imread(str(img_path))
    ax.imshow(img)
    ax.axis("off")
    cap = (caption or "").strip()
    wrapped = "\n".join(textwrap.wrap(cap, width=110))
    fig.text(0.05, 0.16, "Figure: " + img_path.stem.replace("_", " "),
             fontsize=11, weight="bold", ha="left")
    fig.text(0.05, 0.12, wrapped, fontsize=9, ha="left", va="top")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

def build_single_pdf(run_dir, text_log_path, fig_dir, captions=None, out_name="full_report.pdf"):
    captions = captions or {}
    out_pdf = Path(run_dir) / out_name
    figs = sorted(Path(fig_dir).glob("*.png"))
    with PdfPages(out_pdf) as pdf:
        # Title page
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.5, 0.7, "POPCMS Elastic-Net Report", ha="center", fontsize=20, weight="bold")
        fig.text(0.5, 0.62, f"Run: {Path(run_dir).name}", ha="center", fontsize=12)
        fig.text(0.5, 0.56, f"Figures: {len(figs)}", ha="center", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        
        # Methods narrative pages ---
        _add_text_pages(pdf, METHODS_NARRATIVE.strip(), title="Methods narrative", lines_per_page=42, fontsize=10)


        # Logs
        if Path(text_log_path).exists():
            log_text = Path(text_log_path).read_text()
            _add_text_pages(pdf, log_text, title="Console log")
        else:
            _add_text_pages(pdf, "[No log file found]", title="Console log")

        # Figures
        if not figs:
            _add_text_pages(pdf, "[No figures found]", title="Figures")
        else:
            for p in figs:
                cap = captions.get(p.stem, "")
                _add_figure_page(pdf, p, cap)

    print(f"\n[REPORT] Single combined PDF saved to: {out_pdf}")
    return out_pdf


# ============================================
# 1) Atlas + masks + naming
# ============================================
atlas_img  = nib.load(atlas_path)
atlas_data = atlas_img.get_fdata()
target_shape = atlas_data.shape
W = np.prod(target_shape)

left_ion_mask  = nib.load(left_ion_mask_path).get_fdata().astype(bool)
right_ion_mask = nib.load(right_ion_mask_path).get_fdata().astype(bool)
left_rn_mask   = nib.load(left_rn_mask_path).get_fdata().astype(bool)
right_rn_mask  = nib.load(right_rn_mask_path).get_fdata().astype(bool)

max_id = int(atlas_data.max())
new_left_ion_id  = max_id + 1
new_right_ion_id = max_id + 2
new_left_rn_id   = max_id + 3
new_right_rn_id  = max_id + 4

atlas_data[left_ion_mask]  = new_left_ion_id
atlas_data[right_ion_mask] = new_right_ion_id
atlas_data[left_rn_mask]   = new_left_rn_id
atlas_data[right_rn_mask]  = new_right_rn_id

vrow = atlas_data.reshape(-1)
unique_labels = np.unique(atlas_data.astype(int))
unique_labels = unique_labels[unique_labels > 0]
idxdict = {val: np.where(vrow == val)[0] for val in unique_labels}
dist_vals = len(unique_labels)

print("Number of lobules (including new):", dist_vals)

lobule_names = {
    new_left_ion_id:"Left_ION", new_right_ion_id:"Right_ION",
    new_left_rn_id:"Left_RN",  new_right_rn_id:"Right_RN"
}

with open(lut_path, 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                lid = int(parts[0])
                lobule_names[lid] = "_".join(parts[1:])
            except:
                pass

def idx_to_prefix(i):
    lob_id = unique_labels[i]
    return lobule_names.get(lob_id, f"Lobule_{lob_id}")

def build_prefix_index_map():
    mp = {}
    for i in range(dist_vals):
        p = idx_to_prefix(i)
        mp.setdefault(p, []).append(i)
    return mp

PREFIX_TO_IDXS = build_prefix_index_map()
GROUP_STEMS = ["baseline_mean", "slope_mean"]

def humanize_feature_name(name, unique_labels, lobule_names):
    m = re.match(r"Lobule_(\d+)_(mean|var)_(meanT|tvar)(_int|_jac)?$", name)
    if m:
        idx_str, stat, tstat, modality = m.groups()
        idx = int(idx_str)
        if idx < 0 or idx >= len(unique_labels): return name
        lob_id = unique_labels[idx]
        prefix = lobule_names.get(lob_id, f"Lobule_{lob_id}")
        stat_txt = "mean" if stat == "mean" else "spatialVar"
        t_txt = "timeMean" if tstat == "meanT" else "timeVar"
        base = f"{prefix}_{stat_txt}_{t_txt}"
        if modality == "_int": return base + " [int]"
        if modality == "_jac": return base + " [jac]"
        return base

    m0 = re.match(r"Lobule_(\d+)_baseline_(mean|var)(_int|_jac)?$", name)
    if m0:
        idx_str, stat, modality = m0.groups()
        idx = int(idx_str)
        if idx < 0 or idx >= len(unique_labels): return name
        lob_id = unique_labels[idx]
        prefix = lobule_names.get(lob_id, f"Lobule_{lob_id}")
        stat_txt = "mean" if stat == "mean" else "spatialVar"
        base = f"{prefix}_{stat_txt}_baseline"
        if modality == "_int": return base + " [int]"
        if modality == "_jac": return base + " [jac]"
        return base

    m2 = re.match(r"Lobule_(\d+)_slope_(mean|var)(_int|_jac)?$", name)
    if m2:
        idx_str, kind, modality = m2.groups()
        idx = int(idx_str)
        if idx < 0 or idx >= len(unique_labels): return name
        lob_id = unique_labels[idx]
        prefix = lobule_names.get(lob_id, f"Lobule_{lob_id}")
        base = f"{prefix}_slope_{kind}"
        if modality == "_int": return base + " [int]"
        if modality == "_jac": return base + " [jac]"
        return base

    m3 = re.match(r"(.+)_slope_(mean|var)_(int|jac)$", name)
    if m3 and not name.startswith("Lobule_"):
        grp, kind, mod = m3.groups()
        return f"{grp}_slope_{kind} [{mod}]"

    return name

def add_grouped_features(df_patient, modality_suffix):
    for gname, members in CORTEX_GROUPS.items():
        for stem in GROUP_STEMS:
            member_cols = []
            for m in members:
                if m not in PREFIX_TO_IDXS:
                    continue
                for i in PREFIX_TO_IDXS[m]:
                    col = f"Lobule_{i}_{stem}_{modality_suffix}"
                    if col in df_patient.columns:
                        member_cols.append(col)
            if not member_cols:
                continue
            df_patient[f"{gname}_{stem}_{modality_suffix}"] = (
                df_patient[member_cols].mean(axis=1, skipna=True)
            )
    return df_patient

def drop_cortical_individuals(df_patient, modality_suffix):
    cols_to_drop = []
    for i in range(dist_vals):
        prefix = idx_to_prefix(i)
        if any(prefix.startswith(k) for k in KEEP_INDIVIDUAL_PREFIXES):
            continue
        for stem in GROUP_STEMS:
            col = f"Lobule_{i}_{stem}_{modality_suffix}"
            if col in df_patient.columns:
                cols_to_drop.append(col)
    return df_patient.drop(columns=cols_to_drop, errors="ignore")


# ============================================
# 2) Helpers for feature extraction
# ============================================
def get_acq_days_from_foldername(folder_name):
    parts = folder_name.split("_")
    if len(parts) < 3: return None
    op_num, scan_num = parts[1], parts[2]
    if op_num != "1": return None
    return {"1":-14, "2":1, "3":60, "4":360}.get(scan_num, None)

def _safe_mean_var(flat, idx):
    if idx.size == 0:
        return np.nan, np.nan
    return np.nanmean(flat[idx]), np.nanvar(flat[idx])

def robust_slope(x_days, y_vals, method=ROBUST_SLOPE):
    x_days = np.asarray(x_days).reshape(-1,1)
    y_vals = np.asarray(y_vals)
    m = ~np.isnan(y_vals)
    if m.sum() < 2:
        return np.nan
    if method == "theil_sen":
        model = TheilSenRegressor(random_state=42)
    elif method == "huber":
        model = HuberRegressor()
    else:
        model = LinearRegression()
    model.fit(x_days[m], y_vals[m])
    return float(np.atleast_1d(model.coef_)[0])

def compute_lobule_means_vars_intensity(nifti_path):
    img = nib.load(nifti_path).get_fdata()
    zoom_factors = [t/o for t,o in zip(target_shape, img.shape)]
    resampled = zoom(img, zoom_factors, order=3)
    flat = resampled.reshape(-1)
    means, vars_ = [], []
    for val in unique_labels:
        m, v = _safe_mean_var(flat, idxdict[val])
        means.append(m); vars_.append(v)
    return means, vars_

def log_jacobian_from_mat(mat_path, ref_img):
    shape = ref_img.shape
    mat = sio.loadmat(mat_path)
    Tr = mat["Tr"]
    nx, ny, nz, _ = Tr.shape
    X, Y, Z = shape
    grid = np.meshgrid(
        np.linspace(0, nx-1, X),
        np.linspace(0, ny-1, Y),
        np.linspace(0, nz-1, Z),
        indexing="ij"
    )
    coords = np.stack(grid, axis=0)
    disp = np.zeros((X, Y, Z, 3), dtype=np.float32)
    for d in range(3):
        disp[..., d] = map_coordinates(
            Tr[..., d], [coords[0], coords[1], coords[2]],
            order=3, mode="nearest"
        )
    ux, uy, uz = disp[...,0], disp[...,1], disp[...,2]
    dux_dx, dux_dy, dux_dz = sobel(ux,0)/8.0, sobel(ux,1)/8.0, sobel(ux,2)/8.0
    duy_dx, duy_dy, duy_dz = sobel(uy,0)/8.0, sobel(uy,1)/8.0, sobel(uy,2)/8.0
    duz_dx, duz_dy, duz_dz = sobel(uz,0)/8.0, sobel(uz,1)/8.0, sobel(uz,2)/8.0
    J = np.zeros(ux.shape + (3,3))
    J[...,0,0] = 1 + dux_dx; J[...,0,1] = dux_dy; J[...,0,2] = dux_dz
    J[...,1,0] = duy_dx;     J[...,1,1] = 1 + duy_dy; J[...,1,2] = duy_dz
    J[...,2,0] = duz_dx;     J[...,2,1] = duz_dy;     J[...,2,2] = duz_dz
    jac_det = np.linalg.det(J)
    return np.log(np.clip(jac_det, 1e-6, None))

def compute_lobule_means_vars_jacobian(nifti_path, mat_path):
    ref_img = nib.load(nifti_path)
    log_jac = log_jacobian_from_mat(mat_path, ref_img)
    zoom_factors = [t/o for t,o in zip(target_shape, log_jac.shape)]
    resampled = zoom(log_jac, zoom_factors, order=3)
    flat = resampled.reshape(-1)
    means, vars_ = [], []
    for val in unique_labels:
        m, v = _safe_mean_var(flat, idxdict[val])
        means.append(m); vars_.append(v)
    return means, vars_


# ============================================
# 3) Build per-scan tables
# ============================================
def build_scan_table_intensity():
    scan_records = []
    for root, dirs, files in os.walk(nifti_base):
        for d in dirs:
            folder_path = os.path.join(root, d)
            folder_name = os.path.splitext(d)[0]
            pid = folder_name[:6]
            acq_days = get_acq_days_from_foldername(folder_name)
            if acq_days is None:
                continue
            nii_files = [f for f in os.listdir(folder_path)
                         if f.endswith(('.nii','.nii.gz'))]
            rec = {'PatientID': pid, 'FolderName': folder_name, 'AcqDays': acq_days}
            if nii_files:
                nii_path = os.path.join(folder_path, nii_files[0])
                means, vars_ = compute_lobule_means_vars_intensity(nii_path)
                for i,_ in enumerate(unique_labels):
                    rec[f'Lobule_{i}_mean'] = means[i]
                    rec[f'Lobule_{i}_var']  = vars_[i]
            scan_records.append(rec)
    return pd.DataFrame(scan_records).sort_values(['PatientID','AcqDays'])

def build_scan_table_jacobian():
    scan_records = []
    for root, dirs, files in os.walk(nifti_base):
        for d in dirs:
            folder_path = os.path.join(root, d)
            folder_name = os.path.splitext(d)[0]
            pid = folder_name[:6]
            acq_days = get_acq_days_from_foldername(folder_name)
            if acq_days is None:
                continue

            nii_files = [f for f in os.listdir(folder_path)
                         if f.endswith('.nii') or f.endswith('.nii.gz')]
            if not nii_files:
                continue
            nii_path = os.path.join(folder_path, nii_files[0])

            byprod_folders = [f for f in os.listdir(byprod_base) if f.startswith(pid)]
            if not byprod_folders:
                continue
            mat_folder = os.path.join(byprod_base, byprod_folders[0])
            mat_files = [f for f in os.listdir(mat_folder) if f.endswith('_snc.mat')]
            if not mat_files:
                continue
            mat_path = os.path.join(mat_folder, mat_files[0])

            rec = {'PatientID': pid, 'FolderName': folder_name, 'AcqDays': acq_days}
            means, vars_ = compute_lobule_means_vars_jacobian(nii_path, mat_path)
            for i,_ in enumerate(unique_labels):
                rec[f'Lobule_{i}_mean'] = means[i]
                rec[f'Lobule_{i}_var']  = vars_[i]
            scan_records.append(rec)

    return pd.DataFrame(scan_records).sort_values(['PatientID','AcqDays'])

def interpolate_per_patient(df):
    lob_cols = [c for c in df.columns if c.startswith('Lobule_')]
    def _interp_group(g):
        g = g.sort_values('AcqDays')
        gi = g.set_index('AcqDays')
        gi[lob_cols] = gi[lob_cols].interpolate(method='index', limit_direction='both')
        return gi.reset_index()
    df = df.groupby('PatientID', group_keys=False).apply(_interp_group).reset_index(drop=True)
    df = df.dropna(subset=lob_cols, how='all').reset_index(drop=True)
    return df


# ============================================
# 4) Merge CMS and aggregate per patient
# ============================================
def merge_cms(df_scans):
    cms_df = pd.read_csv(csv_path)

    cms_df['PatientID'] = cms_df['cmsid'].apply(lambda x: f'CMS{int(x):03d}')

    # --- Build binary ataxia label ---
    # Accept numeric or string-coded values; treat NA/not applicable as missing.
    raw = cms_df.get(OUTCOME_RAW_COL)

    # Normalize to numeric where possible
    raw_num = pd.to_numeric(raw, errors="coerce")

    # Map: 1 -> 1 (yes), 2 -> 0 (no), else -> NaN
    cms_df[OUTCOME_COL_BIN] = np.where(raw_num == OUTCOME_POS_RAW, 1,
                               np.where(raw_num == OUTCOME_NEG_RAW, 0, np.nan))

    return df_scans.merge(cms_df, on='PatientID', how='left')



def aggregate_per_patient_slopes(df_scans, do_var_slopes=False):
    all_patients = []
    for pid, g in df_scans.groupby('PatientID'):
        g = g.dropna(subset=['AcqDays']).sort_values('AcqDays')
        if len(g) == 0:
            continue

        yval = g[OUTCOME_COL_BIN].iloc[0]
        if pd.isna(yval):
            continue

        rec = {'PatientID': pid, OUTCOME_COL_BIN: int(yval)}

        lob_mean_cols = [c for c in g.columns if c.startswith("Lobule_") and c.endswith("_mean")]
        if lob_mean_cols:
            rec["n_scans"] = int(g[lob_mean_cols].notna().any(axis=1).sum())
        else:
            rec["n_scans"] = int(len(g))

        x_days = g['AcqDays'].values.astype(float)

        for i in range(dist_vals):
            mean_col = f'Lobule_{i}_mean'
            var_col  = f'Lobule_{i}_var'

            if mean_col in g.columns:
                y_mean = g[mean_col].values.astype(float)
                baseline = np.nan
                for v in y_mean:
                    if not np.isnan(v):
                        baseline = v; break
                rec[f'Lobule_{i}_baseline_mean'] = baseline
                rec[f'Lobule_{i}_slope_mean'] = robust_slope(x_days, y_mean, method=ROBUST_SLOPE)
            else:
                rec[f'Lobule_{i}_baseline_mean'] = np.nan
                rec[f'Lobule_{i}_slope_mean'] = np.nan

            if do_var_slopes:
                if var_col in g.columns:
                    y_var = g[var_col].values.astype(float)
                    rec[f'Lobule_{i}_slope_var'] = robust_slope(x_days, y_var, method=ROBUST_SLOPE)
                else:
                    rec[f'Lobule_{i}_slope_var'] = np.nan

        all_patients.append(rec)

    return pd.DataFrame(all_patients)



# ============================================
# GLOBAL MODALITY TABLES (built once)
# ============================================
print("\n[BUILD] Intensity tables...")
df_scans_int = interpolate_per_patient(build_scan_table_intensity())
df_scans_int = merge_cms(df_scans_int)
df_patient_int = aggregate_per_patient_slopes(df_scans_int, do_var_slopes=False)
df_patient_int = df_patient_int.rename(columns=lambda c: c if not c.startswith('Lobule_') else c + "_int")
df_patient_int = df_patient_int.rename(columns={"n_scans": "n_scans_int"})
df_patient_int = drop_cortical_individuals(add_grouped_features(df_patient_int, "int"), "int")

print("\n[BUILD] Jacobian tables...")
df_scans_jac = interpolate_per_patient(build_scan_table_jacobian())
df_scans_jac = merge_cms(df_scans_jac)
df_patient_jac = aggregate_per_patient_slopes(df_scans_jac, do_var_slopes=False)
df_patient_jac = df_patient_jac.rename(columns=lambda c: c if not c.startswith('Lobule_') else c + "_jac")
df_patient_jac = df_patient_jac.rename(columns={"n_scans": "n_scans_jac"})
df_patient_jac = drop_cortical_individuals(add_grouped_features(df_patient_jac, "jac"), "jac")

# GMT + asym nodes
GMT_NODES_LEFT  = ["Left_Dentate_2301", "Left_Interposed_2302", "Left_ION", "Left_RN"]
GMT_NODES_RIGHT = ["Right_Dentate_2301", "Right_Interposed_2302", "Right_ION", "Right_RN"]

def add_gmt_composites(df_patient, modality_suffix):
    def cols_for(prefixes):
        cols = []
        for p in prefixes:
            if p not in PREFIX_TO_IDXS:
                continue
            for i in PREFIX_TO_IDXS[p]:
                bcol = f"Lobule_{i}_baseline_mean_{modality_suffix}"
                scol = f"Lobule_{i}_slope_mean_{modality_suffix}"
                if bcol in df_patient.columns:
                    cols.append(bcol)
                elif scol in df_patient.columns:
                    cols.append(scol)
        return cols

    left_cols  = cols_for(GMT_NODES_LEFT)
    right_cols = cols_for(GMT_NODES_RIGHT)

    if left_cols:
        df_patient[f"Left_GMT_mean_{modality_suffix}"] = df_patient[left_cols].mean(axis=1, skipna=True)
    if right_cols:
        df_patient[f"Right_GMT_mean_{modality_suffix}"] = df_patient[right_cols].mean(axis=1, skipna=True)
    if left_cols and right_cols:
        df_patient[f"GMT_LR_asym_{modality_suffix}"] = (
            df_patient[f"Left_GMT_mean_{modality_suffix}"] -
            df_patient[f"Right_GMT_mean_{modality_suffix}"]
        )
    return df_patient

df_patient_int = add_gmt_composites(df_patient_int, "int")
df_patient_jac = add_gmt_composites(df_patient_jac, "jac")

ASYM_PREFIX_PAIRS = [
    ("Dentate_2301", "Dentate_2301"),
    ("Interposed_2302", "Interposed_2302"),
    ("ION", "ION"),
    ("RN", "RN"),
]

def add_lr_asym_nodes(df_patient, modality_suffix):
    for baseL, baseR in ASYM_PREFIX_PAIRS:
        L = f"Left_{baseL}"
        R = f"Right_{baseR}"
        L_cols, R_cols = [], []
        for p, store in [(L, L_cols), (R, R_cols)]:
            if p not in PREFIX_TO_IDXS:
                continue
            for i in PREFIX_TO_IDXS[p]:
                bcol = f"Lobule_{i}_baseline_mean_{modality_suffix}"
                scol = f"Lobule_{i}_slope_mean_{modality_suffix}"
                if bcol in df_patient.columns:
                    store.append(bcol)
                elif scol in df_patient.columns:
                    store.append(scol)
        if L_cols and R_cols:
            df_patient[f"Asym_{baseL}_{modality_suffix}"] = (
                df_patient[L_cols].mean(axis=1, skipna=True) -
                df_patient[R_cols].mean(axis=1, skipna=True)
            )
    return df_patient

df_patient_int = add_lr_asym_nodes(df_patient_int, "int")
df_patient_jac = add_lr_asym_nodes(df_patient_jac, "jac")


# ============================================
# 5) MODE RUNNER
# ============================================
def cliffs_delta(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]; y = y[~np.isnan(y)]
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan
    more = 0; less = 0
    for xi in x:
        more += np.sum(xi > y)
        less += np.sum(xi < y)
    return (more - less) / float(n1 * n2)

def mwu_safe(x0, x1):
    x0 = np.asarray(x0, float); x1 = np.asarray(x1, float)
    x0 = x0[~np.isnan(x0)]; x1 = x1[~np.isnan(x1)]
    if len(x0) < 2 or len(x1) < 2:
        return np.nan, np.nan
    if np.nanstd(x0) == 0 and np.nanstd(x1) == 0:
        return np.nan, np.nan
    stat, p = mannwhitneyu(x0, x1, alternative="two-sided")
    return stat, p

def eval_model(model, X_df, y_series, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=42):
    rng = np.random.RandomState(seed)
    baccs, rocs, prs = [], [], []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                              random_state=rng.randint(0, 10_000))
        for tr, te in skf.split(X_df, y_series):
            Xt, Xv = X_df.iloc[tr], X_df.iloc[te]
            yt, yv = y_series.iloc[tr], y_series.iloc[te]
            m = copy.deepcopy(model).fit(Xt, yt)
            ypb = m.predict_proba(Xv)[:,1]
            yp = (ypb >= 0.5).astype(int)
            baccs.append(balanced_accuracy_score(yv, yp))
            rocs.append(roc_auc_score(yv, ypb))
            prs.append(average_precision_score(yv, ypb))
    return (np.mean(baccs), np.std(baccs),
            np.mean(rocs), np.std(rocs),
            np.mean(prs), np.std(prs))

def cv_enet_weight_grid(X, y,
                        l1_grid=GRID_L1RATIO,
                        C_grid=GRID_C,
                        pos_weight_grid=ENET_POS_WEIGHT_GRID):
    best = None
    for l1 in l1_grid:
        for C in C_grid:
            for pw in pos_weight_grid:
                pipe = Pipeline([
                    ('imputer', SimpleImputer(strategy="median")),
                    ('scaler', StandardScaler(with_mean=True, with_std=True)),
                    ('clf', LogisticRegression(
                        penalty='elasticnet', solver='saga',
                        l1_ratio=l1, C=C,
                        class_weight={0:1.0, 1:pw},
                        max_iter=ENET_MAX_ITER,
                        random_state=42))
                ])
                bacc_m, bacc_s, roc_m, roc_s, pr_m, pr_s = eval_model(pipe, X, y)
                print(f"[ENet l1={l1:.2f}, C={C:.2f}, POSI+ w={pw:.1f}]  "
                      f"BAcc={bacc_m:.3f}±{bacc_s:.3f}  ROC={roc_m:.3f}±{roc_s:.3f}  PR={pr_m:.3f}±{pr_s:.3f}")
                if (best is None) or (bacc_m > best[0]):
                    best = (bacc_m, bacc_s, roc_m, roc_s, pr_m, pr_s, l1, C, pw)
    bacc_m, bacc_s, roc_m, roc_s, pr_m, pr_s, l1_opt, C_opt, pos_w_opt = best
    print(f"\n[ElasticNet BEST] l1_ratio={l1_opt}, C={C_opt}, POSI+ weight={pos_w_opt}")
    print(f"Balanced Acc={bacc_m:.3f}±{bacc_s:.3f} | ROC-AUC={roc_m:.3f}±{roc_s:.3f} | PR-AUC={pr_m:.3f}±{pr_s:.3f}")
    return l1_opt, C_opt, pos_w_opt

def threshold_curve_recall(pipe, X, y, min_spec=0.70, seed=42):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    probs, labs = [], []
    for tr, te in skf.split(X, y):
        m = copy.deepcopy(pipe).fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[te])[:,1]
        probs.extend(p)
        labs.extend(y.iloc[te].values)
    probs = np.asarray(probs); labs = np.asarray(labs)
    grid = np.linspace(0.05, 0.95, 37)
    best_t, best_rec = 0.5, -1
    for t in grid:
        pred = (probs >= t).astype(int)
        rec1  = recall_score(labs, pred, pos_label=1)
        spec0 = recall_score(labs, pred, pos_label=0)
        if spec0 >= min_spec and rec1 > best_rec:
            best_rec = rec1; best_t = t
    print(f"\n[ENet] CV-tuned threshold for {OUTCOME_NAME} recall (spec≥{min_spec:.2f}): "
      f"{best_t:.2f}  recall1={best_rec:.3f}")

    return best_t

def plot_cv_roc_pr(pipe, X, y, fig_dir, plot_suffix, mode_tag):
    """Plot mean CV ROC + PR across folds and save."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    fprs = np.linspace(0, 1, 200)
    tprs = []
    aucs_roc = []

    precs = []
    recs = []
    aucs_pr = []

    for tr, te in skf.split(X, y):
        m = copy.deepcopy(pipe).fit(X.iloc[tr], y.iloc[tr])
        prob = m.predict_proba(X.iloc[te])[:,1]

        fpr, tpr, _ = roc_curve(y.iloc[te], prob)
        tpr_i = np.interp(fprs, fpr, tpr)
        tpr_i[0] = 0
        tprs.append(tpr_i)
        aucs_roc.append(auc(fpr, tpr))

        prec, rec, _ = precision_recall_curve(y.iloc[te], prob)
        # PR curves need monotonic rec grid for interpolation
        rec_grid = np.linspace(0, 1, 200)
        prec_i = np.interp(rec_grid, rec[::-1], prec[::-1])
        precs.append(prec_i)
        recs.append(rec_grid)
        aucs_pr.append(auc(rec, prec))

    # ROC
    mean_tpr = np.mean(tprs, axis=0)
    std_tpr  = np.std(tprs, axis=0)
    mean_auc = np.mean(aucs_roc); std_auc = np.std(aucs_roc)

    plt.figure(figsize=(6,5))
    plt.plot(fprs, mean_tpr, label=f"mean AUC={mean_auc:.3f}±{std_auc:.3f}")
    plt.fill_between(fprs, np.maximum(mean_tpr-std_tpr,0), np.minimum(mean_tpr+std_tpr,1),
                     alpha=0.2, label="±1 SD")
    plt.plot([0,1],[0,1],'k--',alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("CV ROC curve" + plot_suffix)
    plt.legend(loc="lower right")
    plt.tight_layout()
    save_fig(fig_dir, f"CV_ROC_curve_{mode_tag}")
    plt.show()

    # PR
    mean_prec = np.mean(precs, axis=0)
    std_prec  = np.std(precs, axis=0)
    mean_ap   = np.mean(aucs_pr); std_ap = np.std(aucs_pr)

    plt.figure(figsize=(6,5))
    plt.plot(recs[0], mean_prec, label=f"mean AP={mean_ap:.3f}±{std_ap:.3f}")
    plt.fill_between(recs[0], np.maximum(mean_prec-std_prec,0), np.minimum(mean_prec+std_prec,1),
                     alpha=0.2, label="±1 SD")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("CV Precision–Recall curve" + plot_suffix)
    plt.legend(loc="lower left")
    plt.tight_layout()
    save_fig(fig_dir, f"CV_Precision_Recall_curve_{mode_tag}")
    plt.show()


def run_one_mode(MODALITY_MODE):

    # --- Mode-specific run dirs + logs ---
    run_dir, fig_dir = make_run_dirs(MODALITY_MODE)
    text_log = run_dir / "console_log.txt"
    log_fp = open(text_log, "w")

    # Tee stdout
    old_stdout = sys.stdout
    sys.stdout = TeeStdout(old_stdout, log_fp)

    try:
        print("\n" + "="*60)
        print(f"RUNNING MODE: {MODALITY_MODE}")
        print("="*60)

        # ============================================
        # 5) Choose modality + build X,y
        # ============================================
        LABEL_COL = "ATAXIA"   # <-- your binary 0/1 column produced from ataxia_ynnotass
        
        if MODALITY_MODE == "fused":
            merged = pd.merge(df_patient_int, df_patient_jac,
                              on=['PatientID', LABEL_COL], how='inner')
            print(f"Merged patients (both modalities): {len(merged)}")
            y = merged[LABEL_COL].astype(int)
            X = merged.drop(columns=['PatientID', LABEL_COL])
            X = X.drop(columns=["n_scans_int", "n_scans_jac"], errors="ignore")
            PLOT_SUFFIX = " [fused]"
        
        elif MODALITY_MODE == "int":
            merged = df_patient_int.copy()
            print(f"Patients (intensity only): {len(merged)}")
            y = merged[LABEL_COL].astype(int)
            X = merged.drop(columns=['PatientID', LABEL_COL])
            X = X.drop(columns=["n_scans_int"], errors="ignore")
            PLOT_SUFFIX = " [intensity only]"
        
        elif MODALITY_MODE == "jac":
            merged = df_patient_jac.copy()
            print(f"Patients (jacobian only): {len(merged)}")
            y = merged[LABEL_COL].astype(int)
            X = merged.drop(columns=['PatientID', LABEL_COL])
            X = X.drop(columns=["n_scans_jac"], errors="ignore")
            PLOT_SUFFIX = " [jacobian only]"
        
        else:
            raise ValueError("MODALITY_MODE must be one of: 'fused', 'int', 'jac'")
        
        # optional safety: ensure 2 classes exist
        if y.nunique() < 2:
            raise ValueError(f"Need 2 classes for CV, but {LABEL_COL} has: {sorted(y.unique())}")
        
        X = X.apply(lambda col: col.fillna(col.median()), axis=0)


        # ============================================
        # 6) Elastic-Net: class-weight tuning + CV
        # ============================================
        l1_opt, C_opt, pos_w_opt = cv_enet_weight_grid(X, y)

        enet = Pipeline([
            ('imputer', SimpleImputer(strategy="median")),
            ('scaler', StandardScaler(with_mean=True, with_std=True)),
            ('clf', LogisticRegression(
                penalty='elasticnet', solver='saga',
                l1_ratio=l1_opt, C=C_opt,
                class_weight={0:1.0, 1:pos_w_opt},
                max_iter=ENET_MAX_ITER,
                random_state=42))
        ])

        # CV ROC + PR plots (before final fit)
        plot_cv_roc_pr(enet, X, y, fig_dir, PLOT_SUFFIX, MODALITY_MODE)

        # ============================================
        # 6b) Threshold tuning for POSI recall
        # ============================================
        t_star = threshold_curve_recall(enet, X, y)
        enet.fit(X, y)

        # ============================================
        # 7) Elastic-Net feature inspection & plots
        # ============================================
        coef = enet.named_steps['clf'].coef_[0]
        coefs = pd.Series(coef, index=X.columns)
        coefs_abs_sorted = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
        coefs_nonzero = coefs_abs_sorted[coefs_abs_sorted != 0]
        coefs_hr = coefs_nonzero.rename(lambda f: humanize_feature_name(f, unique_labels, lobule_names))

        plt.figure(figsize=(12,8))
        sns.barplot(x=coefs_hr.head(TOP_N_ENET).abs().values,
                    y=coefs_hr.head(TOP_N_ENET).index,
                    palette="mako")
        plt.title("Top Elastic-Net Coefficients (|weight|)" + PLOT_SUFFIX)
        plt.xlabel("|Coefficient|")
        plt.tight_layout()
        save_fig(fig_dir, f"Top_ENet_coefficients_{MODALITY_MODE}")
        plt.show()

        # stats on top-N
        print("\n=== Elastic-Net Mann–Whitney U (same features as ENet top-N) ===")
        enet_top_feats_raw = list(coefs_nonzero.head(TOP_N_ENET).index)
        enet_top_feats_hr  = [humanize_feature_name(f, unique_labels, lobule_names)
                              for f in enet_top_feats_raw]

        for f_raw, f_hr in zip(enet_top_feats_raw, enet_top_feats_hr):
            g0 = X[f_raw][y == 0]
            g1 = X[f_raw][y == 1]
            _, p = mannwhitneyu(g0, g1, alternative="two-sided")
            d = cliffs_delta(g0, g1)
            print(f"{f_hr:60s} p={p:.4g}  Cliff's δ={d:.3f}")

        # ---- Violin plots for top 3 ENet features ----
        print(f"\nShowing violin plots for top {TOPN_ENET_VIOLIN} ENet features...\n")
        top_violin_feats_raw = enet_top_feats_raw[:TOPN_ENET_VIOLIN]
        top_violin_feats_hr  = enet_top_feats_hr[:TOPN_ENET_VIOLIN]

        for f_raw, f_hr in zip(top_violin_feats_raw, top_violin_feats_hr):
            g0 = X[f_raw][y == 0]; g1 = X[f_raw][y == 1]
            _, p = mannwhitneyu(g0, g1, alternative='two-sided')
            plt.figure(figsize=(6,4))
            sns.violinplot(x=y, y=X[f_raw], inner="box", palette="Set2", cut=0)
            plt.title(f"[Elastic-Net] {f_hr} (MWU p = {p:.4f})" + PLOT_SUFFIX)
            plt.xlabel(f"{OUTCOME_NAME} (0 = no, 1 = yes)")
            plt.ylabel(f_hr)
            plt.tight_layout()
            save_fig(fig_dir, f"Violin_{f_raw}_{MODALITY_MODE}")
            plt.show()

        # ============================================
        # 8) MWU + FDR on top-N
        # ============================================
        feats_to_test_enet = enet_top_feats_raw[:TOP_N_ENET]
        raw_p = []; deltas = []
        for f in feats_to_test_enet:
            g0 = X[f][y==0]; g1 = X[f][y==1]
            _, p = mwu_safe(g0, g1)
            d = cliffs_delta(g0, g1)
            raw_p.append(p); deltas.append(d)

        valid_idx = [i for i,p in enumerate(raw_p) if np.isfinite(p)]
        valid_p   = [raw_p[i] for i in valid_idx]
        rej, p_adj, _, _ = multipletests(valid_p, alpha=0.05, method="fdr_bh")

        padj_full = np.full(len(raw_p), np.nan)
        rej_full  = np.full(len(raw_p), False)
        for j,i in enumerate(valid_idx):
            padj_full[i] = p_adj[j]
            rej_full[i]  = rej[j]

        print("\nMann–Whitney with FDR (ENet top-N features):")
        for f, p, qa, keep, d in zip(feats_to_test_enet, raw_p, padj_full, rej_full, deltas):
            print(f"{humanize_feature_name(f, unique_labels, lobule_names):60s} "
                  f"p={p:.4g}  q={qa:.4g}  Cliff's δ={d:.3f}  {'*' if keep else ''}")

        # ============================================
        # 9) Rank-coded VOI export
        # ============================================
        def feature_to_i(feat):
            m = re.match(r"Lobule_(\d+)_", feat)
            if not m: return None
            return int(m.group(1))

        lob_imp = {}
        for feat, w in coefs_nonzero.items():
            i = feature_to_i(feat)
            if i is None:
                continue
            lob_imp[i] = lob_imp.get(i, 0.0) + abs(float(w))

        if len(lob_imp) == 0:
            print("No non-zero coefficients mapped to lobules; skipping VOI export.")
        else:
            imp_df = pd.DataFrame({
                'Lobule': list(lob_imp.keys()),
                'CoefAbsSum': list(lob_imp.values())
            }).sort_values('CoefAbsSum', ascending=False)

            top_k = imp_df.head(TOP_K_VOI).copy()
            top_k['Rank'] = np.arange(1, len(top_k)+1)

            voi_flat = np.zeros((W,), dtype=np.uint8)
            for _, row in top_k.iterrows():
                lob = int(row['Lobule'])
                atlas_id = unique_labels[lob]
                rank = int(row['Rank'])
                voi_flat[idxdict[atlas_id]] = rank

            voi_mask = voi_flat.reshape(target_shape)
            voi_img = nib.Nifti1Image(voi_mask, atlas_img.affine, atlas_img.header)
            voi_img.set_data_dtype(np.uint8)

            voi_path = os.path.join(voi_dir, f"top{TOP_K_VOI}_vois_{MODALITY_MODE}.nii.gz")
            nib.save(voi_img, voi_path)
            legend_path = os.path.join(voi_dir, f"top{TOP_K_VOI}_legend_{MODALITY_MODE}.csv")
            top_k[['Rank','Lobule','CoefAbsSum']].to_csv(legend_path, index=False)

            print(f"\nSaved VOI NIfTI to: {voi_path}")
            print(f"Saved VOI legend CSV to: {legend_path}")

        # ============================================
        # 10) Final descriptive report
        # ============================================
        print("\n=== FINAL REPORT ===")
        print(f"Patients used: {len(merged)}")
        print(f"Non-zero features (ENet): {len(coefs_nonzero)}")

        proba_all = enet.predict_proba(X)[:,1]
        yhat_all = (proba_all >= t_star).astype(int)

        print("\nClassification report (ENet fit on all data, tuned threshold — descriptive only):")
        print(classification_report(y, yhat_all, digits=3))
        print("Confusion matrix (all data, ENet fit, tuned threshold):\n",
              confusion_matrix(y, yhat_all))

        # ============================================
        # 11) Build single PDF report
        # ============================================
        CAPTIONS = {
            f"CV_ROC_curve_{MODALITY_MODE}":
                "Cross-validated ROC curve. Mean across folds with SD band.",
            f"CV_Precision_Recall_curve_{MODALITY_MODE}":
                "Cross-validated precision–recall curve. Mean across folds with SD band.",
            f"Top_ENet_coefficients_{MODALITY_MODE}":
                "Top ENet coefficients by absolute weight, showing strongest separators.",
        }
        build_single_pdf(run_dir, text_log, fig_dir, captions=CAPTIONS)

    finally:
        sys.stdout = old_stdout
        log_fp.close()
        print(f"[DONE] mode={MODALITY_MODE} | outputs in {run_dir}")


# ============================================
# RUN ALL THREE MODES
# ============================================
for mode in MODES_TO_RUN:
    run_one_mode(mode)
