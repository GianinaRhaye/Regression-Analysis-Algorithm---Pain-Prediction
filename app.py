
import os, json, math
import numpy as np
import pandas as pd
from joblib import load
import altair as alt
import streamlit as st

# ----------------------------- Config -----------------------------
st.set_page_config(page_title="SCD Pain Prediction — Prototype", layout="wide")
st.title("Sickle Cell Pain Prediction — Prototype")
st.caption("Research demonstration only — not for clinical use.")

# --- Robust paths: try app/ first, then the parent folder (project root) ---
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[-1]

MOD_DIR = first_existing(os.path.join(BASE_DIR, "models"),  os.path.join(PARENT_DIR, "models"))
OUT_DIR = first_existing(os.path.join(BASE_DIR, "outputs"), os.path.join(PARENT_DIR, "outputs"))
TAB_DIR = os.path.join(OUT_DIR, "tables")
FIG_DIR = os.path.join(OUT_DIR, "figures")

PIPE_PATH    = os.path.join(MOD_DIR, "pipeline.joblib")
META_PATH    = os.path.join(MOD_DIR, "metadata.json")
CURATED_PATH = os.path.join(OUT_DIR, "curated.csv")
HOLDOUT_PATH = os.path.join(OUT_DIR, "holdout_predictions.csv")
CAL_PATH     = os.path.join(TAB_DIR, "calibration_bins.csv")

# ----------------------------- Helpers -----------------------------
@st.cache_resource
def load_pipeline(path: str):
    return load(path)

@st.cache_data
def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_csv(path: str):
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def compute_rmse(hold_df: pd.DataFrame) -> float:
    if hold_df is None or not {"y_true","y_pred"}.issubset(hold_df.columns):
        return float("nan")
    return float(np.sqrt(np.mean((hold_df["y_true"] - hold_df["y_pred"])**2)))

def predict_with_pi(pipe, X_new: pd.DataFrame, hold_df: pd.DataFrame):
    y_hat = float(pipe.predict(X_new)[0])
    rmse = compute_rmse(hold_df)
    if np.isnan(rmse) or rmse <= 0:
        rmse = 2.0  # conservative fallback
    lo, hi = y_hat - 1.96*rmse, y_hat + 1.96*rmse
    return y_hat, lo, hi, rmse

def pdp_1d(pipe, X_ref: pd.DataFrame, feature: str, n_points: int = 60) -> pd.DataFrame:
    s = X_ref[feature].dropna()
    if s.empty:
        return pd.DataFrame(columns=[feature, "prediction"])
    lo, hi = np.percentile(s, [5, 95])
    grid = np.linspace(lo, hi, n_points)
    X_base = X_ref.median(numeric_only=True).to_dict()
    X_grid = pd.DataFrame([{**X_base, feature: v} for v in grid], columns=X_ref.columns)
    preds = pipe.predict(X_grid)
    return pd.DataFrame({feature: grid, "prediction": preds})

# ----------------------------- Load artefacts -----------------------------
if not (os.path.exists(PIPE_PATH) and os.path.exists(META_PATH)):
    st.error("Trained artefacts not found.\n"
             f"Checked:\n  {PIPE_PATH}\n  {META_PATH}\n"
             "Please run the notebook to save the pipeline first.")
    st.stop()

pipe = load_pipeline(PIPE_PATH)
META = load_json(META_PATH)
predictors = META.get("predictors", ["pulse","resp","spo2"])

df_curated = load_csv(CURATED_PATH)
hold       = load_csv(HOLDOUT_PATH)
cal        = load_csv(CAL_PATH)

# Defaults/bounds from curated data
defaults = {"pulse": 80.0, "resp": 18.0, "spo2": 97.0}
bounds   = {"pulse": (40.0, 140.0), "resp": (8.0, 30.0), "spo2": (85.0, 100.0)}
if df_curated is not None:
    for k in list(defaults.keys()):
        if k in df_curated.columns:
            med = float(df_curated[k].dropna().median())
            if np.isfinite(med): defaults[k] = med
            s = df_curated[k].dropna()
            if len(s) > 10:
                lo, hi = np.percentile(s, [1, 99])
                if hi > lo: bounds[k] = (float(lo), float(hi))

# ----------------------------- Inputs -----------------------------
st.subheader("Input")

labels = {
    "pulse": "Pulse (bpm)",
    "resp":  "Respiration (breaths/min)",
    "spo2":  "SpO₂ (%)",
}

cols = st.columns(len(predictors))
inputs = {}

for i, feat in enumerate(predictors):
    step = 1.0 if feat == "pulse" else 0.1
    val = cols[i].number_input(
        labels.get(feat, feat),
        value=float(defaults.get(feat, 0.0)),
        step=step,
        format="%.2f"  # no min/max -> no hard thresholds
    )
    # Optional soft hint (no restriction)
    if feat in bounds:
        lo, hi = bounds[feat]
        cols[i].markdown(
            f"<span style='font-size:0.85rem;color:#7a7a7a;'>Typical: {lo:.0f}–{hi:.0f}</span>",
            unsafe_allow_html=True
        )
    inputs[feat] = val

# Define the button (this is what was missing)
go = st.button("Predict", type="primary")

# ----------------------------- Output -----------------------------
if go:
    X_new = pd.DataFrame({k: [inputs[k]] for k in predictors})
    y_hat, lo, hi, rmse = predict_with_pi(pipe, X_new, hold)

    k1, k2, k3 = st.columns(3)
    k1.metric("Predicted pain (0–10)", f"{y_hat:.2f}")
    k2.metric("95% PI lower", f"{lo:.2f}")
    k3.metric("95% PI upper", f"{hi:.2f}")

    # Simple interactive bar within 0–10
    import altair as alt
    ch = alt.Chart(pd.DataFrame({"label":["Predicted"], "value":[y_hat]})).mark_bar().encode(
        x=alt.X("value:Q", title="Pain (0–10)", scale=alt.Scale(domain=[0,10])),
        y=alt.Y("label:N", title=None),
        tooltip=[alt.Tooltip("value:Q", title="Predicted pain", format=".2f")]
    ).properties(height=70)
    st.altair_chart(ch, use_container_width=True)


# ----------------------------- Evaluation visuals -----------------------------
st.subheader("Evaluation (held-out artefacts)")

if hold is not None and {"y_true","y_pred"}.issubset(hold.columns):
    dfh = hold.copy()
    dfh["residual"] = dfh["y_true"] - dfh["y_pred"]

    lims = [float(min(dfh["y_true"].min(), dfh["y_pred"].min())),
            float(max(dfh["y_true"].max(), dfh["y_pred"].max()))]
    scatter = alt.Chart(dfh).mark_circle(size=60, opacity=0.6).encode(
        x=alt.X("y_true:Q", title="Actual pain (0–10)", scale=alt.Scale(domain=lims)),
        y=alt.Y("y_pred:Q", title="Predicted pain (0–10)", scale=alt.Scale(domain=lims)),
        tooltip=[alt.Tooltip("y_true:Q", title="Actual", format=".2f"),
                 alt.Tooltip("y_pred:Q", title="Predicted", format=".2f"),
                 alt.Tooltip("residual:Q", title="Residual", format=".2f")]
    )
    diag = alt.Chart(pd.DataFrame({"x":[lims[0],lims[1]], "y":[lims[0],lims[1]]})).mark_line().encode(x="x", y="y")
    st.altair_chart((scatter + diag).properties(title="Predicted vs Actual (Hold-out)"), use_container_width=True)

    rv = alt.Chart(dfh).mark_circle(size=60, opacity=0.6).encode(
        x=alt.X("y_pred:Q", title="Predicted pain (0–10)"),
        y=alt.Y("residual:Q", title="Residual (Actual − Predicted)"),
        tooltip=["y_pred:Q","residual:Q"]
    )
    zero = alt.Chart(pd.DataFrame({"y":[0]})).mark_rule(strokeDash=[4,4]).encode(y="y:Q")
    st.altair_chart((rv + zero).properties(title="Residuals vs Predicted (Hold-out)"),
                    use_container_width=True)

# Calibration (if available)
cal = load_csv(CAL_PATH)
if cal is not None and {"mean_pred","mean_obs"}.issubset(cal.columns):
    cal_disp = cal.copy()
    if "yerr" not in cal_disp.columns:
        cal_disp["yerr"] = 0.0
    eb = alt.Chart(cal_disp).mark_errorbar().encode(
        x=alt.X("mean_pred:Q", title="Mean predicted (per bin)"),
        y=alt.Y("mean_obs:Q", title="Mean observed (per bin)"),
        yError=alt.YError("yerr:Q"),
        tooltip=[alt.Tooltip("mean_pred:Q", format=".2f"),
                 alt.Tooltip("mean_obs:Q", format=".2f"),
                 alt.Tooltip("n:Q", title="Bin N")]
    )
    perfect = alt.Chart(pd.DataFrame({"x":[cal_disp["mean_pred"].min(), cal_disp["mean_pred"].max()]}))\
               .transform_calculate(y="datum.x").mark_line(strokeDash=[4,4]).encode(x="x:Q", y="y:Q")
    st.altair_chart((eb + perfect).properties(title="Calibration (bin-level)"),
                    use_container_width=True)

# Partial Dependence (computed on curated data)
if df_curated is not None:
    X_ref = df_curated[[c for c in predictors if c in df_curated.columns]].dropna()
    st.subheader("Partial Dependence (1D)")
    for feat in predictors:
        try:
            pdp_df = pdp_1d(pipe, X_ref, feat)
            if not pdp_df.empty:
                label = {"pulse":"Pulse (bpm)","resp":"Respiration (breaths/min)","spo2":"SpO₂ (%)"}.get(feat, feat)
                ch = alt.Chart(pdp_df).mark_line().encode(
                    x=alt.X(f"{feat}:Q", title=label),
                    y=alt.Y("prediction:Q", title="Predicted pain (0–10)"),
                    tooltip=[alt.Tooltip(feat, format=".2f"),
                             alt.Tooltip("prediction:Q", title="Predicted pain", format=".2f")]
                ).properties(title=f"{label} → Predicted pain")
                st.altair_chart(ch, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not compute PDP for {feat}: {e}")

# ----------------------------- Batch scoring -----------------------------
st.subheader("Batch Scoring")
st.write("Upload a CSV with columns: " + ", ".join(predictors))
up = st.file_uploader("CSV file", type=["csv"])

if up is not None:
    try:
        new_df = pd.read_csv(up)
        missing = [c for c in predictors if c not in new_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            preds = pipe.predict(new_df[predictors])
            out = new_df.copy()
            out["predicted_pain"] = preds
            rmse = compute_rmse(hold)
            if not np.isnan(rmse) and rmse > 0:
                out["pi_low"]  = out["predicted_pain"] - 1.96*rmse
                out["pi_high"] = out["predicted_pain"] + 1.96*rmse
            st.dataframe(out.head(50))
            st.download_button("Download predictions CSV",
                               data=out.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv",
                               mime="text/csv")
    except Exception as e:
        st.error(f"Could not score the file: {e}")

st.markdown("---")
st.caption("© Research prototype (non-clinical).")
