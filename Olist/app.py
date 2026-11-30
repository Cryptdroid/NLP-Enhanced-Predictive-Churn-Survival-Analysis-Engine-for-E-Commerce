import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import shap
from textblob import TextBlob
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.metrics import (roc_auc_score, recall_score, precision_score,
                             balanced_accuracy_score, confusion_matrix)

FEATURES = ['Recency_Days', 'Frequency', 'Monetary_Value', 'Sentiment_Score']
REQUIRED = ['Customer_ID', 'Recency_Days', 'Frequency', 'Monetary_Value',
            'Tenure_Months', 'Review_Text', 'Churn']

# ------------------------------------------------------------------ 1. PAGE
st.set_page_config(page_title="Churn Prediction Engine", layout="wide")
st.title("📊 NLP-Enhanced Predictive Churn & Survival Engine")
st.markdown(
    "Multi-modal ML pipeline: **RFM engineering**, **NLP sentiment fusion**, "
    "**SMOTE** (train-only), **Random Forest**, **SHAP** and **Kaplan-Meier survival analysis**."
)


# ------------------------------------------------------------------ 2. DATA
@st.cache_data
def generate_fallback_data(n=2000):
    """Synthetic demo data. Churn depends on the features + noise (no leakage)."""
    rng = np.random.default_rng(42)
    reviews = {
        "neg": ["Terrible service, very late.", "Horrible, my item was broken.",
                "Customer support was completely useless."],
        "neu": ["Average experience, nothing special."],
        "pos": ["Amazing quality, highly recommend!", "Loved it! Will buy again."],
    }
    rec = rng.integers(1, 365, n)
    freq = rng.integers(1, 30, n)
    mon = np.round(rng.uniform(10, 3000, n), 2)
    kind = rng.choice(["neg", "neu", "pos"], n, p=[0.3, 0.2, 0.5])
    text = [rng.choice(reviews[k]) for k in kind]
    sent_eff = np.array([{"neg": 1.0, "neu": 0.0, "pos": -1.0}[k] for k in kind])
    logit = -1.2 + 0.012 * (rec - 180) - 0.08 * freq + 0.8 * sent_eff
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({
        'Customer_ID': [f"CUST-{1000 + i}" for i in range(n)],
        'Recency_Days': rec, 'Frequency': freq, 'Monetary_Value': mon,
        'Tenure_Months': rng.integers(1, 24, n),
        'Review_Text': text, 'Churn': churn})


st.sidebar.header("1. Data Ingestion")
uploaded = st.sidebar.file_uploader("Upload customer CSV (optional)", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        st.error(f"Uploaded CSV is missing columns: {missing}")
        st.stop()
    st.sidebar.success(f"Loaded {len(df):,} rows")
else:
    df = generate_fallback_data()
    st.sidebar.info("Using built-in synthetic demo dataset.")
    st.warning("Showing SYNTHETIC demo data, not Olist results. Upload olist_ready.csv in the sidebar for the real analysis.")

# NLP sentiment fusion (TextBlob polarity in [-1, +1])
df['Sentiment_Score'] = df['Review_Text'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)


# ------------------------------------------------------------------ 3. MODEL
@st.cache_resource
def train_pipeline(data):
    X, y = data[FEATURES], data['Churn']

    def make_pipe():
        # SMOTE lives INSIDE the pipeline -> only applied to training folds
        return ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('rf', RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=30,
                                          random_state=42, n_jobs=-1)),
        ])

    # (a) hold-out evaluation on untouched, un-resampled data
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    pipe = make_pipe().fit(X_tr, y_tr)
    p_te = pipe.predict_proba(X_te)[:, 1]
    pred = (p_te >= 0.5).astype(int)
    metrics = {
        'AUC': roc_auc_score(y_te, p_te),
        'Recall': recall_score(y_te, pred, zero_division=0),
        'Precision': precision_score(y_te, pred, zero_division=0),
        'BalAcc': balanced_accuracy_score(y_te, pred),
        'CM': confusion_matrix(y_te, pred),
    }

    # (b) out-of-fold probabilities for every customer (no in-sample inflation)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(make_pipe(), X, y, cv=cv, method='predict_proba')[:, 1]

    metrics['CV_AUC'] = roc_auc_score(y, oof)   # uses ALL customers -> far more stable than the 25% hold-out

    # class balance before / after SMOTE (for the presentation)
    n_before = y_tr.value_counts().to_dict()
    n_after = pd.Series(
        SMOTE(random_state=42).fit_resample(X_tr, y_tr)[1]).value_counts().to_dict()
    return pipe, X_te, oof, metrics, n_before, n_after


try:
    pipe, X_te, oof, metrics, n_before, n_after = train_pipeline(df)
except ValueError as e:
    st.error(f"Model training failed (usually too few minority-class rows): {e}")
    st.stop()

model = pipe.named_steps['rf']
df['Risk_Score_%'] = np.round(oof * 100, 1)

# ------------------------------------------------------------------ 4. SIDEBAR
st.sidebar.divider()
st.sidebar.header("2. Model Performance (hold-out 25%)")
m1, m2 = st.sidebar.columns(2)
m1.metric("ROC-AUC", f"{metrics['AUC']:.2f}")
m2.metric("Recall", f"{metrics['Recall']:.2f}")
m3, m4 = st.sidebar.columns(2)
m3.metric("Precision", f"{metrics['Precision']:.2f}")
m4.metric("Balanced Acc.", f"{metrics['BalAcc']:.2f}")
st.sidebar.metric("Cross-validated AUC (all customers)", f"{metrics['CV_AUC']:.2f}")
n_minority = int((df['Churn'] == 0).sum())
if metrics['CV_AUC'] < 0.60:
    st.sidebar.warning(f"Weak signal: only {n_minority} retained customers in the data. "
                       "Treat risk scores as indicative, not precise.")

st.sidebar.divider()
st.sidebar.header("3. Risk Threshold")
top_pct = st.sidebar.slider("High-risk = top X% of customers", 1, 50, 10)
df['Risk_Rank'] = df['Risk_Score_%'].rank(method='first', ascending=False)
n_flag = max(1, int(len(df) * top_pct / 100))
is_high = df['Risk_Rank'] <= n_flag

st.sidebar.divider()
st.sidebar.header("4. Live Churn Simulator")
rec_max = int(max(365, df['Recency_Days'].max()))
freq_max = int(max(5, df['Frequency'].max()))
mon_max = int(max(500, df['Monetary_Value'].quantile(0.99)))
sim_recency = st.sidebar.slider("Days since last purchase", 1, rec_max, min(180, rec_max))
sim_freq = st.sidebar.slider("Total orders (frequency)", 1, freq_max, 1)
sim_monetary = st.sidebar.slider("Total spend", 10, mon_max, min(150, mon_max))
sim_review = st.sidebar.text_input("Latest customer review",
                                   "Item arrived broken and support ignored me.")
sim_sent = TextBlob(sim_review).sentiment.polarity
sim_X = pd.DataFrame([[sim_recency, sim_freq, sim_monetary, sim_sent]], columns=FEATURES)
sim_prob = pipe.predict_proba(sim_X)[0][1] * 100
st.sidebar.metric("Risk score", f"{sim_prob:.1f}%", delta=f"Sentiment: {sim_sent:.2f}")
sim_pct = (df['Risk_Score_%'] < sim_prob).mean() * 100
st.sidebar.caption(f"Riskier than {sim_pct:.0f}% of customers in the data")
if sim_pct >= 100 - top_pct:
    st.sidebar.error("⚠️ High risk: trigger retention offer")
else:
    st.sidebar.success("✅ Not in the high-risk group")

# ------------------------------------------------------------------ 5. KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers", f"{len(df):,}")
c2.metric("Baseline churn rate", f"{df['Churn'].mean() * 100:.1f}%")
c3.metric("Avg. recency", f"{df['Recency_Days'].mean():.0f} days")
c4.metric(f"High-risk accounts (top {top_pct}%)", f"{is_high.sum():,}")
st.caption("Risk score is a ranking score from out-of-fold predictions. SMOTE shifts its scale, so it is not a calibrated probability: "
           "compare it with the baseline churn rate and use it to rank customers, not to quote a percentage.")

with st.expander("Class balance & SMOTE (training set only)"):
    st.write(f"Before SMOTE: {n_before}  →  After SMOTE: {n_after}")
    st.write("Hold-out confusion matrix (rows = actual 0/1, cols = predicted 0/1):")
    st.dataframe(pd.DataFrame(metrics['CM'], index=['actual 0', 'actual 1'],
                              columns=['pred 0', 'pred 1']))

st.divider()

# ------------------------------------------------------------------ 6. 3D RFM
st.subheader("1. 3D RFM & Sentiment Customer Segmentation")
plot_df = df.sample(min(3000, len(df)), random_state=1)
fig = px.scatter_3d(plot_df, x='Recency_Days', y='Frequency', z='Monetary_Value',
                    color='Risk_Score_%', opacity=0.75,
                    color_continuous_scale='RdYlGn_r',
                    hover_data=['Sentiment_Score', 'Review_Text'])
st.plotly_chart(fig)

# ------------------------------------------------------------------ 7. SHAP + KM
left, right = st.columns(2)

with left:
    st.subheader("2. Interpretability (SHAP)")
    X_shap = X_te.sample(min(300, len(X_te)), random_state=1)
    sv = shap.TreeExplainer(model).shap_values(X_shap)
    if isinstance(sv, list):
        sv = sv[1]
    elif getattr(sv, 'ndim', 2) == 3:
        sv = sv[:, :, 1]
    plt.figure(figsize=(6, 4))
    shap.summary_plot(sv, X_shap, plot_type="bar", show=False)
    st.pyplot(plt.gcf())
    plt.close('all')
    st.caption("Mean |SHAP| = average push each feature gives to the model's churn score. "
               "It explains the model, not the real world: check the cross-validated AUC before reading much into it.")

with right:
    st.subheader("3. Survival Analysis (Kaplan-Meier)")
    # Preferred: time-to-repurchase with proper censoring (columns made by the notebook)
    if {'Survival_Months', 'Repurchased'} <= set(df.columns):
        dur_col, ev_col = 'Survival_Months', 'Repurchased'
        cap = "Duration = months from first order until the customer orders again; customers who never came back are censored."
        ylab = "P(customer has NOT repurchased yet)"
    else:
        dur_col, ev_col = 'Tenure_Months', 'Churn'
        cap = "Duration = tenure in months; event = churn."
        ylab = "Retention probability"
    fig_km, ax = plt.subplots(figsize=(6, 4))
    kmf = KaplanMeierFitter()
    neg = df['Sentiment_Score'] < 0
    for mask, label, color in [(neg, "Negative sentiment", "crimson"),
                               (~neg, "Neutral/positive sentiment", "seagreen")]:
        if mask.sum() > 0:
            kmf.fit(df.loc[mask, dur_col], df.loc[mask, ev_col], label=label)
            kmf.plot_survival_function(ax=ax, color=color)
    ax.set_xlabel("Months since first order")
    ax.set_ylabel(ylab)
    ax.grid(alpha=0.3)
    if neg.sum() > 0 and (~neg).sum() > 0:
        p_lr = logrank_test(df.loc[neg, dur_col], df.loc[~neg, dur_col],
                            df.loc[neg, ev_col], df.loc[~neg, ev_col]).p_value
        cap += f" Log-rank p = {p_lr:.3f} ({'significant' if p_lr < 0.05 else 'not significant'} at 0.05)."
    st.pyplot(fig_km)
    plt.close('all')
    st.caption(cap)

# ------------------------------------------------------------------ 8. EXPORT
st.divider()
st.subheader("4. High-Risk Action List")
high = df[is_high].sort_values('Risk_Score_%', ascending=False)
cols = ['Customer_ID', 'Recency_Days', 'Frequency', 'Monetary_Value',
        'Sentiment_Score', 'Risk_Score_%']
st.dataframe(high[cols].head(10))
st.download_button("Download high-risk customers (CSV)", high.to_csv(index=False),
                   "high_risk_customers.csv", "text/csv")
