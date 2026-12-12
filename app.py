import warnings
warnings.filterwarnings("ignore")

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score, ConfusionMatrixDisplay
)

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Airline Passenger Satisfaction Dashboard",
    page_icon="✈️",
    layout="wide"
)

sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 120, "axes.titlesize": 12, "axes.labelsize": 10})

RAW_PATH = "airline_passenger_satisfaction.csv"

SERVICE_COLS = [
    "Departure and Arrival Time Convenience", "Ease of Online Booking",
    "Check-in Service", "Online Boarding", "Gate Location",
    "On-board Service", "Seat Comfort", "Leg Room Service",
    "Cleanliness", "Food and Drink", "In-flight Service",
    "In-flight Wifi Service", "In-flight Entertainment", "Baggage Handling"
]


# ── Load & Clean Data (Cached for Speed) ──────────────────────────────────────
@st.cache_data
def load_and_clean_data(path):
    df_raw = pd.read_csv(path)
    df = df_raw.copy()

    # 1. Drop duplicates
    df.drop_duplicates(inplace=True)

    # 2. Vectorized imputation: fill missing Arrival Delay with Departure Delay, then median
    arrival_median = df["Arrival Delay"].median()
    df["Arrival Delay"] = df["Arrival Delay"].fillna(df["Departure Delay"]).fillna(arrival_median)

    # 3. Drop ID column if present
    if "ID" in df.columns:
        df.drop(columns=["ID"], inplace=True)

    # 4. Binary target encoding
    df["Satisfaction_Binary"] = (df["Satisfaction"] == "Satisfied").astype(int)

    # 5. Age Group feature
    bins = [0, 17, 29, 44, 59, 100]
    labels = ["Under 18", "18–29", "30–44", "45–59", "60+"]
    df["Age Group"] = pd.cut(df["Age"], bins=bins, labels=labels)

    return df_raw, df


# ── Helper Function for Stacked Segment Bars ──────────────────────────────────
def stacked_sat_bar(data, col, ax, title):
    ct = pd.crosstab(data[col], data["Satisfaction"], normalize="index") * 100
    ct = ct.reindex(columns=["Satisfied", "Neutral or Dissatisfied"], fill_value=0)
    ct.plot(
        kind="bar", stacked=True, ax=ax,
        color=["#d62728", "#222222"], edgecolor="white", linewidth=0.5
    )
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="lower right", fontsize=8)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    for bar in ax.patches:
        h = bar.get_height()
        if h > 5:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_y() + h / 2,
                f"{h:.0f}%", ha="center", va="center", fontsize=8, color="white"
            )


# ── Check File Existence ──────────────────────────────────────────────────────
if not os.path.exists(RAW_PATH):
    st.error(
        f"Could not find `{RAW_PATH}` in the current directory (`{os.getcwd()}`). "
        "Please place `app.py` inside `D:\\udemy\\project\\airline\\` alongside your CSV file."
    )
    st.stop()

df_raw, df = load_and_clean_data(RAW_PATH)

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("✈️ Airline Passenger Satisfaction Analysis Dashboard")
st.markdown("Interactive exploratory analysis and satisfaction modeling dashboard converted from `airlinecode.ipynb`.")

# ── Sidebar Filters ───────────────────────────────────────────────────────────
st.sidebar.header("🔎 Filter Passengers")

gender_filter = st.sidebar.multiselect(
    "Gender", options=df["Gender"].unique().tolist(), default=df["Gender"].unique().tolist()
)
cust_filter = st.sidebar.multiselect(
    "Customer Type", options=df["Customer Type"].unique().tolist(), default=df["Customer Type"].unique().tolist()
)
travel_filter = st.sidebar.multiselect(
    "Type of Travel", options=df["Type of Travel"].unique().tolist(), default=df["Type of Travel"].unique().tolist()
)
class_filter = st.sidebar.multiselect(
    "Travel Class", options=df["Class"].unique().tolist(), default=df["Class"].unique().tolist()
)
age_range = st.sidebar.slider(
    "Age Range", int(df["Age"].min()), int(df["Age"].max()), (int(df["Age"].min()), int(df["Age"].max()))
)
dist_range = st.sidebar.slider(
    "Flight Distance (miles)",
    int(df["Flight Distance"].min()),
    int(df["Flight Distance"].max()),
    (int(df["Flight Distance"].min()), int(df["Flight Distance"].max()))
)

filtered_df = df[
    (df["Gender"].isin(gender_filter)) &
    (df["Customer Type"].isin(cust_filter)) &
    (df["Type of Travel"].isin(travel_filter)) &
    (df["Class"].isin(class_filter)) &
    (df["Age"].between(age_range[0], age_range[1])) &
    (df["Flight Distance"].between(dist_range[0], dist_range[1]))
]

if filtered_df.empty:
    st.warning("No records match your current filter selection. Please adjust the sidebar filters.")
    st.stop()

# ── Top KPI Row ───────────────────────────────────────────────────────────────
sat_rate = filtered_df["Satisfaction_Binary"].mean() * 100
dissat_rate = 100 - sat_rate

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Passengers", f"{len(filtered_df):,}")
k2.metric("Satisfied", f"{sat_rate:.1f}%")
k3.metric("Neutral / Dissatisfied", f"{dissat_rate:.1f}%")
k4.metric("Avg Flight Distance", f"{filtered_df['Flight Distance'].mean():,.0f} mi")
k5.metric("Avg Departure Delay", f"{filtered_df['Departure Delay'].mean():.1f} min")

st.markdown("---")

# ── Dashboard Tabs ────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview",
    "👥 Segments",
    "🎂 Age & Delays",
    "⭐ Service Ratings",
    "📋 Data & Dictionary",
    "🤖 ML Model"
])

# ── TAB 1: Target Distribution ────────────────────────────────────────────────
with tab1:
    st.subheader("Target Variable Distribution")
    order = ["Neutral or Dissatisfied", "Satisfied"]
    colors = ["#d62728", "#222222"]
    counts = filtered_df["Satisfaction"].value_counts().reindex(order, fill_value=0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].bar(order, counts.values, color=colors, edgecolor="white", linewidth=0.5)
    axes[0].set_title("Passenger Satisfaction Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Passengers")
    axes[0].set_xlabel("Satisfaction Level")
    max_val = max(counts.values) if max(counts.values) > 0 else 1
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + max_val * 0.015, f"{v:,}", ha="center", fontsize=10)
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    wedges, texts, autotexts = axes[1].pie(
        counts.values, labels=order, autopct="%1.1f%%",
        colors=colors, startangle=90,
        wedgeprops={"linewidth": 1.5, "edgecolor": "white"}
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")
    axes[1].set_title("Satisfaction Share", fontweight="bold")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Preview Filtered Dataset (First 100 Rows)"):
        st.dataframe(filtered_df.head(100), use_container_width=True)
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Filtered CSV", csv_data, "filtered_airline_data.csv", "text/csv")

# ── TAB 2: Passenger Segments ─────────────────────────────────────────────────
with tab2:
    st.subheader("Satisfaction by Passenger Segments")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    stacked_sat_bar(filtered_df, "Customer Type", axes[0], "By Customer Type")
    stacked_sat_bar(filtered_df, "Type of Travel", axes[1], "By Type of Travel")
    stacked_sat_bar(filtered_df, "Class", axes[2], "By Travel Class")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Satisfaction Breakdown by Gender")
    gender_ct = pd.crosstab(filtered_df["Gender"], filtered_df["Satisfaction"], normalize="index") * 100
    st.dataframe(gender_ct.round(2), use_container_width=True)

# ── TAB 3: Age & Operational Delays ───────────────────────────────────────────
with tab3:
    st.subheader("Satisfaction by Age Group & Age Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    stacked_sat_bar(filtered_df, "Age Group", axes[0], "Satisfaction by Age Group")

    filtered_df.boxplot(
        column="Age", by="Satisfaction", ax=axes[1],
        boxprops=dict(color="#4c9ed9"),
        medianprops=dict(color="#e07b54", linewidth=2),
        whiskerprops=dict(color="#4c9ed9"),
        capprops=dict(color="#4c9ed9")
    )
    axes[1].set_title("Age Distribution by Satisfaction", fontweight="bold")
    axes[1].set_xlabel("Satisfaction Level")
    axes[1].set_ylabel("Age (years)")
    plt.suptitle("")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Median Age by Satisfaction Group**")
        st.dataframe(filtered_df.groupby("Satisfaction")["Age"].median().rename("Median Age").to_frame())
    with c2:
        st.markdown("**Operational Metrics (Mean) by Satisfaction**")
        op_summary = filtered_df.groupby("Satisfaction")[["Flight Distance", "Departure Delay", "Arrival Delay"]].mean().round(2)
        st.dataframe(op_summary, use_container_width=True)

# ── TAB 4: Service Ratings ────────────────────────────────────────────────────
with tab4:
    st.subheader("Mean Service Rating Difference (Satisfied − Neutral/Dissatisfied)")

    unique_classes = filtered_df["Satisfaction"].unique()
    if "Satisfied" in unique_classes and "Neutral or Dissatisfied" in unique_classes:
        mean_ratings = filtered_df.groupby("Satisfaction")[SERVICE_COLS].mean()
        diff = (mean_ratings.loc["Satisfied"] - mean_ratings.loc["Neutral or Dissatisfied"]).sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(11, 5.5))
        colours = ["#d62728" if v >= 0 else "#222222" for v in diff.values]
        ax.barh(diff.index, diff.values, color=colours, edgecolor="white")
        ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.set_title("Mean Rating Difference: Satisfied minus Neutral/Dissatisfied", fontweight="bold")
        ax.set_xlabel("Mean Rating Difference")
        ax.tick_params(axis="y", labelsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("**Top 5 Service Dimensions Where Satisfied Passengers Rate Higher**")
        st.dataframe(diff.sort_values(ascending=False).head(5).round(3).rename("Rating Diff").to_frame())
    else:
        st.info("Both satisfaction groups must be present in the filtered data to compute rating differences.")

    st.subheader("Correlation Heatmap (Service Ratings & Target)")
    corr_cols = SERVICE_COLS + ["Satisfaction_Binary"]
    corr_matrix = filtered_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ── TAB 5: Data Overview & Dictionary ─────────────────────────────────────────
with tab5:
    st.subheader("Raw Dataset Quality Check")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Raw Rows", f"{df_raw.shape[0]:,}")
    col_b.metric("Raw Columns", f"{df_raw.shape[1]}")
    col_c.metric("Duplicate Rows", f"{df_raw.duplicated().sum():,}")

    st.markdown("**Missing Values in Raw Data**")
    missing = df_raw.isnull().sum()
    missing_df = pd.DataFrame({
        "Missing Count": missing,
        "Missing %": (missing / len(df_raw) * 100).round(3)
    })
    missing_df = missing_df[missing_df["Missing Count"] > 0]
    if missing_df.empty:
        st.write("No missing values.")
    else:
        st.dataframe(missing_df)

    st.markdown("**Zero-Rating Counts (`0` = Not Applicable)**")
    zero_df = pd.DataFrame([
        {"Service Column": c, "Zero Count": int((df_raw[c] == 0).sum()), "Zero %": round((df_raw[c] == 0).mean() * 100, 2)}
        for c in SERVICE_COLS if (df_raw[c] == 0).sum() > 0
    ])
    st.dataframe(zero_df, use_container_width=True)

    st.markdown("**Numerical Summary**")
    num_summary = df.describe().T
    num_summary["range"] = num_summary["max"] - num_summary["min"]
    st.dataframe(num_summary[["count", "mean", "std", "min", "25%", "50%", "75%", "max", "range"]].round(2), use_container_width=True)

# ── TAB 6: Machine Learning Model ─────────────────────────────────────────────
with tab6:
    st.subheader("Train & Evaluate Satisfaction Classifier")
    st.caption("Uses the Scikit-learn pipeline from your notebook on the cleaned dataset.")

    model_choice = st.selectbox("Select Model", ["Logistic Regression", "Random Forest"])
    sample_size = st.slider("Training Sample Size (for faster execution)", 5000, len(df), min(30000, len(df)), step=5000)

    if st.button("🚀 Train Model"):
        with st.spinner(f"Training {model_choice}..."):
            model_df = df.sample(n=sample_size, random_state=42)
            cat_features = ["Gender", "Customer Type", "Type of Travel", "Class"]
            num_features = ["Age", "Flight Distance", "Departure Delay", "Arrival Delay"] + SERVICE_COLS

            X = model_df[cat_features + num_features]
            y = model_df["Satisfaction_Binary"]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

            preprocessor = ColumnTransformer([
                ("num", StandardScaler(), num_features),
                ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_features)
            ])

            clf = (
                LogisticRegression(max_iter=1000)
                if model_choice == "Logistic Regression"
                else RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            )

            pipe = Pipeline([("prep", preprocessor), ("model", clf)])
            pipe.fit(X_train, y_train)

            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
            m2.metric("Precision", f"{precision_score(y_test, y_pred):.2%}")
            m3.metric("Recall", f"{recall_score(y_test, y_pred):.2%}")
            m4.metric("F1 Score", f"{f1_score(y_test, y_pred):.2%}")
            m5.metric("ROC-AUC", f"{roc_auc_score(y_test, y_prob):.3f}")

            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay(cm, display_labels=["Neutral/Dissat.", "Satisfied"]).plot(ax=ax, cmap="Blues")
            ax.set_title(f"{model_choice} Confusion Matrix")
            st.pyplot(fig)
            plt.close(fig)