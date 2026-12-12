"""
Hypertension Patterns Explorer - CMP7005 PRAC1 (st20368075)

An educational, population-level decision-support dashboard for primary-care teams
(GPs, practice nurses, healthcare assistants and the practice's clinical lead / manager).
It is NOT a diagnostic tool and makes no predictions about individual patients.

Every chart is followed by:
  * "How to read this chart"  - fixed guidance on axes, colours and symbols
  * "What it shows for your selection" - text generated from the data currently
    selected with the sidebar filters and hypertension definition.

Run with:  streamlit run app.py
Requires:  hypertension_clean.csv (created by the preprocessing pipeline in the notebook)
"""
import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from statsmodels.stats.proportion import proportion_confint

st.set_page_config(page_title="Hypertension Patterns Explorer", page_icon="🩺", layout="wide")

DATA_PATH = "hypertension_clean.csv"
RED, BLUE, GREY, PURPLE = "#C44E52", "#4C72B0", "#8C8C8C", "#8172B3"
SEX_COLOURS = {"Female": PURPLE, "Male": BLUE}
MIN_RELIABLE_N = 30      # groups smaller than this are flagged as unreliable

# Ordered categories so every chart reads from lower to higher risk
ORDERS = {
    "Age_Band": ["18-29", "30-39", "40-49", "50-59", "60-69", "70+"],
    "Gender": ["Female", "Male"],
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Active", "Moderate", "Light", "Sedentary"],
    "Alcohol_Consumption": ["Non-drinker", "Occasional", "Moderate", "Heavy"],
    "Smoking_Status": ["Never", "Former", "Current"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"],
    "Family_History_HTN": ["No", "Yes"],
    "BMI_Category": ["Underweight", "Healthy", "Overweight", "Obese I", "Obese II+"],
    "Waist_Risk": ["Low", "High", "Very high"],
    "Glucose_Category": ["Normal", "Impaired (IFG)", "Diabetic range"],
    "Cholesterol_Category": ["Healthy (<5 mmol/L)", "Raised", "High (>=6.2 mmol/L)"],
    "Sleep_Category": ["Short (<7h)", "Recommended (7-9h)", "Long (>9h)"],
    "Risk_Factors": ["0", "1", "2", "3+"],
}
FACTOR_LABELS = {
    "Salt_Intake": "Salt intake", "Physical_Activity": "Physical activity",
    "Alcohol_Consumption": "Alcohol consumption", "Smoking_Status": "Smoking status",
    "Stress_Level": "Stress level", "Family_History_HTN": "Family history of hypertension",
    "BMI_Category": "BMI category", "Waist_Risk": "Waist circumference risk (NICE, sex-specific)",
    "Glucose_Category": "Fasting glucose category", "Cholesterol_Category": "Total cholesterol category",
    "Sleep_Category": "Sleep duration", "Age_Band": "Age band", "Gender": "Sex",
}
MODIFIABLE = ["Salt_Intake", "Physical_Activity", "Alcohol_Consumption", "Smoking_Status", "Stress_Level",
              "BMI_Category", "Waist_Risk", "Glucose_Category", "Cholesterol_Category", "Sleep_Category"]
FACTOR_NOTES = {
    "Salt_Intake": "In the full dataset salt is the strongest modifiable factor, and its effect remains after adjusting for age, weight and other habits (see Key findings).",
    "Physical_Activity": "'Light' activity tends to sit closer to 'Sedentary' than to 'Moderate', suggesting the benefit starts at moderate intensity.",
    "Alcohol_Consumption": "Blank alcohol records were treated as non-drinkers (see Population overview > data decisions).",
    "Smoking_Status": "Crude smoking comparisons can be distorted by age – check the 'Smoking and age' tab.",
    "Sleep_Category": "In the full dataset the sleep difference largely disappears after adjusting for age, so interpret with caution.",
}


# ------------------------------------------------------------------ data and statistics helpers
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df["HTN_NICE"] = (df["NICE_Stage"] != "Below NICE threshold").astype(int)
    df["Risk_Factors"] = df["Modifiable_Risk_Count"].clip(upper=3).astype(str).replace({"3": "3+"})
    return df


def prevalence(df: pd.DataFrame, by, outcome: str) -> pd.DataFrame:
    """Prevalence (%) with 95% Wilson confidence interval for each group."""
    g = df.groupby(by, observed=True)[outcome].agg(["sum", "size"]).reset_index()
    lo, hi = proportion_confint(g["sum"], g["size"], method="wilson")
    g["Prevalence (%)"] = g["sum"] / g["size"] * 100
    g["ci_low"], g["ci_high"] = lo * 100, hi * 100
    return g.rename(columns={"size": "Patients", "sum": "Hypertensive"})


def in_order(table: pd.DataFrame, col: str) -> pd.DataFrame:
    """Sort a table by the clinical order of a categorical column."""
    order = ORDERS.get(col)
    if not order:
        return table
    return table.assign(_o=table[col].map({v: i for i, v in enumerate(order)})).sort_values("_o").drop(columns="_o")


def pct(x: float) -> str:
    return f"{x:.0f}%"


def times(a: float, b: float) -> str:
    return f"{a / b:.1f}×" if b > 0 else "—"


def pts(x: float) -> str:
    """Signed percentage-point difference without '-0'."""
    r = int(round(x))
    return f"{r:+d}" if r != 0 else "0"


def explain_text(how_to_read: str, points: list, caution: str | None = None, kind: str = "chart"):
    """Standard explanation box shown under every chart or table."""
    with st.container(border=True):
        st.markdown(f"**📖 How to read this {kind}**")
        st.markdown(how_to_read)
        st.markdown("**🔎 What it shows for your current selection**")
        st.markdown("\n".join(f"- {p}" for p in points))
        if caution:
            st.caption(f"⚠️ {caution}")


@st.cache_data
def adjusted_odds_ratios(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Same explanatory model as notebook Analysis 9, fitted on the full population."""
    formula = (
        f'{outcome} ~ I(Age/10) + C(Gender, Treatment("Female")) + BMI + I(Fasting_Glucose_mg_dL/10) '
        '+ I(Cholesterol_mg_dL/10) + Creatinine_mg_dL + Sleep_Hours '
        '+ C(Salt_Intake, Treatment("Low")) + C(Physical_Activity, Treatment("Active")) '
        '+ C(Alcohol_Consumption, Treatment("Non-drinker")) + C(Smoking_Status, Treatment("Never")) '
        '+ C(Stress_Level, Treatment("Low")) + C(Family_History_HTN, Treatment("No"))'
    )
    m = smf.logit(formula, data=df).fit(disp=False)
    ci = np.exp(m.conf_int())
    out = pd.DataFrame({"OR": np.exp(m.params), "low": ci[0], "high": ci[1], "p": m.pvalues}).drop("Intercept")
    readable = {
        "I(Age / 10)": "Age (each extra 10 years)", "BMI": "BMI (each extra 1 unit)",
        "I(Fasting_Glucose_mg_dL / 10)": "Fasting glucose (each extra 10 mg/dL)",
        "I(Cholesterol_mg_dL / 10)": "Cholesterol (each extra 10 mg/dL)",
        "Creatinine_mg_dL": "Creatinine (each extra 1 mg/dL)", "Sleep_Hours": "Sleep (each extra hour)",
    }
    names = []
    for name in out.index:
        if name in readable:
            names.append(readable[name])
            continue
        if "[T." not in name:
            names.append(name)
            continue
        var, ref, level = (name.split(", Treatment(\"")[0].replace("C(", ""),
                           name.split('Treatment("')[1].split('")')[0],
                           name.split("[T.")[1].rstrip("]"))
        label = FACTOR_LABELS.get(var, var).replace(" of hypertension", "")
        names.append(f"{label}: {level} (vs {ref})")
    out.index = names
    return out.sort_values("OR")


def plain_text(text: str) -> str:
    return text.replace("**", "")


def slug() -> str:
    """Short text describing the selection, used in download file names."""
    return re.sub(r"[^A-Za-z0-9]+", "_", f"{OUTCOME_NAME}_{SELECTION}").strip("_").lower()


def download_csv(table: pd.DataFrame, name: str, label: str = "Download the data behind this chart (CSV)"):
    """Download button for a chart's or table's underlying data, tagged with the current definition and filters."""
    st.download_button(f"⬇️ {label}", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{name}_{slug()}.csv", mime="text/csv", key=f"dl_{name}")


def page_intro(who: str, text: str):
    """Short description under each page title: who uses the page and for what decision."""
    with st.container(border=True):
        st.markdown(f"**{who}** {text}")


def selection_line():
    """Definition and filter summary, shown under the KPI row."""
    st.caption(base_caption)


def kpi_row():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients selected", f"{len(df):,}")
    c2.metric("Hypertension prevalence", f"{rate:.1f}%", help=f"{int(df[OUTCOME].sum()):,} patients")
    c3.metric("Age range", f"{df['Age'].min():.0f}–{df['Age'].max():.0f}", help=f"Median {df['Age'].median():.0f} years")
    c4.metric("Female / Male", f"{(df['Gender'] == 'Female').mean():.0%} / {(df['Gender'] == 'Male').mean():.0%}")
    selection_line()


@st.cache_data
def age_sex_interaction(df: pd.DataFrame, outcome: str) -> tuple[float, float]:
    """RQ1 test from the notebook: does the male excess change with age? Returns (OR per decade, p)."""
    m = smf.logit(f"{outcome} ~ I(Age/10) * Male", data=df).fit(disp=False)
    term = "I(Age / 10):Male"
    return float(np.exp(m.params[term])), float(m.pvalues[term])


# ------------------------------------------------------------------ data + sidebar
try:
    data = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"Could not find `{DATA_PATH}`. Run the notebook's preprocessing section first, "
             "then place the file next to app.py.")
    st.stop()

st.sidebar.title("🩺 Hypertension Patterns Explorer")
page = st.sidebar.radio("Section", ["0. About this dashboard", "1. Population overview",
                                    "2. Explore risk factors", "3. Key findings & actions"])

st.sidebar.markdown("---")
st.sidebar.subheader("Hypertension definition")
definition = st.sidebar.radio(
    "Count a patient as hypertensive if BP is…",
    ["≥130/80 (dataset label, US ACC/AHA)", "≥140/90 (NICE NG136, UK)"],
    help="The dataset's label uses the US threshold. UK primary care follows NICE (140/90).")
OUTCOME = "HTN" if definition.startswith("≥130") else "HTN_NICE"
OUTCOME_NAME = "≥130/80 (US)" if OUTCOME == "HTN" else "≥140/90 (NICE, UK)"

st.sidebar.markdown("---")
st.sidebar.subheader("Filter the population")
age_range = st.sidebar.slider("Age (years)", 18, 90, (18, 90))
sexes = st.sidebar.multiselect("Sex", ["Female", "Male"], default=["Female", "Male"])
fam = st.sidebar.multiselect("Family history of hypertension", ["No", "Yes"], default=["No", "Yes"])

df = data[data["Age"].between(*age_range) & data["Gender"].isin(sexes) & data["Family_History_HTN"].isin(fam)]
FILTERED = len(df) != len(data)

parts = []
if age_range != (18, 90):
    parts.append(f"age {age_range[0]}–{age_range[1]}")
if len(sexes) == 1:
    parts.append(sexes[0].lower() + "s")
if len(fam) == 1:
    parts.append("with family history" if fam[0] == "Yes" else "without family history")
SELECTION = ", ".join(parts) if parts else "all patients"

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Current selection:** {SELECTION}  \n**{len(df):,}** of {len(data):,} patients")
st.sidebar.caption("⚠️ Educational and population-level only. This tool does not diagnose, "
                   "predict or replace clinical judgement for any individual patient.")

if not df.empty:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Download data")
    export_cols = [c for c in data.columns if not c.endswith("_code") and not c.startswith("Smoke_")]
    st.sidebar.download_button(f"⬇️ Selected patients ({len(df):,} rows, CSV)",
                               df[export_cols].to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"selected_patients_{re.sub(r'[^A-Za-z0-9]+', '_', SELECTION).strip('_').lower()}.csv",
                               mime="text/csv", key="dl_patients",
                               help="Anonymised records for the current filters, including the cleaned and engineered columns.")

if df.empty:
    st.warning("No patients match these filters. Widen the age range or select at least one sex and family-history option.")
    st.stop()

rate = df[OUTCOME].mean() * 100
base_caption = (f"Hypertension defined as BP {OUTCOME_NAME} · Selection: {SELECTION} "
                f"({len(df):,} of {len(data):,} patients) · Average prevalence in selection: {rate:.1f}%")


# ================================================================== PAGE 0 – ABOUT
if page.startswith("0"):
    st.title("Hypertension Patterns Explorer")
    st.markdown("#### A population-level dashboard to help a primary-care team understand hypertension in its patients")

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("### 👩‍⚕️ Who it is for")
            st.markdown("""
- **GPs** – to see which patient groups carry the most hypertension
- **Practice nurses and healthcare assistants** – who run BP checks and give lifestyle advice
- **Clinical lead / practice manager** – who plans clinics, campaigns and staff time
- **Trainees and students** – as an educational tool on hypertension risk factors
""")
    with c2:
        with st.container(border=True):
            st.markdown("### ✅ Decisions it supports")
            st.markdown("""
- **Who to prioritise** for BP checks and recalls (e.g. groups with several risk factors)
- **Which lifestyle advice** matters most locally (e.g. salt, physical activity)
- **Where to invest** clinic resources (e.g. a salt-reduction or activity programme)
- **How the definition changes the picture** – US 130/80 vs UK NICE 140/90
""")
    with c3:
        with st.container(border=True):
            st.markdown("### ⛔ What it does NOT do")
            st.markdown("""
- It does **not diagnose** hypertension in any patient
- It does **not predict** an individual's risk – there is no patient-input form
- It does **not replace** NICE NG136 or clinical judgement
- It shows **associations**, not causes (the data are a single snapshot)
""")

    st.markdown("### 🧭 How to use it in three steps")
    s1, s2, s3 = st.columns(3)
    s1.info("**1. Choose the definition** in the sidebar: the dataset's US label (≥130/80) or the UK NICE threshold (≥140/90).")
    s2.info("**2. Filter the population** by age, sex and family history to focus on the patients you care about.")
    s3.info("**3. Explore and download.** Under every chart, a box explains how to read it and what it shows for your "
            "selection. Use the ⬇️ buttons to download the data, tables and a key findings report.")

    st.markdown("### 📊 Your current selection at a glance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Patients selected", f"{len(df):,}")
    m2.metric("Hypertension prevalence", f"{rate:.1f}%", help=f"Definition: {OUTCOME_NAME}")
    m3.metric("Under US 130/80", f"{df['HTN'].mean() * 100:.1f}%")
    m4.metric("Under UK NICE 140/90", f"{df['HTN_NICE'].mean() * 100:.1f}%")

    with st.expander("📁 About the data"):
        st.markdown("""
- **5,000 anonymised adult patients** from one primary-care clinic: demographics, body measurements,
  self-reported lifestyle and blood results.
- The dataset's hypertension label is defined **only by blood pressure (≥130/80)**, so BP itself is
  never used as a risk factor in this dashboard.
- The data are a **single snapshot**: they show which factors go together with hypertension, not what causes it.
- Full analysis, preprocessing decisions and statistical tests are in the accompanying Jupyter notebook.
""")


# ================================================================== PAGE 1 – OVERVIEW
elif page.startswith("1"):
    st.title("Our patient population")
    page_intro("👩‍⚕️ For GPs and practice nurses:",
               "start here to see how many of the selected patients have hypertension, which age groups and sex "
               "carry most of it, and which risk factors are common. Use it to decide **who to invite for BP checks first**.")
    kpi_row()

    if OUTCOME == "HTN":
        st.info(f"**Definition matters:** {df['HTN'].mean() * 100:.0f}% of this selection meet the dataset's US threshold "
                f"(130/80), but only **{df['HTN_NICE'].mean() * 100:.0f}%** meet the UK NICE threshold (140/90). "
                "Switch the definition in the sidebar to compare.")

    # ---------- Chart 1: prevalence by age group and sex (grouped bars)
    st.subheader("1. Who has hypertension? Prevalence by age group and sex")
    t = in_order(prevalence(df, ["Age_Band", "Gender"], OUTCOME), "Age_Band")
    fig = px.bar(t, x="Age_Band", y="Prevalence (%)", color="Gender", barmode="group",
                 category_orders=ORDERS, color_discrete_map=SEX_COLOURS,
                 text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%",
                 hover_data={"Patients": True, "Prevalence (%)": ":.1f"},
                 labels={"Age_Band": "Age group", "Gender": "Sex"})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(yaxis_range=[0, 105], height=420, legend_title_text="Sex",
                      xaxis_title="Age group (years)", yaxis_title="Patients with hypertension (%)")
    st.plotly_chart(fig, width="stretch")
    download_csv(t[["Age_Band", "Gender", "Patients", "Hypertensive", "Prevalence (%)", "ci_low", "ci_high"]].round(1),
                 "prevalence_by_age_and_sex")

    by_age = in_order(prevalence(df, "Age_Band", OUTCOME), "Age_Band")
    points = []
    if len(by_age) >= 2:
        first, last = by_age.iloc[0], by_age.iloc[-1]
        ratio_txt = (f" – **{times(last['Prevalence (%)'], first['Prevalence (%)'])}** the rate of the youngest group"
                     if first["Prevalence (%)"] >= 5 else "")
        points.append(f"Prevalence {'rises' if last['Prevalence (%)'] > first['Prevalence (%)'] else 'changes'} from "
                      f"**{pct(first['Prevalence (%)'])}** in the {first['Age_Band']} group "
                      f"to **{pct(last['Prevalence (%)'])}** in the {last['Age_Band']} group{ratio_txt}.")
        top_band = by_age.loc[by_age["Prevalence (%)"].idxmax()]
        points.append(f"The highest prevalence is in the **{top_band['Age_Band']}** group "
                      f"({pct(top_band['Prevalence (%)'])}, {int(top_band['Patients'])} patients).")
    else:
        points.append(f"Only one age group is selected ({by_age.iloc[0]['Age_Band']}): "
                      f"prevalence is **{pct(by_age.iloc[0]['Prevalence (%)'])}**.")
    if set(t["Gender"]) == {"Female", "Male"}:
        wide = t.pivot(index="Age_Band", columns="Gender", values="Prevalence (%)").dropna()
        sex_all = prevalence(df, "Gender", OUTCOME).set_index("Gender")["Prevalence (%)"]
        higher = int((wide["Male"] > wide["Female"]).sum())
        points.append(f"Overall, **men {pct(sex_all['Male'])}** vs **women {pct(sex_all['Female'])}**; men are higher "
                      f"in **{higher} of {len(wide)}** age groups.")
        gap = (wide["Male"] - wide["Female"])
        if not gap.empty:
            b = gap.idxmax()
            msg = (f"The biggest difference is in the **{b}** group: men {pct(wide.loc[b, 'Male'])} vs women "
                   f"{pct(wide.loc[b, 'Female'])} (**{pts(gap[b])} percentage points**).")
            young = [x for x in wide.index if x in ("18-29", "30-39")]
            if young and wide.loc[young, "Female"].min() >= 5:
                r = (wide.loc[young, "Male"] / wide.loc[young, "Female"]).max()
                if r >= 1.5:
                    msg += (f" Under 40, men have up to **{r:.1f}×** the female rate – young men are easily missed, "
                            "while women's BP tends to catch up after menopause.")
            points.append(msg)
    else:
        points.append(f"Only **{sexes[0].lower()}s** are selected, so men and women cannot be compared. "
                      "Select both sexes in the sidebar to see the gap.")
    small = t[t["Patients"] < MIN_RELIABLE_N]
    explain_text("Each **pair of bars** is one age group: **purple = women, blue = men**. The **height and the label** "
            "show the percentage of patients in that group who have hypertension (prevalence). Hover over a bar to see "
            "how many patients it is based on.",
            points,
            f"{len(small)} bar(s) are based on fewer than {MIN_RELIABLE_N} patients, so their percentages are unstable."
            if not small.empty else None)

    # ---------- Chart 2: how common each risk factor is
    st.subheader("2. How common is each risk factor in this population?")
    profile_items = [
        ("High or very high salt intake", df["Salt_Intake"].isin(["High", "Very High"]), "Salt_Intake"),
        ("Obese (BMI ≥30)", df["BMI"] >= 30, None),
        ("Sedentary", df["Physical_Activity"] == "Sedentary", None),
        ("Current smoker", df["Smoking_Status"] == "Current", None),
        ("Heavy alcohol", df["Alcohol_Consumption"] == "Heavy", None),
        ("Impaired / diabetic-range fasting glucose", df["Glucose_Category"] != "Normal", None),
        ("Family history of hypertension", df["Family_History_HTN"] == "Yes", "fam"),
    ]
    rows = []
    for label, mask, kind in profile_items:
        if kind == "fam" and len(fam) == 1:
            continue                     # 0% or 100% by construction when filtered on it
        sub = df[mask]
        rows.append({"Characteristic": label, "% of patients": mask.mean() * 100,
                     "Patients": int(mask.sum()),
                     "Prevalence among them (%)": sub[OUTCOME].mean() * 100 if len(sub) else np.nan})
    profile = pd.DataFrame(rows).sort_values("% of patients")
    fig = px.bar(profile, x="% of patients", y="Characteristic", orientation="h",
                 text=profile["% of patients"].round(0).astype(int).astype(str) + "%",
                 color_discrete_sequence=[BLUE],
                 hover_data={"Patients": True, "Prevalence among them (%)": ":.1f", "% of patients": ":.1f"})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(height=380, xaxis_range=[0, 105], xaxis_title="Selected patients with this risk factor (%)",
                      yaxis_title="Risk factor")
    st.plotly_chart(fig, width="stretch")
    download_csv(profile.sort_values("% of patients", ascending=False).round(1), "risk_factor_frequency")

    top = profile.sort_values("% of patients", ascending=False).head(3)
    hot = profile.dropna().sort_values("Prevalence among them (%)", ascending=False).iloc[0]
    points = [f"The most common risk factors are " + ", ".join(
                  f"**{r['Characteristic']} ({pct(r['% of patients'])})**" for _, r in top.iterrows()) + ".",
              f"Among patients with **{hot['Characteristic']}**, **{pct(hot['Prevalence among them (%)'])}** "
              f"have hypertension, compared with {pct(rate)} on average in this selection."]
    if len(fam) == 1:
        points.append("Family history is hidden here because the selection is filtered on it (it would show 0% or 100%).")
    explain_text("Each bar shows **how common a risk factor is** – the percentage of selected patients who have it. "
            "This is **not** the hypertension rate. Hover over a bar to see the hypertension prevalence among patients "
            "with that factor.", points)

    # ---------- Chart 3: BP stages
    st.subheader("3. How are patients spread across blood-pressure stages?")
    stage_col = "BP_Category" if OUTCOME == "HTN" else "NICE_Stage"
    stage_order = (["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"] if OUTCOME == "HTN"
                   else ["Below NICE threshold", "Stage 1", "Stage 2", "Severe"])
    stages = df[stage_col].value_counts().reindex(stage_order, fill_value=0).reset_index()
    stages.columns = ["Stage", "Patients"]
    stages["Share (%)"] = stages["Patients"] / stages["Patients"].sum() * 100
    fig = px.bar(stages, x="Stage", y="Patients", color="Stage",
                 text=stages.apply(lambda r: f"{r['Patients']:,} ({r['Share (%)']:.0f}%)", axis=1),
                 color_discrete_sequence=["#4C72B0", "#DD8452", "#C44E52", "#8B0000"])
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False, height=360, yaxis_range=[0, stages["Patients"].max() * 1.2],
                      xaxis_title="Blood-pressure stage" + (" (US ACC/AHA)" if OUTCOME == "HTN" else " (UK NICE NG136)"),
                      yaxis_title="Number of patients")
    st.plotly_chart(fig, width="stretch")
    download_csv(stages.round(1), "bp_stages")

    if OUTCOME == "HTN":
        s1 = int((df["BP_Category"] == "Stage 1 Hypertension").sum())
        points = [f"**{pct(stages.iloc[0]['Share (%)'])}** of the selection have normal BP and "
                  f"**{pct(stages.iloc[2]['Share (%)'] + stages.iloc[3]['Share (%)'])}** are in Stage 1 or Stage 2.",
                  f"All **{s1:,}** 'Stage 1' patients (130–139/80–89) are **below the UK NICE threshold** – "
                  "a UK GP would not diagnose them, which is why the definition switch matters."]
        how = ("Each bar is a **US (ACC/AHA) blood-pressure category**; the height and label show the **number of patients** "
               "and their share of the selection. Stage 1 and Stage 2 together make up the dataset's 'hypertension' label.")
    else:
        above = stages.iloc[1:]["Patients"].sum()
        points = [f"**{above:,}** patients (**{pct(100 - stages.iloc[0]['Share (%)'])}**) reach the NICE threshold of 140/90.",
                  f"Of these, **{int(stages.iloc[1]['Patients']):,}** are Stage 1, **{int(stages.iloc[2]['Patients']):,}** "
                  f"Stage 2 and **{int(stages.iloc[3]['Patients']):,}** severe (≥180/120)."]
        how = ("Each bar is a **UK NICE NG136 stage** based on clinic readings; the height and label show the "
               "**number of patients** and their share of the selection.")
    explain_text(how, points, "Stages here come from a single clinic reading; NICE requires confirmation by home or ambulatory monitoring.")

    with st.expander("📋 Data quality and preprocessing decisions – what clinicians should know"):
        st.markdown("""
- **5,000 anonymised adults**, no duplicate records, all values clinically plausible.
- **The hypertension label is defined by BP alone**, using the US threshold (≥130/80). Blood-pressure readings are
  therefore *not* treated as risk factors; they describe the outcome.
- **Alcohol:** 27% of records were blank and there was no "none" option. These patients had the lowest
  hypertension rate, so blanks were treated as **non-drinkers**.
- **Other gaps (≤4% per variable)** were filled with the median for the patient's sex and age group.
- **Lifestyle data are self-reported** and the data are a single snapshot: patterns show *association*, not cause.
- Units are as recorded (glucose and cholesterol in mg/dL). Categories use NHS/NICE/WHO thresholds converted to mg/dL.
""")


# ================================================================== PAGE 2 – EXPLORE
elif page.startswith("2"):
    st.title("Explore risk factors")
    page_intro("🩺 For GPs and practice nurses:",
               "ask *which patients are most at risk, and why?* Compare one factor, two factors together, the number of "
               "risk factors, and smoking at the same age. Use it to decide **which lifestyle advice to give, and to whom**.")
    kpi_row()

    tab1, tab2, tab3, tab4 = st.tabs(["One factor", "Two factors together", "Risk factors add up", "Smoking and age"])

    # ---------- Tab 1
    with tab1:
        factor = st.selectbox("Choose a factor", list(FACTOR_LABELS), format_func=FACTOR_LABELS.get)
        t = in_order(prevalence(df, factor, OUTCOME), factor)
        fig = px.bar(t, x=factor, y="Prevalence (%)", category_orders={factor: ORDERS.get(factor, [])},
                     color_discrete_sequence=[RED], hover_data={"Patients": True, "Prevalence (%)": ":.1f"},
                     error_y=t["ci_high"] - t["Prevalence (%)"], error_y_minus=t["Prevalence (%)"] - t["ci_low"],
                     text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%")
        fig.update_traces(textposition="inside", insidetextanchor="start", textfont_color="white")
        fig.add_hline(y=rate, line_dash="dash", line_color=GREY,
                      annotation_text=f"selection average {rate:.0f}%", annotation_position="top left")
        fig.update_xaxes(type="category")  # keeps number-like groups (e.g. "3+") as categories
        fig.update_layout(yaxis_range=[0, 100], xaxis_title=FACTOR_LABELS[factor], yaxis_title="Patients with hypertension (%)", height=430)
        st.plotly_chart(fig, width="stretch")

        name = FACTOR_LABELS[factor].lower()
        if len(t) < 2:
            points = [f"Only one {name} group is present in this selection, so no comparison is possible."]
        else:
            lo_r = t.loc[t["Prevalence (%)"].idxmin()]
            hi_r = t.loc[t["Prevalence (%)"].idxmax()]
            diff = hi_r["Prevalence (%)"] - lo_r["Prevalence (%)"]
            points = [f"Highest: **{hi_r[factor]}** – {pct(hi_r['Prevalence (%)'])} "
                      f"({int(hi_r['Patients'])} patients). Lowest: **{lo_r[factor]}** – {pct(lo_r['Prevalence (%)'])} "
                      f"({int(lo_r['Patients'])} patients).",
                      f"That is a difference of **{diff:.0f} percentage points** "
                      f"(**{times(hi_r['Prevalence (%)'], lo_r['Prevalence (%)'])}** the rate)."]
            if hi_r["ci_low"] > lo_r["ci_high"]:
                points.append("The confidence intervals of these two groups **do not overlap**, so the difference is "
                              "unlikely to be due to chance.")
            else:
                points.append("The confidence intervals **overlap**, so this difference could be due to chance in this selection.")
            vals = t["Prevalence (%)"].tolist()
            if factor in ORDERS and len(vals) >= 3:
                if all(b >= a for a, b in zip(vals, vals[1:])):
                    points.append(f"Prevalence **rises at every step** from left to right – a dose-response pattern.")
                elif all(b <= a for a, b in zip(vals, vals[1:])):
                    points.append("Prevalence **falls at every step** from left to right.")
            above = t[t["Prevalence (%)"] > rate][factor].tolist()
            if above:
                points.append("Groups above the selection average: " + ", ".join(f"**{a}**" for a in above) + ".")
        small = t[t["Patients"] < MIN_RELIABLE_N]
        explain_text("Each bar is one group of the chosen factor, ordered from lower to higher risk. The **bar height and label** "
                "show the % of patients in that group with hypertension. The **thin black lines** are 95% confidence "
                "intervals: short lines mean a reliable estimate, long lines mean an uncertain one. The **dashed line** "
                "is the average for the whole selection.",
                points + ([FACTOR_NOTES[factor]] if factor in FACTOR_NOTES else []),
                ("Small groups: " + ", ".join(f"{r[factor]} (n={int(r['Patients'])})" for _, r in small.iterrows())
                 + " – treat these percentages with caution.") if not small.empty else None)
        st.dataframe(t[[factor, "Patients", "Hypertensive", "Prevalence (%)"]].round(1), hide_index=True, width="stretch")
        download_csv(t[[factor, "Patients", "Hypertensive", "Prevalence (%)", "ci_low", "ci_high"]].round(1),
                     f"prevalence_by_{factor.lower()}", "Download this table (CSV)")

    # ---------- Tab 2
    with tab2:
        options = [f for f in FACTOR_LABELS if f != "Age_Band"]
        a, b = st.columns(2)
        f1 = a.selectbox("Rows", options, index=options.index("Salt_Intake"), format_func=FACTOR_LABELS.get)
        col_opts = [o for o in options if o != f1]
        f2 = b.selectbox("Columns", col_opts,
                         index=col_opts.index("Physical_Activity") if "Physical_Activity" in col_opts else 0,
                         format_func=FACTOR_LABELS.get)
        t = prevalence(df, [f1, f2], OUTCOME)
        rows = [r for r in ORDERS.get(f1, sorted(t[f1].unique())) if r in set(t[f1])]
        cols = [c for c in ORDERS.get(f2, sorted(t[f2].unique())) if c in set(t[f2])]
        z = t.pivot(index=f1, columns=f2, values="Prevalence (%)").reindex(index=rows, columns=cols)
        n = t.pivot(index=f1, columns=f2, values="Patients").reindex(index=rows, columns=cols)
        text = z.round(0).astype("Int64").astype(str) + "%<br>n=" + n.astype("Int64").astype(str)
        fig = go.Figure(go.Heatmap(z=z.values, x=cols, y=rows, text=text.values, texttemplate="%{text}",
                                   colorscale="Reds", zmin=0, zmax=80, colorbar_title="Prevalence %",
                                   hovertemplate=f"{FACTOR_LABELS[f1]}: %{{y}}<br>{FACTOR_LABELS[f2]}: %{{x}}"
                                                 "<br>Prevalence: %{z:.1f}%<extra></extra>"))
        fig.update_layout(xaxis_title=FACTOR_LABELS[f2], yaxis_title=FACTOR_LABELS[f1], height=450)
        st.plotly_chart(fig, width="stretch")
        download_csv(t[[f1, f2, "Patients", "Hypertensive", "Prevalence (%)"]].round(1), "two_factor_heatmap")

        reliable = t[t["Patients"] >= MIN_RELIABLE_N]
        if len(reliable) >= 2:
            hi_c = reliable.loc[reliable["Prevalence (%)"].idxmax()]
            lo_c = reliable.loc[reliable["Prevalence (%)"].idxmin()]
            points = [f"Highest (among cells with ≥{MIN_RELIABLE_N} patients): **{hi_c[f1]} {FACTOR_LABELS[f1].lower()} + "
                      f"{hi_c[f2]} {FACTOR_LABELS[f2].lower()}** – {pct(hi_c['Prevalence (%)'])} (n={int(hi_c['Patients'])}).",
                      f"Lowest: **{lo_c[f1]} {FACTOR_LABELS[f1].lower()} + {lo_c[f2]} {FACTOR_LABELS[f2].lower()}** – "
                      f"{pct(lo_c['Prevalence (%)'])} (n={int(lo_c['Patients'])}).",
                      f"Combining the two factors changes prevalence by **{hi_c['Prevalence (%)'] - lo_c['Prevalence (%)']:.0f} "
                      f"percentage points** ({times(hi_c['Prevalence (%)'], lo_c['Prevalence (%)'])}) – "
                      "so lifestyle advice should consider both factors together."]
        else:
            points = [f"Too few cells have at least {MIN_RELIABLE_N} patients in this selection to compare reliably. "
                      "Widen the filters or choose factors with fewer groups."]
        n_small = int((t["Patients"] < MIN_RELIABLE_N).sum())
        explain_text("Rows are one factor and columns another. Each square shows the **% with hypertension** and the "
                "**number of patients (n)** who have that combination. **Darker red = higher prevalence.** "
                "Reading down a column shows the effect of the row factor; reading across a row shows the column factor.",
                points,
                f"{n_small} of {len(t)} squares have fewer than {MIN_RELIABLE_N} patients – do not over-interpret them."
                if n_small else None)

    # ---------- Tab 3
    with tab3:
        st.markdown("**Modifiable risk factors counted:** high/very high salt · sedentary · BMI ≥30 · heavy alcohol · current smoker")
        t = prevalence(df, ["Risk_Factors", "Family_History_HTN"], OUTCOME)
        t = in_order(t, "Risk_Factors")
        fig = px.bar(t, x="Risk_Factors", y="Prevalence (%)", color="Family_History_HTN", barmode="group",
                     category_orders=ORDERS, color_discrete_map={"No": BLUE, "Yes": RED},
                     text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%", hover_data={"Patients": True},
                     labels={"Risk_Factors": "Number of modifiable risk factors", "Family_History_HTN": "Family history"})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(type="category")  # "0", "1", "2" look numeric; without this Plotly drops the "3+" bars
        fig.update_layout(yaxis_range=[0, 105], height=430, xaxis_title="Number of modifiable risk factors (0 to 3+)",
                          yaxis_title="Patients with hypertension (%)")
        st.plotly_chart(fig, width="stretch")
        download_csv(t[["Risk_Factors", "Family_History_HTN", "Patients", "Hypertensive", "Prevalence (%)"]].round(1),
                     "risk_factor_count")

        points = []
        for fh in [v for v in ["No", "Yes"] if v in set(t["Family_History_HTN"])]:
            s = t[t["Family_History_HTN"] == fh].set_index("Risk_Factors")
            if len(s) >= 2:
                first, last = s.index[0], s.index[-1]
                step = (s.loc[last, "Prevalence (%)"] - s.loc[first, "Prevalence (%)"]) / max(1, len(s) - 1)
                lab = lambda k: "no factors" if k == "0" else f"{k} factor{'s' if k != '1' else ''}"
                points.append(f"{'With' if fh == 'Yes' else 'Without'} family history: **{pct(s.loc[first, 'Prevalence (%)'])}** "
                              f"with {lab(first)} → **{pct(s.loc[last, 'Prevalence (%)'])}** with {lab(last)} "
                              f"(about **+{step:.0f} points** per extra factor).")
        if set(t["Family_History_HTN"]) == {"No", "Yes"}:
            w = t.pivot(index="Risk_Factors", columns="Family_History_HTN", values="Prevalence (%)").dropna()
            points.append(f"Family history adds risk at **{int((w['Yes'] > w['No']).sum())} of {len(w)}** levels "
                          f"(on average **+{(w['Yes'] - w['No']).mean():.0f} points**).")
            if "3+" in w.index and "0" in w.index and w.loc["3+", "No"] > w.loc["0", "Yes"]:
                points.append(f"Patients with **3+ lifestyle factors but no family history** ({pct(w.loc['3+', 'No'])}) are higher "
                              f"than those **with family history but no lifestyle factors** ({pct(w.loc['0', 'Yes'])}) – "
                              "lifestyle outweighs inheritance here.")
        else:
            points.append("Only one family-history group is selected, so the two groups cannot be compared.")
        points.append("**Action:** a simple count of these five yes/no questions can help staff decide whom to invite for a BP check first.")
        small = t[t["Patients"] < MIN_RELIABLE_N]
        explain_text("The x-axis is **how many of the five modifiable risk factors** a patient has. **Blue bars = no family "
                "history, red bars = family history.** The height and label show the % with hypertension.",
                points,
                f"{len(small)} bar(s) are based on fewer than {MIN_RELIABLE_N} patients." if not small.empty else None)

    # ---------- Tab 4
    with tab4:
        st.markdown("Does smoking history look different once we compare patients **of the same age**?")
        c1, c2 = st.columns(2)
        t = in_order(prevalence(df, "Smoking_Status", OUTCOME), "Smoking_Status")
        ages = df.groupby("Smoking_Status")["Age"].mean()
        fig = px.bar(t, x="Smoking_Status", y="Prevalence (%)", category_orders=ORDERS, color_discrete_sequence=["#937860"],
                     text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%", title="A. Crude prevalence (all ages mixed)",
                     hover_data={"Patients": True}, labels={"Smoking_Status": "Smoking status"})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis_range=[0, 105], height=380, xaxis_title="Smoking status", yaxis_title="Patients with hypertension (%)")
        c1.plotly_chart(fig, width="stretch")
        c1.caption("Mean age – " + " · ".join(f"{k}: {ages[k]:.0f} y" for k in ORDERS["Smoking_Status"] if k in ages))
        t2 = in_order(prevalence(df, ["Age_Band", "Smoking_Status"], OUTCOME), "Age_Band")
        fig = px.line(t2, x="Age_Band", y="Prevalence (%)", color="Smoking_Status", markers=True, category_orders=ORDERS,
                      color_discrete_map={"Never": BLUE, "Former": "#DD8452", "Current": RED},
                      title="B. Prevalence within each age group", hover_data={"Patients": True},
                      labels={"Age_Band": "Age group", "Smoking_Status": "Smoking status"})
        fig.update_layout(yaxis_range=[0, 100], height=380, xaxis_title="Age group (years)", yaxis_title="Patients with hypertension (%)")
        c2.plotly_chart(fig, width="stretch")
        download_csv(t2[["Age_Band", "Smoking_Status", "Patients", "Hypertensive", "Prevalence (%)"]].round(1),
                     "smoking_by_age", "Download the data behind charts A and B (CSV)")

        # Age-standardised rates: weight each band's rate by the selection's age distribution
        weights = df["Age_Band"].value_counts(normalize=True)
        wide = t2.pivot(index="Age_Band", columns="Smoking_Status", values="Prevalence (%)")
        std = {}
        for s in wide.columns:
            col = wide[s].dropna()
            std[s] = (col * weights.reindex(col.index)).sum() / weights.reindex(col.index).sum()
        crude = t.set_index("Smoking_Status")["Prevalence (%)"]
        points = ["Crude rates: " + ", ".join(f"**{s} {pct(crude[s])}**" for s in ORDERS["Smoking_Status"] if s in crude) + "."]
        if "Former" in ages and "Never" in ages:
            gap_age = ages["Former"] - ages["Never"]
            points.append(f"Former smokers are on average **{abs(gap_age):.0f} years {'older' if gap_age >= 0 else 'younger'}** "
                          "than never-smokers.")
            crude_gap = crude.get("Former", np.nan) - crude.get("Never", np.nan)
            adj_gap = std.get("Former", np.nan) - std.get("Never", np.nan)
            points.append(f"After comparing patients of the same age (age-standardised), the former-vs-never gap changes from "
                          f"**{pts(crude_gap)}** to **{pts(adj_gap)} percentage points**.")
            if gap_age >= 5 and abs(adj_gap) < abs(crude_gap):
                points.append("👉 Most of the apparent 'former smoker' excess is explained by **age (confounding)**: people "
                              "tend to quit as they get older, and older people have more hypertension. Quitting is not harmful.")
            elif abs(gap_age) < 5:
                points.append("👉 In this selection the smoking groups have **similar ages**, so age cannot explain the differences; "
                              "any remaining gap may reflect small group sizes – check the n values by hovering.")
        if "Current" in std and "Never" in std:
            points.append(f"Current smokers vs never-smokers of the same age: **{pts(std['Current'] - std['Never'])} points**.")
        small = t2[t2["Patients"] < MIN_RELIABLE_N]
        explain_text("**Chart A** compares smoking groups directly, with all ages mixed together. **Chart B** compares the same "
                "groups **within each age group**, so like is compared with like. If the gap in A shrinks in B, "
                "age – not smoking history – was driving it.",
                points,
                f"{len(small)} point(s) in chart B are based on fewer than {MIN_RELIABLE_N} patients." if not small.empty else None)


# ================================================================== PAGE 3 – FINDINGS
else:
    st.title("Key findings & actions")
    page_intro("📋 For the clinical lead and practice manager:",
               "turn the patterns into decisions – the key findings, a ranked list of **patient groups to prioritise**, "
               "and which factors stay important once all others are taken into account. Use it to **plan clinics and campaigns**.")
    kpi_row()

    st.subheader("Key findings for your current selection")
    cards = []
    salt = prevalence(df, "Salt_Intake", OUTCOME).set_index("Salt_Intake")["Prevalence (%)"]
    if {"Low", "Very High"} <= set(salt.index):
        cards.append(("🧂 Salt", f"Prevalence is **{pct(salt['Low'])}** with low salt vs **{pct(salt['Very High'])}** "
                                 f"with very high salt ({times(salt['Very High'], salt['Low'])})."))
    rf = prevalence(df, "Risk_Factors", OUTCOME).set_index("Risk_Factors")["Prevalence (%)"]
    if {"0", "3+"} <= set(rf.index):
        cards.append(("📈 Risk factors add up", f"From **{pct(rf['0'])}** with no modifiable risk factors to "
                                                f"**{pct(rf['3+'])}** with three or more."))
    young = df[df["Age"] < 40]
    if young["Gender"].nunique() == 2 and len(young) >= 2 * MIN_RELIABLE_N:
        ys = young.groupby("Gender")[OUTCOME].mean() * 100
        cards.append(("👨 Younger men", f"Under 40: men **{pct(ys['Male'])}** vs women **{pct(ys['Female'])}** "
                                       f"({times(ys['Male'], ys['Female'])}). Young men are easily missed."))
    elif df["Gender"].nunique() == 2:
        sx = df.groupby("Gender")[OUTCOME].mean() * 100
        cards.append(("⚥ Men vs women", f"Men **{pct(sx['Male'])}** vs women **{pct(sx['Female'])}** in this selection."))
    glu = prevalence(df, "Glucose_Category", OUTCOME).set_index("Glucose_Category")
    if "Impaired (IFG)" in glu.index and glu.loc["Impaired (IFG)", "Patients"] >= MIN_RELIABLE_N:
        cards.append(("🩸 Metabolic risk", f"**{pct(glu.loc['Impaired (IFG)', 'Prevalence (%)'])}** of patients with impaired "
                                          "fasting glucose are hypertensive – an abnormal blood test should prompt a BP check."))
    act = prevalence(df, "Physical_Activity", OUTCOME).set_index("Physical_Activity")["Prevalence (%)"]
    if {"Active", "Sedentary"} <= set(act.index):
        cards.append(("🏃 Activity", f"Sedentary **{pct(act['Sedentary'])}** vs active **{pct(act['Active'])}**."))
    if cards:
        cols = st.columns(len(cards))
        for col, (title, body) in zip(cols, cards):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.markdown(body)
    else:
        st.info(f"The current selection has only {len(df):,} patients – too few to summarise reliably. "
                "Widen the filters in the sidebar.")

    int_or, int_p = age_sex_interaction(data, OUTCOME)
    gap_txt = ("**narrows significantly with age**" if int_p < 0.05 and int_or < 1 else
               "**widens significantly with age**" if int_p < 0.05 else "does **not** change significantly with age")
    st.info(f"**Across all 5,000 patients ({OUTCOME_NAME}):** the male–female gap {gap_txt} "
            f"(age × sex interaction OR {int_or:.2f} per decade, p = {int_p:.3f})"
            + (", so young men are the group most easily missed." if int_p < 0.05 and int_or < 1 else ".")
            + " For the dataset label, the notebook's sensitivity checks (complete cases, imputation flags, alternative "
            "alcohol coding) leave the main findings unchanged.")
    cards_overall = f"Male–female gap {plain_text(gap_txt)} (age × sex interaction OR {int_or:.2f} per decade, p = {int_p:.3f})."

    # ---------- Priority groups for decision makers
    st.subheader("Which groups should the practice prioritise?")
    rows = []
    for f in MODIFIABLE:
        g = prevalence(df, f, OUTCOME)
        for _, r in g.iterrows():
            if r["Patients"] >= 50 and r["Prevalence (%)"] > rate:
                rows.append({"Patient group": f"{FACTOR_LABELS[f]}: {r[f]}", "Patients": int(r["Patients"]),
                             "Hypertension prevalence (%)": round(r["Prevalence (%)"], 1),
                             "Compared with average": f"{r['Prevalence (%)'] / rate:.1f}× the {rate:.0f}% average"})
    pri = pd.DataFrame(rows).sort_values("Hypertension prevalence (%)", ascending=False).head(8) if rows else pd.DataFrame()
    if not pri.empty:
        st.dataframe(pri, hide_index=True, width="stretch")
        explain_text("Each row is a **group of patients sharing a modifiable risk factor** (at least 50 patients) whose "
                "hypertension prevalence is **above the average** for your selection, ranked from highest. "
                "These are **groups**, not individual patients.",
                [f"The highest-prevalence group is **{pri.iloc[0]['Patient group']}** "
                 f"({pri.iloc[0]['Hypertension prevalence (%)']:.0f}%, {pri.iloc[0]['Patients']:,} patients).",
                 "**Suggested use:** practice nurses and the clinical lead can use this list to decide whom to invite "
                 "for BP checks first and which lifestyle advice (e.g. salt, activity) to focus on."], kind="table")
    else:
        st.info("No modifiable-risk group with at least 50 patients is above the selection average. Widen the filters.")

    # ---------- Adjusted odds ratios (full population)
    st.subheader("Which factors remain linked to hypertension after adjusting for all the others?")
    ors = adjusted_odds_ratios(data, OUTCOME)
    sig = ors["p"] < 0.05
    only_sig = st.toggle("Show only statistically significant factors", value=False)
    plot = ors[sig] if only_sig else ors
    psig = plot["p"] < 0.05
    effect = np.where(~psig, "Not significant", np.where(plot["OR"] > 1, "Raises the odds", "Lowers the odds"))
    colour_map = {"Raises the odds": RED, "Lowers the odds": "#55A868", "Not significant": GREY}
    fig = go.Figure()
    for eff in ["Raises the odds", "Lowers the odds", "Not significant"]:
        sub = plot[effect == eff]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            y=sub.index, x=sub["OR"] - 1, base=1, orientation="h", name=eff, marker_color=colour_map[eff],
            customdata=np.stack([sub["OR"], sub["low"], sub["high"], sub["p"]], axis=1),
            error_x=dict(type="data", symmetric=False, array=sub["high"] - sub["OR"],
                         arrayminus=sub["OR"] - sub["low"], color="#666", thickness=1.2, width=3),
            hovertemplate="<b>%{y}</b><br>Adjusted odds ratio: %{customdata[0]:.2f}×"
                          "<br>95% CI: %{customdata[1]:.2f}–%{customdata[2]:.2f}<br>p = %{customdata[3]:.3f}<extra></extra>"))
    # value labels placed just beyond the end of each confidence interval so they never overlap it
    up = plot["OR"] >= 1
    fig.add_trace(go.Scatter(
        x=np.where(up, plot["high"] * 1.06, plot["low"] / 1.06), y=plot.index, mode="text",
        text=[f"<b>{v:.2f}×</b>" if abs(v - 1) < 0.1 else f"<b>{v:.1f}×</b>" for v in plot["OR"]], textposition=np.where(up, "middle right", "middle left"),
        showlegend=False, hoverinfo="skip", cliponaxis=False))
    fig.add_vline(x=1, line_color="black", line_width=2,
                  annotation_text="1× = no difference", annotation_position="top")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 15]
    fig.update_xaxes(type="log", tickvals=ticks, ticktext=[f"{t:g}×" for t in ticks],
                     range=[np.log10(0.6), np.log10(max(20, plot["high"].max() * 1.6))])
    fig.update_yaxes(categoryorder="array", categoryarray=plot.sort_values("OR").index.tolist())
    fig.update_layout(xaxis_title="Adjusted odds ratio – how many times higher the odds of hypertension (log scale)",
                      yaxis_title="Factor (compared with its reference group)", barmode="overlay",
                      legend=dict(orientation="h", y=1.06, x=0, title_text=""),
                      height=max(380, 34 * len(plot) + 140), margin=dict(l=10, t=60),
                      yaxis=dict(tickfont=dict(size=12)))
    st.plotly_chart(fig, width="stretch")

    top3 = ors[sig].sort_values("OR", ascending=False).head(3)
    nonsig = ors[~sig].index.tolist()
    explain_text("Each bar is one factor compared with its **reference group** (in brackets). The label is the **adjusted odds "
            "ratio**: how many times higher the odds of hypertension are, **holding all other factors constant** "
            "(including age). Bars start at the **black line (1× = no difference)**: **red bars to the right raise the odds**, "
            "green bars to the left lower them, and **grey bars are not statistically significant**. The thin lines are "
            "95% confidence intervals. Use the switch above to hide non-significant factors.",
            ["Strongest independent factors: " + "; ".join(f"**{i}** ({r['OR']:.1f}× the odds)" for i, r in top3.iterrows()) + ".",
             ("Not significant after adjustment: " + ", ".join(f"**{x}**" for x in nonsig)
              + " – their crude differences are explained by other factors such as age.") if nonsig else
             "All factors remain significant after adjustment.",
             f"This model uses the **full 5,000 patients** with the **{OUTCOME_NAME}** definition. It is not refitted on "
             "filtered subsets, because small subsets give unstable estimates."],
            "This is an explanatory model of population patterns, not a tool to predict any individual's risk.")

    # ---------- Limitations (always visible)
    st.subheader("⚠️ Limitations – read before acting on these results")
    limitations = [
        "**Associations, not causes.** The data are a single snapshot (cross-sectional), so they cannot show that a factor "
        "causes hypertension; patients already told they have high BP may also have changed their lifestyle.",
        "**Single BP reading at the US threshold.** The dataset label is BP ≥130/80 from one reading; NICE NG136 uses "
        "140/90 and requires confirmation by ambulatory or home monitoring.",
        "**Self-reported lifestyle.** Salt, activity, alcohol, smoking and stress are broad self-reported categories, not measurements.",
        "**Missing information.** Medication, ethnicity, deprivation and kidney diagnoses – all important for hypertension – are not recorded.",
        "**Data cleaning choices.** Alcohol blanks were treated as non-drinkers and small gaps (≤4% per variable) were filled "
        "with group medians; the notebook's sensitivity checks show the main results do not change.",
        f"**Odds ratios exaggerate risk ratios** when the outcome is common ({data[OUTCOME].mean():.0%} here), so read them as "
        "relative strength, not absolute risk.",
        "**One clinic.** Results may not generalise to other practices or populations.",
    ]
    if len(df) < 500:
        limitations.append(f"**Small selection.** Only {len(df):,} patients are selected, so percentages on this page are less stable.")
    with st.container(border=True):
        st.markdown("\n".join(f"- {x}" for x in limitations))

    # ---------- Downloads for this page
    st.subheader("📥 Download this page")

    report = [f"# Hypertension Patterns Explorer – key findings report",
              f"Generated: {date.today():%d %B %Y}",
              f"Hypertension definition: BP {OUTCOME_NAME}",
              f"Selection: {SELECTION} ({len(df):,} of {len(data):,} patients)",
              f"Hypertension prevalence in selection: {rate:.1f}% "
              f"(US 130/80: {df['HTN'].mean() * 100:.1f}%; UK NICE 140/90: {df['HTN_NICE'].mean() * 100:.1f}%)",
              "", "## Key findings for this selection"]
    report += [f"- {plain_text(t)}: {plain_text(b)}" for t, b in cards] or ["- Selection too small to summarise reliably."]
    report += [f"- Whole population: {cards_overall}"]
    report += ["", "## Patient groups to prioritise (modifiable factor, ≥50 patients, above average)"]
    report += ([f"- {r['Patient group']}: {r['Hypertension prevalence (%)']:.0f}% of {r['Patients']:,} patients "
                f"– {r['Compared with average']}" for _, r in pri.iterrows()] if not pri.empty else ["- None above average."])
    report += ["", f"## Factors linked to hypertension after adjustment (full 5,000 patients, {OUTCOME_NAME})"]
    report += [f"- {i}: odds ratio {r['OR']:.2f} (95% CI {r['low']:.2f}–{r['high']:.2f})"
               for i, r in ors[sig].sort_values("OR", ascending=False).iterrows()]
    if nonsig:
        report += ["- Not significant after adjustment: " + ", ".join(nonsig)]
    report += ["", "## Limitations"] + [f"- {plain_text(x)}" for x in limitations]
    report += ["", "Educational, population-level tool only. It does not diagnose, predict or replace clinical "
                   "judgement for any individual patient."]

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button("⬇️ Key findings & limitations report (.md)", "\n".join(report).encode("utf-8"),
                           file_name=f"key_findings_report_{slug()}.md", mime="text/markdown", key="dl_report",
                           help="A short report of this page for your current definition and filters – opens in any text editor.")
    with d2:
        if not pri.empty:
            download_csv(pri, "priority_groups", "Priority groups (CSV)")
    with d3:
        download_csv(ors.reset_index(names="Factor").rename(columns={"OR": "Adjusted odds ratio", "low": "CI low",
                                                                     "high": "CI high", "p": "p-value"}).round(4),
                     "adjusted_odds_ratios", "Adjusted odds ratios (CSV)")

