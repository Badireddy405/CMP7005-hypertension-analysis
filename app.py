"""
Hypertension Patterns Explorer - CMP7005 PRAC1 (st20368075)

An educational, population-level decision-support dashboard for primary-care teams
(GPs, practice nurses, healthcare assistants and the practice's clinical lead / manager).
It is NOT a diagnostic tool and makes no predictions about individual patients.

Design principles (v2):
  * Headline first: every chart is followed by data-driven "Key Takeaways" that update with the filters;
    the longer "How To Read This Chart" guide is folded into an expander.
  * Colour carries meaning and stays consistent: the same entity always has the same colour
    (e.g. men = blue, women = orange, hypertension = red), and ordered categories use a light-to-dark
    ramp of one hue so "darker = higher risk level". Palette checked for colour-blind separation.
  * Different questions get different chart forms: donuts for part-of-a-whole, lines for trends across
    age, lollipops for ranking, bar charts / histograms / box plots for measurements, a heatmap for two factors, a sunburst for drill-down.

Run with:  streamlit run app.py
Requires:  hypertension_clean.csv (created by the preprocessing pipeline in the notebook)
"""
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from plotly.colors import sample_colorscale
from scipy.stats import mannwhitneyu
from statsmodels.stats.proportion import proportion_confint

st.set_page_config(page_title="Hypertension Patterns Explorer", page_icon="🩺", layout="wide")

DATA_PATH = "hypertension_clean.csv"
MIN_RELIABLE_N = 30      # groups smaller than this are flagged as unreliable

# ------------------------------------------------------------------ colour system
# Categorical slots (colour-blind checked). Each entity keeps its colour on every page.
BLUE, ORANGE, AQUA, YELLOW = "#257DE0", "#F47230", "#00B894", "#F2A600"
VIOLET, GREEN, RED, GREY = "#6A4CE2", "#008A17", "#EC4647", "#9C9C9C"
NEUTRAL = "#C9CED6"                                   # "no hypertension / below threshold"
SEX_COLOURS = {"Female": ORANGE, "Male": BLUE}
STATUS_COLOURS = {"Hypertension": RED, "No hypertension": NEUTRAL}
FAMILY_COLOURS = {"No": AQUA, "Yes": VIOLET}
SMOKING_COLOURS = {"Never": AQUA, "Former": YELLOW, "Current": RED}
STAGE_RAMP = ["#EC9A88", "#DE6450", "#B8382B", "#7F1D17"]   # one-hue ordinal ramp (validated)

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
    "Salt_Intake": "Salt Intake", "Physical_Activity": "Physical Activity",
    "Alcohol_Consumption": "Alcohol Consumption", "Smoking_Status": "Smoking Status",
    "Stress_Level": "Stress Level", "Family_History_HTN": "Family History of Hypertension",
    "BMI_Category": "BMI Category", "Waist_Risk": "Waist Circumference Risk (NICE, Sex-Specific)",
    "Glucose_Category": "Fasting Glucose Category", "Cholesterol_Category": "Total Cholesterol Category",
    "Sleep_Category": "Sleep Duration", "Age_Band": "Age Band", "Gender": "Sex",
}
# Each factor gets its own single-hue ramp: light = lower risk level, dark = higher risk level
FACTOR_RAMPS = {
    "Salt_Intake": "Oranges", "Physical_Activity": "Greens", "Alcohol_Consumption": "Purples",
    "Smoking_Status": "Reds", "Stress_Level": "RdPu", "Family_History_HTN": "BuPu",
    "BMI_Category": "Blues", "Waist_Risk": "Teal", "Glucose_Category": "YlOrBr",
    "Cholesterol_Category": "Burg", "Sleep_Category": "Mint", "Age_Band": "Blues", "Gender": "Greys",
}
MEASURES = {
    "BMI": "BMI (kg/m²)", "Waist_Circumference_cm": "Waist Circumference (cm)",
    "Fasting_Glucose_mg_dL": "Fasting Glucose (mg/dL)", "Cholesterol_mg_dL": "Total Cholesterol (mg/dL)",
    "Creatinine_mg_dL": "Creatinine (mg/dL)", "Sleep_Hours": "Sleep (hours per night)", "Age": "Age (years)",
}
MODIFIABLE = ["Salt_Intake", "Physical_Activity", "Alcohol_Consumption", "Smoking_Status", "Stress_Level",
              "BMI_Category", "Waist_Risk", "Glucose_Category", "Cholesterol_Category", "Sleep_Category"]
FACTOR_NOTES = {
    "Salt_Intake": "In the full dataset salt is the strongest modifiable factor, and its effect remains after adjusting for age, weight and other habits (see Key Findings).",
    "Physical_Activity": "'Light' activity tends to sit closer to 'Sedentary' than to 'Moderate', suggesting the benefit starts at moderate intensity.",
    "Alcohol_Consumption": "Blank alcohol records were treated as non-drinkers (see Population Overview › Data Decisions).",
    "Smoking_Status": "Crude smoking comparisons can be distorted by age – check the 'Smoking and Age' tab.",
    "Sleep_Category": "In the full dataset the sleep difference largely disappears after adjusting for age, so interpret with caution.",
}

# ------------------------------------------------------------------ page styling
st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1250px;}
  .hero {background: linear-gradient(120deg, #0E3D7E 0%, #1B64BE 60%, #257DE0 100%);
         border-radius: 14px; padding: 1.4rem 1.8rem; color: #FFFFFF; margin-bottom: 1.1rem;}
  .hero h1 {color: #FFFFFF; font-size: 2.1rem; margin: 0 0 .35rem 0; padding: 0;}
  .hero p {color: #DCE9FA; margin: 0; font-size: 1.02rem;}
  .hero .who {display: inline-block; background: rgba(255,255,255,.16); border-radius: 999px;
              padding: .15rem .75rem; font-size: .85rem; margin-bottom: .6rem; color: #FFFFFF;}
  .section-title {font-size: 1.35rem; font-weight: 700; margin: 1.6rem 0 .2rem 0; color: #1F2933;}
  .section-sub {color: #52606D; margin-bottom: .4rem;}
  .finding {border-radius: 12px; padding: 1rem 1.1rem; height: 100%;
            background: #F7F9FC; border-left: 5px solid var(--accent);}
  .finding .label {font-size: .85rem; color: #52606D; font-weight: 600; text-transform: uppercase; letter-spacing: .03em;}
  .finding .big {font-size: 2rem; font-weight: 700; color: #1F2933; line-height: 1.2;}
  .finding .note {font-size: .9rem; color: #3E4C59;}
  .summary {background: #EEF5FF; border-left: 5px solid #1B64BE; border-radius: 10px;
            padding: .75rem 1rem; margin: .2rem 0 .5rem 0; font-size: 1.02rem; color: #1F2933;}
  .summary .sel {font-size: .8rem; color: #52606D; margin-top: .3rem;}
  div[data-testid="stMetric"] {background: #F7F9FC; border-radius: 12px; padding: .8rem 1rem;}
</style>
""", unsafe_allow_html=True)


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


def ramp(factor: str, levels: list) -> dict:
    """Map each ordered level of a factor to a step of that factor's single-hue ramp (light → dark)."""
    order = [l for l in ORDERS.get(factor, levels) if l in levels] or levels
    pos = np.linspace(0.45, 0.92, len(order)) if len(order) > 1 else [0.75]
    return dict(zip(order, sample_colorscale(FACTOR_RAMPS.get(factor, "Blues"), list(pos))))


def pct(x: float) -> str:
    return f"{x:.0f}%"


def times(a: float, b: float) -> str:
    return f"{a / b:.1f}×" if b > 0 else "—"


def pts(x: float) -> str:
    """Signed percentage-point difference without '-0'."""
    r = int(round(x))
    return f"{r:+d}" if r != 0 else "0"


def style(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    """One consistent look for every chart: white surface, faint grid, readable fonts."""
    fig.update_layout(
        height=height, template="plotly_white", font=dict(size=13, color="#1F2933"),
        margin=dict(l=10, r=10, t=30, b=10), showlegend=legend,
        legend=dict(orientation="h", y=1.08, x=0, title_text=""),
        hoverlabel=dict(bgcolor="white", font_size=13),
    )
    fig.update_xaxes(showgrid=False, linecolor="#D9DEE5")
    fig.update_yaxes(gridcolor="#EEF1F5", zeroline=False)
    return fig


def section(title: str, subtitle: str | None = None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def insights_s(summary: str | None, points: list, how_to_read: str, caution: str | None = None):
    """Positional wrapper: summary first, then the same arguments as insights()."""
    insights(points, how_to_read, caution, summary=summary)


def summary_line(text: str):
    """1–2 sentence, filter-aware summary shown directly under a chart (**bold** markdown → HTML)."""
    html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    st.markdown(f'<div class="summary">📝 {html}<div class="sel">Based on: {SELECTION}, '
                f'{len(df):,} patients, BP {OUTCOME_NAME}</div></div>', unsafe_allow_html=True)


def insights(points: list, how_to_read: str, caution: str | None = None, summary: str | None = None):
    """Headline first: a short dynamic summary under the chart; detail and reading guide one click away."""
    if summary:
        summary_line(summary)
    with st.expander("💡 More Detail and How To Read This Chart"):
        if points:
            st.markdown("**Key Takeaways**\n" + "\n".join(f"- {p}" for p in points))
        st.markdown("**How to read it:** " + how_to_read)
        if caution:
            st.caption(f"⚠️ {caution}")


def hero(title: str, subtitle: str, who: str):
    st.markdown(f'<div class="hero"><span class="who">{who}</span><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def finding_card(col, icon: str, label: str, big: str, note: str, accent: str):
    col.markdown(f'<div class="finding" style="--accent:{accent}"><div class="label">{icon} {label}</div>'
                 f'<div class="big">{big}</div><div class="note">{note}</div></div>', unsafe_allow_html=True)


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
        label = FACTOR_LABELS.get(var, var).replace(" of Hypertension", "")
        names.append(f"{label}: {level} (vs {ref})")
    out.index = names
    return out.sort_values("OR")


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
page = st.sidebar.radio("Section", ["1. Population Overview", "2. Explore Risk Factors",
                                    "3. Key Findings & Actions"])

st.sidebar.markdown("---")
st.sidebar.subheader("Hypertension Definition")
definition = st.sidebar.radio(
    "Count a patient as hypertensive if BP is…",
    ["≥130/80 (dataset label, US ACC/AHA)", "≥140/90 (NICE NG136, UK)"],
    help="The dataset's label uses the US threshold. UK primary care follows NICE (140/90).")
OUTCOME = "HTN" if definition.startswith("≥130") else "HTN_NICE"
OUTCOME_NAME = "≥130/80 (US)" if OUTCOME == "HTN" else "≥140/90 (NICE, UK)"

st.sidebar.markdown("---")
st.sidebar.subheader("Filter the Population")
age_range = st.sidebar.slider("Age (years)", 18, 90, (18, 90))
sexes = st.sidebar.multiselect("Sex", ["Female", "Male"], default=["Female", "Male"])
fam = st.sidebar.multiselect("Family history of hypertension", ["No", "Yes"], default=["No", "Yes"])

df = data[data["Age"].between(*age_range) & data["Gender"].isin(sexes) & data["Family_History_HTN"].isin(fam)]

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

if df.empty:
    st.warning("No patients match these filters. Widen the age range or select at least one sex and family-history option.")
    st.stop()

rate = df[OUTCOME].mean() * 100
STATUS = np.where(df[OUTCOME] == 1, "Hypertension", "No hypertension")
base_caption = (f"Hypertension defined as BP {OUTCOME_NAME} · Selection: {SELECTION} "
                f"({len(df):,} of {len(data):,} patients) · Average prevalence in selection: {rate:.1f}%")


def kpi_row():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients Selected", f"{len(df):,}")
    c2.metric("Hypertension Prevalence", f"{rate:.1f}%", help=f"{int(df[OUTCOME].sum()):,} patients")
    c3.metric("Age Range", f"{df['Age'].min():.0f}–{df['Age'].max():.0f}", help=f"Median {df['Age'].median():.0f} years")
    c4.metric("Female / Male", f"{(df['Gender'] == 'Female').mean():.0%} / {(df['Gender'] == 'Male').mean():.0%}")


# ================================================================== PAGE 1 – OVERVIEW
if page.startswith("1"):
    hero("Our Patient Population",
         "How many patients have hypertension, who carries most of it, and which risk factors are common. "
         "Use it to decide who to invite for BP checks first.",
         "👩‍⚕️ For GPs and Practice Nurses")
    kpi_row()
    st.caption(base_caption)

    if OUTCOME == "HTN":
        st.info(f"**Definition Matters:** {df['HTN'].mean() * 100:.0f}% of this selection meet the dataset's US threshold "
                f"(130/80), but only **{df['HTN_NICE'].mean() * 100:.0f}%** meet the UK NICE threshold (140/90). "
                "Switch the definition in the sidebar to compare.")

    # ---------- Charts 1 + 2: two donuts (part-of-a-whole questions)
    section("1. How Much Hypertension Is There, and How Severe?",
            "Two parts-of-a-whole views of the same patients: the overall split, then the blood-pressure stages.")
    c1, c2 = st.columns(2)

    status = pd.Series(STATUS).value_counts().reindex(["Hypertension", "No hypertension"], fill_value=0)
    fig = go.Figure(go.Pie(labels=status.index, values=status.values, hole=0.62, sort=False,
                           marker=dict(colors=[STATUS_COLOURS[k] for k in status.index], line=dict(color="white", width=2)),
                           textinfo="percent", hovertemplate="%{label}: %{value:,} patients (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{rate:.0f}%</b><br>hypertensive", showarrow=False, font=dict(size=18))
    fig.update_layout(title=dict(text="Hypertension Status", x=0.5, xanchor="center"),
                      legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
    c1.plotly_chart(style(fig, 400).update_layout(legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"), margin=dict(t=50)), width="stretch")

    stage_col = "BP_Category" if OUTCOME == "HTN" else "NICE_Stage"
    if OUTCOME == "HTN":
        stage_order = ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"]
        stage_colours = [NEUTRAL, STAGE_RAMP[0], STAGE_RAMP[1], STAGE_RAMP[3]]
    else:
        stage_order = ["Below NICE threshold", "Stage 1", "Stage 2", "Severe"]
        stage_colours = [NEUTRAL, STAGE_RAMP[1], STAGE_RAMP[2], STAGE_RAMP[3]]
    stages = df[stage_col].value_counts().reindex(stage_order, fill_value=0)
    fig = go.Figure(go.Pie(labels=stages.index, values=stages.values, hole=0.62, sort=False, direction="clockwise",
                           marker=dict(colors=stage_colours, line=dict(color="white", width=2)),
                           textinfo="percent", hovertemplate="%{label}: %{value:,} patients (%{percent})<extra></extra>"))
    fig.add_annotation(text="<b>BP stage</b><br>" + ("US ACC/AHA" if OUTCOME == "HTN" else "UK NICE"),
                       showarrow=False, font=dict(size=15))
    fig.update_layout(title=dict(text="Blood-Pressure Stages", x=0.5, xanchor="center"),
                      legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
    c2.plotly_chart(style(fig, 400).update_layout(legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"), margin=dict(t=50)), width="stretch")

    share = stages / stages.sum() * 100
    if OUTCOME == "HTN":
        s1 = int(stages["Stage 1 Hypertension"])
        pts1 = [f"**{pct(rate)}** of the selection meet the dataset's hypertension label; "
                f"**{pct(share['Elevated'])}** more are 'Elevated' – the group to watch before BP escalates.",
                f"All **{s1:,}** 'Stage 1' patients (130–139/80–89) are **below the UK NICE threshold** – "
                "a UK GP would not diagnose them, which is why the definition switch matters."]
    else:
        pts1 = [f"**{int(stages.iloc[1:].sum()):,}** patients (**{pct(100 - share.iloc[0])}**) reach the NICE threshold of 140/90.",
                f"Of these, **{int(stages['Stage 2']):,}** are Stage 2 and **{int(stages['Severe']):,}** are severe (≥180/120)."]
    htn_stages = stages.iloc[2:] if OUTCOME == "HTN" else stages.iloc[1:]
    top_stage = htn_stages.idxmax() if htn_stages.sum() else None
    s_text = (f"**{pct(rate)}** of the {len(df):,} selected patients ({int(df[OUTCOME].sum()):,} people) have hypertension"
              + (f", and most of them are in **{top_stage}** ({pct(share[top_stage])} of the selection)." if top_stage else "."))
    insights_s(s_text, pts1,
             "Each **ring** is the whole selection. **Left:** the red slice is the share with hypertension under the chosen "
             "definition. **Right:** the same patients split into blood-pressure stages; darker red = more severe, grey = "
             "not hypertensive. Hover over a slice for the number of patients.",
             "Stages come from a single clinic reading; NICE requires confirmation by home or ambulatory monitoring.")

    # ---------- Chart 3: age x sex trend (line chart)
    section("2. Who Has Hypertension? Prevalence by Age Group and Sex",
            "Lines show the trend across age; the shaded band is the 95% confidence interval.")
    t = in_order(prevalence(df, ["Age_Band", "Gender"], OUTCOME), "Age_Band")
    fig = go.Figure()
    for sex in [s for s in ["Female", "Male"] if s in set(t["Gender"])]:
        s = t[t["Gender"] == sex]
        colour = SEX_COLOURS[sex]
        fig.add_trace(go.Scatter(x=list(s["Age_Band"]) + list(s["Age_Band"])[::-1],
                                 y=list(s["ci_high"]) + list(s["ci_low"])[::-1], fill="toself",
                                 fillcolor=colour, opacity=0.12, line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=s["Age_Band"], y=s["Prevalence (%)"], name=sex, mode="lines+markers+text",
                                 line=dict(color=colour, width=3), marker=dict(size=10, line=dict(color="white", width=2)),
                                 text=s["Prevalence (%)"].round(0).astype(int).astype(str) + "%",
                                 textposition="top center", textfont=dict(color="#1F2933"),
                                 customdata=s["Patients"],
                                 hovertemplate=f"{sex}, %{{x}}: %{{y:.1f}}% (n=%{{customdata}})<extra></extra>"))
    fig.update_xaxes(categoryorder="array", categoryarray=ORDERS["Age_Band"], title="Age Group (years)")
    fig.update_yaxes(range=[0, 100], title="Patients With Hypertension (%)")
    st.plotly_chart(style(fig, 430), width="stretch")

    by_age = in_order(prevalence(df, "Age_Band", OUTCOME), "Age_Band")
    points = []
    if len(by_age) >= 2:
        first, last = by_age.iloc[0], by_age.iloc[-1]
        ratio_txt = (f" – **{times(last['Prevalence (%)'], first['Prevalence (%)'])}** the rate of the youngest group"
                     if first["Prevalence (%)"] >= 5 else "")
        points.append(f"Prevalence {'rises' if last['Prevalence (%)'] > first['Prevalence (%)'] else 'changes'} from "
                      f"**{pct(first['Prevalence (%)'])}** in the {first['Age_Band']} group "
                      f"to **{pct(last['Prevalence (%)'])}** in the {last['Age_Band']} group{ratio_txt}.")
    if set(t["Gender"]) == {"Female", "Male"}:
        wide = t.pivot(index="Age_Band", columns="Gender", values="Prevalence (%)").dropna()
        sex_all = prevalence(df, "Gender", OUTCOME).set_index("Gender")["Prevalence (%)"]
        higher = int((wide["Male"] > wide["Female"]).sum())
        points.append(f"Overall, **men {pct(sex_all['Male'])}** vs **women {pct(sex_all['Female'])}**; men are higher "
                      f"in **{higher} of {len(wide)}** age groups.")
        young = [x for x in wide.index if x in ("18-29", "30-39")]
        if young and wide.loc[young, "Female"].min() >= 5:
            r = (wide.loc[young, "Male"] / wide.loc[young, "Female"]).max()
            if r >= 1.5:
                points.append(f"Under 40, men have up to **{r:.1f}×** the female rate – young men are easily missed, "
                              "while women's BP tends to catch up after menopause (the lines converge).")
    else:
        points.append(f"Only **{sexes[0].lower()}s** are selected, so men and women cannot be compared.")
    small = t[t["Patients"] < MIN_RELIABLE_N]
    s_text = ""
    if len(by_age) >= 2:
        s_text = (f"Hypertension rises with age, from **{pct(by_age.iloc[0]['Prevalence (%)'])}** at "
                  f"{by_age.iloc[0]['Age_Band']} to **{pct(by_age.iloc[-1]['Prevalence (%)'])}** at {by_age.iloc[-1]['Age_Band']}.")
    if set(t["Gender"]) == {"Female", "Male"} and len(wide) >= 2:
        g0 = wide["Male"].iloc[0] - wide["Female"].iloc[0]
        g1 = wide["Male"].iloc[-1] - wide["Female"].iloc[-1]
        s_text += (f" Men are higher in **{higher} of {len(wide)}** age groups, and the gap "
                   f"{'**narrows**' if abs(g1) < abs(g0) else '**widens**'} from {pts(g0)} to {pts(g1)} points with age.")
    elif len(sexes) == 1:
        s_text += f" Only {sexes[0].lower()}s are selected, so the sexes cannot be compared."
    insights_s(s_text or None, points,
             "Each line is one sex (**blue = men, orange = women**); each dot is an age group, labelled with the % of "
             "patients in that group who have hypertension. The **shaded band** is the 95% confidence interval – a wide "
             "band means few patients and an uncertain estimate. Lines that **come together** mean the sex gap is closing.",
             f"{len(small)} point(s) are based on fewer than {MIN_RELIABLE_N} patients." if not small.empty else None)

    # ---------- Chart 4: risk-factor profile (lollipop)
    section("3. How Common Is Each Risk Factor?",
            "Dot position = how common the factor is; dot colour = how much hypertension there is among those patients.")
    profile_items = [
        ("High or very high salt", df["Salt_Intake"].isin(["High", "Very High"]), None),
        ("Obese (BMI ≥30)", df["BMI"] >= 30, None),
        ("Sedentary", df["Physical_Activity"] == "Sedentary", None),
        ("Current smoker", df["Smoking_Status"] == "Current", None),
        ("Heavy alcohol", df["Alcohol_Consumption"] == "Heavy", None),
        ("Impaired / diabetic-range glucose", df["Glucose_Category"] != "Normal", None),
        ("Family history of hypertension", df["Family_History_HTN"] == "Yes", "fam"),
    ]
    rows = []
    for label, mask, kind in profile_items:
        if kind == "fam" and len(fam) == 1:
            continue                     # 0% or 100% by construction when filtered on it
        sub = df[mask]
        rows.append({"Characteristic": label, "% of patients": mask.mean() * 100, "Patients": int(mask.sum()),
                     "Prevalence among them (%)": sub[OUTCOME].mean() * 100 if len(sub) else np.nan})
    profile = pd.DataFrame(rows).sort_values("% of patients")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.repeat(profile["% of patients"].values, 3) * np.tile([0, 1, np.nan], len(profile)),
                             y=np.repeat(profile["Characteristic"].values, 3), mode="lines",
                             line=dict(color="#D3D9E1", width=3), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=profile["% of patients"], y=profile["Characteristic"], mode="markers+text",
                             marker=dict(size=20, color=profile["Prevalence among them (%)"], colorscale="Reds",
                                         cmin=0, cmax=70, line=dict(color="white", width=2),
                                         colorbar=dict(title="HTN among<br>them (%)", thickness=12)),
                             text=profile["% of patients"].round(0).astype(int).astype(str) + "%",
                             textposition="middle right", textfont=dict(color="#1F2933"), showlegend=False,
                             customdata=np.stack([profile["Patients"], profile["Prevalence among them (%)"]], axis=1),
                             hovertemplate="%{y}: %{x:.1f}% of patients (n=%{customdata[0]})"
                                           "<br>Hypertension among them: %{customdata[1]:.1f}%<extra></extra>"))
    fig.update_xaxes(range=[0, max(60, profile["% of patients"].max() + 12)], title="Selected Patients With This Risk Factor (%)",
                     showgrid=True, gridcolor="#EEF1F5")
    fig.update_yaxes(title="")
    st.plotly_chart(style(fig, 400, legend=False), width="stretch")

    top = profile.sort_values("% of patients", ascending=False).head(3)
    hot = profile.dropna().sort_values("Prevalence among them (%)", ascending=False).iloc[0]
    points = ["The most common risk factors are " + ", ".join(
                  f"**{r['Characteristic']} ({pct(r['% of patients'])})**" for _, r in top.iterrows()) + ".",
              f"Among patients with **{hot['Characteristic']}**, **{pct(hot['Prevalence among them (%)'])}** "
              f"have hypertension, compared with {pct(rate)} on average – the darkest dot."]
    if len(fam) == 1:
        points.append("Family history is hidden because the selection is filtered on it (it would show 0% or 100%).")
    first_rf = top.iloc[0]
    s_text = (f"**{first_rf['Characteristic']}** is the most common risk factor ({pct(first_rf['% of patients'])} of patients), "
              f"while **{hot['Characteristic']}** carries the most hypertension: {pct(hot['Prevalence among them (%)'])} "
              f"of those patients vs {pct(rate)} on average.")
    insights_s(s_text, points,
             "Each **line ends in a dot at the % of patients who have that risk factor** – this is how common the "
             "factor is, **not** the hypertension rate. The **dot colour** shows hypertension among those patients: "
             "darker red = more hypertension. A long line with a dark dot = a common factor with high risk, the best "
             "target for population-level advice.")

    with st.expander("📋 Data Quality and Preprocessing Decisions – What Clinicians Should Know"):
        st.markdown("""
- **5,000 anonymised adults**, no duplicate records, all values clinically plausible.
- **The hypertension label is defined by BP alone**, using the US threshold (≥130/80). Blood-pressure readings are
  therefore *not* treated as risk factors; they describe the outcome.
- **Alcohol – why blanks became "non-drinkers":** 1,368 patients (27%) left alcohol blank, and the form only offered
  Occasional, Moderate or Heavy – there was no option for people who do not drink. The blank group also had the
  **lowest hypertension rate (29%)**, below every drinking group, just as non-drinkers would.
- **Alcohol – checked, not assumed:** dropping these patients gave almost the same results (heavy drinking 2.29 vs
  2.33 times the odds), whereas filling the blanks with the most common answer would have exaggerated the effect of
  heavy drinking (2.66). Some blanks may still be drinkers who preferred not to answer.
- **Other gaps (≤4% per variable)** were filled with the median for the patient's sex and age group.
- **Lifestyle data are self-reported** and the data are a single snapshot: patterns show *association*, not cause.
- Units are as recorded (glucose and cholesterol in mg/dL). Categories use NHS/NICE/WHO thresholds converted to mg/dL.
""")


# ================================================================== PAGE 2 – EXPLORE
elif page.startswith("2"):
    hero("Explore Risk Factors",
         "Which patients are most at risk, and why? Compare one factor, two factors together, health measurements, "
         "accumulated risk and smoking at the same age. Use it to decide which lifestyle advice to give, and to whom.",
         "🩺 For GPs and Practice Nurses")
    st.caption(base_caption)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📊 One Factor", "🔲 Two Factors Together", "📏 Health Measurements",
                                                  "📈 Risk Factors Add Up", "🚬 Smoking and Age", "🌐 Drill-Down View"])

    # ---------- Tab 1: one factor (bars in that factor's own colour ramp)
    with tab1:
        factor = st.selectbox("Choose a factor", list(FACTOR_LABELS), format_func=FACTOR_LABELS.get)
        t = in_order(prevalence(df, factor, OUTCOME), factor)
        cmap = ramp(factor, list(t[factor]))
        fig = go.Figure(go.Bar(
            x=t[factor], y=t["Prevalence (%)"], marker=dict(color=[cmap[v] for v in t[factor]], cornerradius=6),
            error_y=dict(type="data", symmetric=False, array=t["ci_high"] - t["Prevalence (%)"],
                         arrayminus=t["Prevalence (%)"] - t["ci_low"], color="#52606D", thickness=1.3, width=6),
            text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%", textposition="outside",
            textfont=dict(color="#1F2933"), cliponaxis=False, customdata=t["Patients"],
            hovertemplate="%{x}: %{y:.1f}% (n=%{customdata})<extra></extra>"))
        fig.add_hline(y=rate, line_dash="dash", line_color=GREY,
                      annotation_text=f"selection average {rate:.0f}%", annotation_position="top left")
        fig.update_xaxes(type="category", title=FACTOR_LABELS[factor])
        fig.update_yaxes(range=[0, 100], title="Patients With Hypertension (%)")
        st.plotly_chart(style(fig, 430, legend=False), width="stretch")

        name = FACTOR_LABELS[factor].lower()
        if len(t) < 2:
            points = [f"Only one {name} group is present in this selection, so no comparison is possible."]
        else:
            lo_r = t.loc[t["Prevalence (%)"].idxmin()]
            hi_r = t.loc[t["Prevalence (%)"].idxmax()]
            diff = hi_r["Prevalence (%)"] - lo_r["Prevalence (%)"]
            points = [f"Highest: **{hi_r[factor]}** – {pct(hi_r['Prevalence (%)'])} ({int(hi_r['Patients'])} patients). "
                      f"Lowest: **{lo_r[factor]}** – {pct(lo_r['Prevalence (%)'])} ({int(lo_r['Patients'])} patients): "
                      f"a gap of **{diff:.0f} percentage points** ({times(hi_r['Prevalence (%)'], lo_r['Prevalence (%)'])} the rate)."]
            if hi_r["ci_low"] > lo_r["ci_high"]:
                points.append("The confidence intervals of these two groups **do not overlap**, so the difference is "
                              "unlikely to be due to chance.")
            else:
                points.append("The confidence intervals **overlap**, so this difference could be due to chance in this selection.")
            vals = t["Prevalence (%)"].tolist()
            if factor in ORDERS and len(vals) >= 3:
                if all(b >= a for a, b in zip(vals, vals[1:])):
                    points.append("Prevalence **rises at every step** from left to right – a dose-response pattern.")
                elif all(b <= a for a, b in zip(vals, vals[1:])):
                    points.append("Prevalence **falls at every step** from left to right.")
        if factor in FACTOR_NOTES:
            points.append(FACTOR_NOTES[factor])
        small = t[t["Patients"] < MIN_RELIABLE_N]
        s_text = points[0] if len(t) < 2 else (
            f"For {name}, **{hi_r[factor]}** has the highest prevalence ({pct(hi_r['Prevalence (%)'])}) and "
            f"**{lo_r[factor]}** the lowest ({pct(lo_r['Prevalence (%)'])}): a {diff:.0f}-point gap that "
            + ("is **unlikely to be due to chance**." if hi_r["ci_low"] > lo_r["ci_high"] else "**could be due to chance** in this selection."))
        insights_s(s_text, points,
                 "Each bar is one group of the chosen factor, ordered from lower to higher risk; **darker shade = higher "
                 "risk level**. The **bar height and label** show the % of patients in that group with hypertension. The "
                 "**thin black lines** are 95% confidence intervals: short = reliable, long = uncertain. The **dashed "
                 "line** is the average for the whole selection.",
                 ("Small groups: " + ", ".join(f"{r[factor]} (n={int(r['Patients'])})" for _, r in small.iterrows())
                  + " – treat these percentages with caution.") if not small.empty else None)
        with st.expander("Show the numbers as a table"):
            st.dataframe(t[[factor, "Patients", "Hypertensive", "Prevalence (%)"]].round(1), hide_index=True, width="stretch")

    # ---------- Tab 2: two factors (heatmap)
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
                                   colorscale="Purples", zmin=0, zmax=80, xgap=3, ygap=3,
                                   colorbar=dict(title="Prevalence %", thickness=12),
                                   hovertemplate=f"{FACTOR_LABELS[f1]}: %{{y}}<br>{FACTOR_LABELS[f2]}: %{{x}}"
                                                 "<br>Prevalence: %{z:.1f}%<extra></extra>"))
        fig.update_layout(xaxis_title=FACTOR_LABELS[f2], yaxis_title=FACTOR_LABELS[f1])
        st.plotly_chart(style(fig, 460, legend=False), width="stretch")

        reliable = t[t["Patients"] >= MIN_RELIABLE_N]
        if len(reliable) >= 2:
            hi_c = reliable.loc[reliable["Prevalence (%)"].idxmax()]
            lo_c = reliable.loc[reliable["Prevalence (%)"].idxmin()]
            points = [f"Highest (cells with ≥{MIN_RELIABLE_N} patients): **{hi_c[f1]} {FACTOR_LABELS[f1].lower()} + "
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
        s_text = (f"The highest-risk combination is **{hi_c[f1]} {FACTOR_LABELS[f1].lower()} with {hi_c[f2]} "
                  f"{FACTOR_LABELS[f2].lower()}** ({pct(hi_c['Prevalence (%)'])}), compared with "
                  f"{pct(lo_c['Prevalence (%)'])} for the lowest-risk combination, a "
                  f"{hi_c['Prevalence (%)'] - lo_c['Prevalence (%)']:.0f}-point difference."
                  if len(reliable) >= 2 else points[0])
        insights_s(s_text, points,
                 "Rows are one factor and columns another. Each square shows the **% with hypertension** and the "
                 "**number of patients (n)** with that combination. **Darker purple = higher prevalence.** Reading down a "
                 "column shows the effect of the row factor; reading across a row shows the column factor.",
                 f"{n_small} of {len(t)} squares have fewer than {MIN_RELIABLE_N} patients – do not over-interpret them."
                 if n_small else None)

    # ---------- Tab 3: health measurements (common chart types: bar of averages, histogram, box plot)
    with tab3:
        a, b = st.columns([2, 1])
        measure = a.selectbox("Choose a measurement", list(MEASURES), format_func=MEASURES.get)
        split_sex = b.toggle("Split by sex", value=False, disabled=df["Gender"].nunique() < 2)
        chart_type = st.radio("Chart type", ["Bar Chart (Averages)", "Histogram", "Box Plot"], horizontal=True)
        plot_df = df.assign(Status=STATUS)
        status_order = ["No hypertension", "Hypertension"]
        x_col = "Gender" if split_sex else "Status"

        if chart_type == "Bar Chart (Averages)":
            by = ["Gender", "Status"] if split_sex else ["Status"]
            avg = plot_df.groupby(by, observed=True)[measure].agg(["mean", "count"]).reset_index()
            fig = px.bar(avg, x=x_col, y="mean", color="Status", barmode="group",
                         color_discrete_map=STATUS_COLOURS, text=avg["mean"].round(1),
                         category_orders={"Status": status_order, "Gender": ["Female", "Male"]},
                         hover_data={"count": True}, labels={"mean": f"Average {MEASURES[measure]}", "Status": "",
                                                             "Gender": "Sex", "count": "Patients"})
            fig.update_traces(textposition="outside", cliponaxis=False, marker_cornerradius=6, textfont_color="#1F2933")
            fig.update_yaxes(range=[0, avg["mean"].max() * 1.2])
            fig.update_layout(bargap=0.45, bargroupgap=0.08)
            how = ("Each **bar** is the **average (mean)** value of the measurement in a group. **Red = hypertension, "
                   "grey = no hypertension.** The label on top is the exact average. Turn on **Split by sex** to compare "
                   "men and women.")
        elif chart_type == "Histogram":
            fig = px.histogram(plot_df, x=measure, color="Status", barmode="overlay", nbins=35, opacity=0.65,
                               histnorm="percent", facet_col="Gender" if split_sex else None,
                               color_discrete_map=STATUS_COLOURS,
                               category_orders={"Status": status_order, "Gender": ["Female", "Male"]},
                               labels={measure: MEASURES[measure], "Status": ""})
            fig.update_yaxes(title_text="Patients in group (%)")
            fig.for_each_annotation(lambda an: an.update(text=an.text.replace("Gender=", "")))
            how = ("Each **bar** shows the **% of patients in a group** whose value falls in that range, so groups of "
                   "different sizes can be compared. **Red = hypertension, grey = no hypertension.** If the red bars sit "
                   "further to the right, patients with hypertension tend to have higher values.")
        else:
            fig = px.box(plot_df, x=x_col, y=measure, color="Status", color_discrete_map=STATUS_COLOURS, points=False,
                         category_orders={"Status": status_order, "Gender": ["Female", "Male"]},
                         labels={measure: MEASURES[measure], "Status": "", "Gender": "Sex"})
            fig.update_layout(boxmode="group")
            how = ("Each **box** holds the **middle 50% of patients**; the line inside is the **median** and the whiskers "
                   "show the usual range. **Red = hypertension, grey = no hypertension.** If the red box sits higher, "
                   "patients with hypertension tend to have higher values.")
        st.plotly_chart(style(fig, 450), width="stretch")

        yes = plot_df.loc[plot_df["Status"] == "Hypertension", measure]
        no = plot_df.loc[plot_df["Status"] == "No hypertension", measure]
        points = []
        if len(yes) >= MIN_RELIABLE_N and len(no) >= MIN_RELIABLE_N:
            p = mannwhitneyu(yes, no).pvalue
            unit = MEASURES[measure].split("(")[-1].rstrip(")")
            points.append(f"Median {MEASURES[measure].split(' (')[0]}: **{yes.median():.1f}** with hypertension vs "
                          f"**{no.median():.1f}** without (difference **{yes.median() - no.median():+.1f} {unit}**).")
            points.append("Mann-Whitney test: the two distributions " +
                          (f"**differ significantly** (p {'< 0.001' if p < 0.001 else f'= {p:.3f}'})."
                           if p < 0.05 else f"do **not** differ significantly (p = {p:.2f})."))
            overlap = ((no >= yes.quantile(0.25)) & (no <= yes.quantile(0.75))).mean() * 100
            points.append(f"**{overlap:.0f}%** of patients without hypertension fall inside the middle half of the "
                          "hypertensive group – the two groups overlap a lot, so this measurement alone cannot separate patients.")
            use_mean = chart_type.startswith("Bar")
            stat_name = "an average" if use_mean else "a median"
            y_stat, n_stat = (yes.mean(), no.mean()) if use_mean else (yes.median(), no.median())
            s_text = (f"Patients with hypertension have {stat_name} {MEASURES[measure].split(' (')[0]} of **{y_stat:.1f}** vs "
                      f"**{n_stat:.1f}** without ({y_stat - n_stat:+.1f} {unit}); the difference is "
                      + ("**statistically significant**" if p < 0.05 else "**not statistically significant**")
                      + ", but the two groups still overlap a lot.")
        else:
            points.append("One of the two groups is too small in this selection for a reliable comparison.")
            s_text = points[-1]
        insights_s(s_text, points, how,
                   "Gaps up to 4% were filled with the median for the patient's sex and age group.")

    # ---------- Tab 4: risk factors add up
    with tab4:
        st.markdown("**Modifiable risk factors counted:** high/very high salt · sedentary · BMI ≥30 · heavy alcohol · current smoker")
        t = in_order(prevalence(df, ["Risk_Factors", "Family_History_HTN"], OUTCOME), "Risk_Factors")
        fig = px.bar(t, x="Risk_Factors", y="Prevalence (%)", color="Family_History_HTN", barmode="group",
                     category_orders=ORDERS, color_discrete_map=FAMILY_COLOURS,
                     text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%", hover_data={"Patients": True},
                     labels={"Risk_Factors": "Number of Modifiable Risk Factors", "Family_History_HTN": "Family history"})
        fig.update_traces(textposition="outside", cliponaxis=False, marker_cornerradius=6, textfont_color="#1F2933")
        fig.update_xaxes(type="category", title="Number of Modifiable Risk Factors (0 to 3+)")
        fig.update_yaxes(range=[0, 100], title="Patients With Hypertension (%)")
        fig.update_layout(bargap=0.25, bargroupgap=0.08, legend_title_text="Family history:")
        fig.for_each_trace(lambda tr: tr.update(name=f"Family history: {tr.name}"))
        st.plotly_chart(style(fig, 430), width="stretch")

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
            if "3+" in w.index and "0" in w.index and w.loc["3+", "No"] > w.loc["0", "Yes"]:
                points.append(f"Patients with **3+ lifestyle factors but no family history** ({pct(w.loc['3+', 'No'])}) are higher "
                              f"than those **with family history but no lifestyle factors** ({pct(w.loc['0', 'Yes'])}) – "
                              "lifestyle outweighs inheritance here.")
        points.append("**Action:** a simple count of these five yes/no questions can help staff decide whom to invite for a BP check first.")
        small = t[t["Patients"] < MIN_RELIABLE_N]
        rf_all = in_order(prevalence(df, "Risk_Factors", OUTCOME), "Risk_Factors").set_index("Risk_Factors")["Prevalence (%)"]
        s_text = (f"Hypertension climbs from **{pct(rf_all.iloc[0])}** with {rf_all.index[0]} modifiable risk factors to "
                  f"**{pct(rf_all.iloc[-1])}** with {rf_all.index[-1]}, so each extra factor adds risk"
                  + (", and family history adds more on top at every level." if set(t["Family_History_HTN"]) == {"No", "Yes"}
                     else ".")) if len(rf_all) >= 2 else "Only one risk-factor level is present in this selection."
        insights_s(s_text, points,
                 "The x-axis is **how many of the five modifiable risk factors** a patient has. **Aqua = no family history, "
                 "violet = family history.** The height and label show the % with hypertension.",
                 f"{len(small)} bar(s) are based on fewer than {MIN_RELIABLE_N} patients." if not small.empty else None)

    # ---------- Tab 5: smoking and age
    with tab5:
        st.markdown("Does smoking history look different once we compare patients **of the same age**?")
        c1, c2 = st.columns(2)
        t = in_order(prevalence(df, "Smoking_Status", OUTCOME), "Smoking_Status")
        ages = df.groupby("Smoking_Status")["Age"].mean()
        fig = px.bar(t, x="Smoking_Status", y="Prevalence (%)", category_orders=ORDERS, color="Smoking_Status",
                     color_discrete_map=SMOKING_COLOURS, text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%",
                     title="A. Crude Prevalence (All Ages Mixed)", hover_data={"Patients": True},
                     labels={"Smoking_Status": "Smoking Status"})
        fig.update_traces(textposition="outside", cliponaxis=False, marker_cornerradius=6, textfont_color="#1F2933")
        fig.update_yaxes(range=[0, 100], title="Patients With Hypertension (%)")
        c1.plotly_chart(style(fig, 390, legend=False), width="stretch")
        c1.caption("Mean age – " + " · ".join(f"{k}: {ages[k]:.0f} y" for k in ORDERS["Smoking_Status"] if k in ages))
        t2 = in_order(prevalence(df, ["Age_Band", "Smoking_Status"], OUTCOME), "Age_Band")
        fig = px.line(t2, x="Age_Band", y="Prevalence (%)", color="Smoking_Status", markers=True, category_orders=ORDERS,
                      color_discrete_map=SMOKING_COLOURS, title="B. Prevalence Within Each Age Group",
                      hover_data={"Patients": True}, labels={"Age_Band": "Age Group", "Smoking_Status": "Smoking"})
        fig.update_traces(line_width=3, marker_size=9)
        fig.update_yaxes(range=[0, 100], title="Patients With Hypertension (%)")
        c2.plotly_chart(style(fig, 390), width="stretch")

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
        if "Current" in std and "Never" in std:
            points.append(f"Current smokers vs never-smokers of the same age: **{pts(std['Current'] - std['Never'])} points**.")
        small = t2[t2["Patients"] < MIN_RELIABLE_N]
        if {"Former", "Never"} <= set(std) and {"Former", "Never"} <= set(crude.index):
            cg, ag = crude["Former"] - crude["Never"], std["Former"] - std["Never"]
            s_text = (f"Former smokers look {pts(cg)} points different from never-smokers when all ages are mixed, but only "
                      f"**{pts(ag)} points** once patients of the same age are compared"
                      + (", so **age explains most of the gap**." if abs(ag) < abs(cg) else "."))
        else:
            s_text = points[0]
        insights_s(s_text, points,
                 "**Chart A** compares smoking groups directly, with all ages mixed together. **Chart B** compares the same "
                 "groups **within each age group**, so like is compared with like (**aqua = never, yellow = former, red = "
                 "current**). If the gap in A shrinks in B, age – not smoking history – was driving it.",
                 f"{len(small)} point(s) in chart B are based on fewer than {MIN_RELIABLE_N} patients." if not small.empty else None)

    # ---------- Tab 6: drill-down sunburst – NEW
    with tab6:
        st.markdown("Click a segment to **zoom in** on that group; click the centre to zoom back out.")
        third = st.selectbox("Outer ring", MODIFIABLE,
                             format_func=FACTOR_LABELS.get)
        g = df.groupby(["Gender", "Age_Band", third], observed=True)[OUTCOME].agg(["size", "mean"]).reset_index()
        g["Prevalence (%)"] = g["mean"] * 100
        fig = px.sunburst(g, path=["Gender", "Age_Band", third], values="size", color="Prevalence (%)",
                          color_continuous_scale="Reds", range_color=[0, 80],
                          hover_data={"size": True, "Prevalence (%)": ":.1f"})
        fig.update_traces(insidetextorientation="radial", marker_line=dict(color="white", width=1.5),
                          hovertemplate="<b>%{label}</b><br>Patients: %{value}<br>Hypertension: %{color:.1f}%<extra></extra>")
        fig.update_layout(coloraxis_colorbar=dict(title="Prevalence %", thickness=12))
        st.plotly_chart(style(fig, 620, legend=False), width="stretch")

        top_g = g[g["size"] >= MIN_RELIABLE_N].sort_values("Prevalence (%)", ascending=False).head(3)
        points = [f"Highest-prevalence groups (≥{MIN_RELIABLE_N} patients): " + "; ".join(
            f"**{r['Gender'].lower()}s aged {r['Age_Band']} with {FACTOR_LABELS[third].lower()} '{r[third]}'** "
            f"({pct(r['Prevalence (%)'])}, n={int(r['size'])})" for _, r in top_g.iterrows()) + "."] if not top_g.empty else []
        if not top_g.empty:
            r0 = top_g.iloc[0]
            s_text = (f"The highest-prevalence sub-group is **{r0['Gender'].lower()}s aged {r0['Age_Band']} with "
                      f"{FACTOR_LABELS[third].lower()} '{r0[third]}'**: {pct(r0['Prevalence (%)'])} of {int(r0['size'])} patients, "
                      f"compared with {pct(rate)} across the selection.")
        else:
            s_text = f"No sub-group has at least {MIN_RELIABLE_N} patients in this selection – widen the filters."
        insights_s(s_text, points,
                 "Rings go from the centre outwards: **sex → age group → the factor you choose**. The **size of each "
                 "segment** is the number of patients; the **colour** is hypertension prevalence (darker red = higher). "
                 "Use it to find small, high-risk sub-groups that the other charts average away.",
                 "Outer segments can be very small – hover to check the number of patients before drawing conclusions.")


# ================================================================== PAGE 3 – FINDINGS
else:
    hero("Key Findings & Actions",
         "The key findings, a ranked list of patient groups to prioritise, and which factors stay important once all "
         "others are taken into account. Use it to plan clinics and campaigns.",
         "📋 For the Clinical Lead and Practice Manager")
    st.caption(base_caption)

    section("Key Findings for Your Current Selection", "These numbers recalculate whenever you change the filters or the definition.")
    cards = []
    salt = prevalence(df, "Salt_Intake", OUTCOME).set_index("Salt_Intake")["Prevalence (%)"]
    if {"Low", "Very High"} <= set(salt.index):
        cards.append(("🧂", "Salt", times(salt["Very High"], salt["Low"]),
                      f"{pct(salt['Very High'])} with very high salt vs {pct(salt['Low'])} with low salt", ORANGE))
    rf = prevalence(df, "Risk_Factors", OUTCOME).set_index("Risk_Factors")["Prevalence (%)"]
    if {"0", "3+"} <= set(rf.index):
        cards.append(("📈", "Risk Adds Up", f"{pct(rf['0'])} → {pct(rf['3+'])}",
                      "from no modifiable risk factors to three or more", VIOLET))
    young = df[df["Age"] < 40]
    if young["Gender"].nunique() == 2 and len(young) >= 2 * MIN_RELIABLE_N:
        ys = young.groupby("Gender")[OUTCOME].mean() * 100
        cards.append(("👨", "Younger Men", times(ys["Male"], ys["Female"]),
                      f"under 40: men {pct(ys['Male'])} vs women {pct(ys['Female'])} – easily missed", BLUE))
    act = prevalence(df, "Physical_Activity", OUTCOME).set_index("Physical_Activity")["Prevalence (%)"]
    if {"Active", "Sedentary"} <= set(act.index):
        cards.append(("🏃", "Activity", times(act["Sedentary"], act["Active"]),
                      f"sedentary {pct(act['Sedentary'])} vs active {pct(act['Active'])}", GREEN))
    if cards:
        # one bullet per finding; the numbers are recalculated whenever the filters or definition change
        st.markdown("\n".join(f"- {icon} **{label}: {big}** – {note}." for icon, label, big, note, _ in cards))
    else:
        st.info(f"The current selection has only {len(df):,} patients – too few to summarise reliably. Widen the filters.")

    int_or, int_p = age_sex_interaction(data, OUTCOME)
    gap_txt = ("**narrows significantly with age**" if int_p < 0.05 and int_or < 1 else
               "**widens significantly with age**" if int_p < 0.05 else "does **not** change significantly with age")
    st.write("")
    st.info(f"**Across all 5,000 patients ({OUTCOME_NAME}):** the male–female gap {gap_txt} "
            f"(age × sex interaction OR {int_or:.2f} per decade, p = {int_p:.3f})"
            + (", so young men are the group most easily missed." if int_p < 0.05 and int_or < 1 else ".")
            + " The notebook's sensitivity checks (complete cases, imputation flags, alternative alcohol coding) "
            "leave the main findings unchanged.")

    # ---------- Priority groups (ranked horizontal bars + table)
    section("Which Groups Should the Practice Prioritise?",
            "Groups sharing a modifiable risk factor (at least 50 patients) whose prevalence is above the selection average.")
    rows = []
    for f in MODIFIABLE:
        g = prevalence(df, f, OUTCOME)
        for _, r in g.iterrows():
            if r["Patients"] >= 50 and r["Prevalence (%)"] > rate:
                rows.append({"Patient group": f"{FACTOR_LABELS[f]}: {r[f]}", "Patients": int(r["Patients"]),
                             "Hypertension prevalence (%)": round(r["Prevalence (%)"], 1),
                             "Times the average": round(r["Prevalence (%)"] / rate, 2)})
    pri = pd.DataFrame(rows).sort_values("Hypertension prevalence (%)", ascending=False).head(8) if rows else pd.DataFrame()
    if not pri.empty:
        plot = pri.iloc[::-1]
        fig = go.Figure(go.Bar(x=plot["Hypertension prevalence (%)"], y=plot["Patient group"], orientation="h",
                               marker=dict(color=plot["Hypertension prevalence (%)"], colorscale="Oranges",
                                           cmin=rate * 0.8, cmax=plot["Hypertension prevalence (%)"].max(), cornerradius=6),
                               text=[f"{v:.0f}%  ({x:.1f}× avg, n={n:,})" for v, x, n in
                                     zip(plot["Hypertension prevalence (%)"], plot["Times the average"], plot["Patients"])],
                               textposition="outside", textfont=dict(color="#1F2933"), cliponaxis=False,
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.add_vline(x=rate, line_dash="dash", line_color=GREY)
        fig.add_annotation(x=rate, y=1.0, yref="paper", yanchor="bottom", text=f"average {rate:.0f}%",
                           showarrow=False, font=dict(color="#52606D"))
        fig.update_xaxes(range=[0, 100], title="Hypertension Prevalence (%)", showgrid=True, gridcolor="#EEF1F5")
        st.plotly_chart(style(fig, max(320, 46 * len(plot) + 80), legend=False).update_layout(margin=dict(t=40)),
                        width="stretch")
        big = pri.sort_values("Patients", ascending=False).iloc[0]
        s_text = (f"**{len(rows)} patient groups** are above the {pct(rate)} average; the top priority is "
                  f"**{pri.iloc[0]['Patient group']}** ({pri.iloc[0]['Hypertension prevalence (%)']:.0f}%), while "
                  f"**{big['Patient group']}** is the largest high-risk group ({big['Patients']:,} patients), "
                  "so it offers the biggest reach for a campaign.")
        insights_s(s_text, [f"The highest-prevalence group is **{pri.iloc[0]['Patient group']}** "
                  f"({pri.iloc[0]['Hypertension prevalence (%)']:.0f}%, {pri.iloc[0]['Patients']:,} patients).",
                  "**Suggested use:** practice nurses and the clinical lead can use this list to decide whom to invite "
                  "for BP checks first and which lifestyle advice (e.g. salt, activity) to focus on."],
                 "Each bar is a **group of patients**, not an individual, ranked from the highest hypertension prevalence. "
                 "**Darker orange = higher prevalence.** The dashed line is the selection average, so every bar shown is above it. "
                 "Large groups (high n) with high prevalence give the biggest return for a campaign.")
        with st.expander("Show the numbers as a table"):
            st.dataframe(pri, hide_index=True, width="stretch",
                         column_config={"Hypertension prevalence (%)": st.column_config.ProgressColumn(
                             "Hypertension prevalence (%)", min_value=0, max_value=100, format="%.1f%%")})
    else:
        st.info("No modifiable-risk group with at least 50 patients is above the selection average. Widen the filters.")

    # ---------- Adjusted odds ratios (full population)
    section("Which Factors Still Matter When Everything Else Is Equal?",
            "Compares patients who are alike in age, sex, weight and other habits, so each factor's own link stands out.")
    ors = adjusted_odds_ratios(data, OUTCOME)
    sig = ors["p"] < 0.05
    only_sig = st.toggle("Show only statistically significant factors", value=True)
    plot = ors[sig] if only_sig else ors
    psig = plot["p"] < 0.05
    effect = np.where(~psig, "Not significant", np.where(plot["OR"] > 1, "Raises the odds", "Lowers the odds"))
    colour_map = {"Raises the odds": RED, "Lowers the odds": GREEN, "Not significant": GREY}
    fig = go.Figure()
    for eff in ["Raises the odds", "Lowers the odds", "Not significant"]:
        sub = plot[effect == eff]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            y=sub.index, x=sub["OR"] - 1, base=1, orientation="h", name=eff, marker_color=colour_map[eff],
            marker_cornerradius=4,
            customdata=np.stack([sub["OR"], sub["low"], sub["high"], sub["p"]], axis=1),
            error_x=dict(type="data", symmetric=False, array=sub["high"] - sub["OR"],
                         arrayminus=sub["OR"] - sub["low"], color="#666", thickness=1.2, width=3),
            hovertemplate="<b>%{y}</b><br>Adjusted odds ratio: %{customdata[0]:.2f}×"
                          "<br>95% CI: %{customdata[1]:.2f}–%{customdata[2]:.2f}<br>p = %{customdata[3]:.3f}<extra></extra>"))
    up = plot["OR"] >= 1
    fig.add_trace(go.Scatter(
        x=np.where(up, plot["high"] * 1.06, plot["low"] / 1.06), y=plot.index, mode="text",
        text=[f"<b>{v:.2f}×</b>" if abs(v - 1) < 0.1 else f"<b>{v:.1f}×</b>" for v in plot["OR"]],
        textposition=np.where(up, "middle right", "middle left"), showlegend=False, hoverinfo="skip", cliponaxis=False))
    fig.add_vline(x=1, line_color="black", line_width=2, annotation_text="1× = no difference", annotation_position="top")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 15]
    fig.update_xaxes(type="log", tickvals=ticks, ticktext=[f"{t:g}×" for t in ticks], showgrid=True, gridcolor="#EEF1F5",
                     range=[np.log10(0.6), np.log10(max(20, plot["high"].max() * 1.6))],
                     title="How Many Times Higher the Odds of Hypertension (log scale)")
    fig.update_yaxes(categoryorder="array", categoryarray=plot.sort_values("OR").index.tolist(), title="")
    fig.update_layout(barmode="overlay")
    st.plotly_chart(style(fig, max(380, 34 * len(plot) + 140)), width="stretch")

    top3 = ors[sig].sort_values("OR", ascending=False).head(3)
    nonsig = ors[~sig].index.tolist()
    s_text = (f"For otherwise similar patients, **{top3.index[0]}** has the strongest link to hypertension "
              f"({top3.iloc[0]['OR']:.1f}× the odds). This model always uses all 5,000 patients, so it responds to the "
              "**definition switch** but not to the population filters.")
    insights_s(s_text, ["Strongest independent factors: " + "; ".join(f"**{i}** ({r['OR']:.1f}× the odds)" for i, r in top3.iterrows()) + ".",
              ("Not significant after adjustment: " + ", ".join(f"**{x}**" for x in nonsig)
               + " – their simple differences are explained by other factors such as age.") if nonsig else
              "All factors remain significant after adjustment.",
              f"Fitted on the **full 5,000 patients** ({OUTCOME_NAME}); not refitted on filtered subsets, which would be unstable."],
             "Each bar is one factor compared with its **reference group** (in brackets). The label is the **adjusted odds "
             "ratio**: how many times higher the odds of hypertension are **for otherwise similar patients**. Bars start at "
             "the **black line (1× = no difference)**: **red bars to the right raise the odds**, green bars to the left lower "
             "them, grey bars are not statistically significant. The thin lines are 95% confidence intervals.",
             "This is an explanatory model of population patterns, not a tool to predict any individual's risk.")

    # ---------- Limitations
    section("⚠️ Limitations – Read Before Acting on These Results")
    limitations = [
        "**It shows links, not causes.** The data were collected at one point in time, so we can see which things go "
        "together with high blood pressure, but not what causes it. Someone already told they have high blood pressure "
        "may have cut down on salt.",
        "**Blood pressure was measured only once.** A single reading can be high by chance. This dataset uses 130/80; UK "
        "guidance (NICE) uses 140/90 and confirms it with home or 24-hour monitoring.",
        "**Lifestyle answers come from patients themselves** in broad groups, not measurements, so some will not be accurate.",
        "**Some important information is not recorded:** medication, ethnicity, income and kidney disease all affect blood pressure.",
        "**Some gaps were filled in.** Blank alcohol answers were treated as non-drinkers, and small gaps (≤4%) were "
        "filled with typical values for the patient's age and sex. Checks in the notebook show this does not change the main results.",
        f"**\"Times the odds\" is not \"times the risk\".** Because hypertension is common here ({data[OUTCOME].mean():.0%}), "
        "odds ratios look bigger than the real increase in risk. Use them to compare factors, not as a patient's chance.",
        "**Data from one clinic only.** Patients in other practices may be different.",
    ]
    if len(df) < 500:
        limitations.append(f"**Small group selected.** Only {len(df):,} patients match your filters, so the numbers on "
                           "this page can change a lot. Widen the filters for a more reliable picture.")
    with st.container(border=True):
        st.markdown("\n".join(f"- {x}" for x in limitations))