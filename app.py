"""
Hypertension Patterns Explorer - CMP7005 PRAC1 (st20368075)

An educational, population-level decision-support tool for GPs and practice nurses.
It is NOT a diagnostic tool and makes no predictions about individual patients.

Run with:  streamlit run app.py
Requires:  hypertension_clean.csv (created by the preprocessing pipeline in the notebook)
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from statsmodels.stats.proportion import proportion_confint

st.set_page_config(page_title="Hypertension Patterns Explorer", page_icon="🩺", layout="wide")

DATA_PATH = "hypertension_clean.csv"
RED, BLUE, GREY = "#C44E52", "#4C72B0", "#8C8C8C"

# Ordered categories so every chart reads low -> high risk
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
FACTOR_NOTES = {
    "Salt_Intake": "Strongest modifiable factor in this population; the effect remains after adjusting for age, weight and other habits.",
    "Physical_Activity": "Note that 'Light' activity sits much closer to 'Sedentary' than to 'Moderate'; the benefit appears to start at moderate intensity.",
    "Alcohol_Consumption": "Clear dose-response. Blank records were treated as non-drinkers (see Overview > data decisions).",
    "Smoking_Status": "Crude rates are misleading here: former smokers are ~11 years older. Use the age filter, or see the 'Smoking paradox' tab.",
    "Stress_Level": "Weakest lifestyle association; mainly 'Very high' stress stands out.",
    "Family_History_HTN": "Non-modifiable, but adds risk at every level of lifestyle risk (see 'Risk factors add up').",
    "Sleep_Category": "The crude difference largely disappears after adjusting for age, so interpret with caution.",
}


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df["HTN_NICE"] = (df["NICE_Stage"] != "Below NICE threshold").astype(int)
    rf = df["Modifiable_Risk_Count"].clip(upper=3).astype(str).replace({"3": "3+"})
    df["Risk_Factors"] = rf
    return df


@st.cache_data
def adjusted_odds_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Same explanatory model as notebook Analysis 9 (dataset label, whole population)."""
    formula = (
        'HTN ~ I(Age/10) + C(Gender, Treatment("Female")) + BMI + I(Fasting_Glucose_mg_dL/10) '
        '+ I(Cholesterol_mg_dL/10) + Creatinine_mg_dL + Sleep_Hours '
        '+ C(Salt_Intake, Treatment("Low")) + C(Physical_Activity, Treatment("Active")) '
        '+ C(Alcohol_Consumption, Treatment("Non-drinker")) + C(Smoking_Status, Treatment("Never")) '
        '+ C(Stress_Level, Treatment("Low")) + C(Family_History_HTN, Treatment("No"))'
    )
    m = smf.logit(formula, data=df).fit(disp=False)
    ci = np.exp(m.conf_int())
    out = pd.DataFrame({"OR": np.exp(m.params), "low": ci[0], "high": ci[1], "p": m.pvalues}).drop("Intercept")
    out.index = (out.index
                 .str.replace(r'C\((\w+), Treatment\("([^"]+)"\)\)\[T\.(.+)\]', r"\1: \3 vs \2", regex=True)
                 .str.replace(r"I\((\w+) ?/ ?10\)", r"\1 (per 10 units)", regex=True)
                 .str.replace("_", " "))
    return out.sort_values("OR")


def prevalence(df: pd.DataFrame, by, outcome: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True)[outcome].agg(["sum", "size"]).reset_index()
    lo, hi = proportion_confint(g["sum"], g["size"], method="wilson")
    g["Prevalence (%)"] = g["sum"] / g["size"] * 100
    g["ci_low"], g["ci_high"] = lo * 100, hi * 100
    return g.rename(columns={"size": "Patients", "sum": "Hypertensive"})


def order_of(col):
    return {col: ORDERS[col]} if col in ORDERS else {}


# ------------------------------------------------------------------ data + sidebar
try:
    data = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"Could not find `{DATA_PATH}`. Run the notebook's preprocessing section first, "
             "then place the file next to app.py.")
    st.stop()

st.sidebar.title("🩺 Hypertension Patterns Explorer")
page = st.sidebar.radio("Section", ["1. Population overview", "2. Explore risk factors", "3. Key findings"])

st.sidebar.markdown("---")
st.sidebar.subheader("Hypertension definition")
definition = st.sidebar.radio(
    "Count a patient as hypertensive if BP is…",
    ["≥130/80 (dataset label, US ACC/AHA)", "≥140/90 (NICE NG136, UK)"],
    help="The dataset's label uses the US threshold. UK primary care follows NICE (140/90).")
OUTCOME = "HTN" if definition.startswith("≥130") else "HTN_NICE"
OUTCOME_NAME = "≥130/80" if OUTCOME == "HTN" else "≥140/90 (NICE)"

st.sidebar.markdown("---")
st.sidebar.subheader("Filter the population")
age_range = st.sidebar.slider("Age (years)", 18, 90, (18, 90))
sexes = st.sidebar.multiselect("Sex", ["Female", "Male"], default=["Female", "Male"])
fam = st.sidebar.multiselect("Family history of hypertension", ["No", "Yes"], default=["No", "Yes"])

df = data[data["Age"].between(*age_range) & data["Gender"].isin(sexes) & data["Family_History_HTN"].isin(fam)]

st.sidebar.markdown("---")
st.sidebar.caption("⚠️ Educational and population-level only. This tool does not diagnose, "
                   "predict or replace clinical judgement for any individual patient.")

if df.empty:
    st.warning("No patients match these filters. Widen the age range or select at least one sex and family-history option.")
    st.stop()

filtered_note = "" if len(df) == len(data) else f" (filtered: {len(df):,} of {len(data):,} patients)"
rate = df[OUTCOME].mean() * 100

# ------------------------------------------------------------------ PAGE 1
if page.startswith("1"):
    st.title("Our patient population")
    st.caption(f"Hypertension defined as BP {OUTCOME_NAME}{filtered_note}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", f"{len(df):,}")
    c2.metric("Hypertension prevalence", f"{rate:.1f}%", help=f"{int(df[OUTCOME].sum()):,} patients")
    c3.metric("Age range", f"{df['Age'].min():.0f}–{df['Age'].max():.0f}", help=f"Median {df['Age'].median():.0f} years")
    c4.metric("Female / Male", f"{(df['Gender'] == 'Female').mean():.0%} / {(df['Gender'] == 'Male').mean():.0%}")

    if OUTCOME == "HTN":
        nice = df["HTN_NICE"].mean() * 100
        st.info(f"**Definition matters:** {rate:.0f}% of this population meet the dataset's 130/80 threshold, "
                f"but only **{nice:.0f}%** meet the UK NICE threshold of 140/90. Switch the definition in the sidebar to compare.")

    left, right = st.columns(2)
    with left:
        st.subheader("Prevalence rises with age – and is higher in men")
        t = prevalence(df, ["Age_Band", "Gender"], OUTCOME)
        fig = px.line(t, x="Age_Band", y="Prevalence (%)", color="Gender", markers=True,
                      category_orders=ORDERS, color_discrete_map={"Female": "#8172B3", "Male": "#55A868"},
                      hover_data={"Patients": True, "Prevalence (%)": ":.1f"})
        fig.update_layout(yaxis_range=[0, 100], xaxis_title="Age band", height=380)
        st.plotly_chart(fig, width="stretch")
        st.caption("The male–female gap is largest in younger adults and narrows after 60.")
    with right:
        st.subheader("Key characteristics")
        profile = pd.DataFrame({
            "Characteristic": ["Obese (BMI ≥30)", "High or very high salt intake", "Sedentary",
                               "Heavy alcohol", "Current smoker", "Family history of hypertension",
                               "Impaired / diabetic-range fasting glucose"],
            "% of patients": [(df["BMI"] >= 30).mean(), df["Salt_Intake"].isin(["High", "Very High"]).mean(),
                              (df["Physical_Activity"] == "Sedentary").mean(),
                              (df["Alcohol_Consumption"] == "Heavy").mean(),
                              (df["Smoking_Status"] == "Current").mean(),
                              (df["Family_History_HTN"] == "Yes").mean(),
                              (df["Glucose_Category"] != "Normal").mean()]})
        profile["% of patients"] = (profile["% of patients"] * 100).round(1)
        fig = px.bar(profile.sort_values("% of patients"), x="% of patients", y="Characteristic",
                     orientation="h", text="% of patients", color_discrete_sequence=[BLUE])
        fig.update_traces(texttemplate="%{text:.0f}%")
        fig.update_layout(height=380, xaxis_range=[0, 100], yaxis_title="")
        st.plotly_chart(fig, width="stretch")

    st.subheader("How hypertension is distributed by BP stage")
    stage_col = "BP_Category" if OUTCOME == "HTN" else "NICE_Stage"
    stage_order = (["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"] if OUTCOME == "HTN"
                   else ["Below NICE threshold", "Stage 1", "Stage 2", "Severe"])
    stages = df[stage_col].value_counts().reindex(stage_order, fill_value=0).reset_index()
    stages.columns = ["Stage", "Patients"]
    fig = px.bar(stages, x="Stage", y="Patients", text="Patients", color="Stage",
                 color_discrete_sequence=["#4C72B0", "#DD8452", "#C44E52", "#8B0000"])
    fig.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig, width="stretch")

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

# ------------------------------------------------------------------ PAGE 2
elif page.startswith("2"):
    st.title("Explore risk factors")
    st.caption(f"Hypertension defined as BP {OUTCOME_NAME}{filtered_note}. "
               f"Dashed line = prevalence in the selected population ({rate:.1f}%). Error bars = 95% confidence interval.")

    tab1, tab2, tab3, tab4 = st.tabs(["One factor", "Two factors together", "Risk factors add up", "Smoking paradox"])

    with tab1:
        factor = st.selectbox("Choose a factor", list(FACTOR_LABELS), format_func=FACTOR_LABELS.get)
        t = prevalence(df, factor, OUTCOME)
        fig = px.bar(t, x=factor, y="Prevalence (%)", category_orders=order_of(factor),
                     color_discrete_sequence=[RED], hover_data={"Patients": True, "Prevalence (%)": ":.1f"},
                     error_y=t["ci_high"] - t["Prevalence (%)"], error_y_minus=t["Prevalence (%)"] - t["ci_low"],
                     text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%")
        fig.add_hline(y=rate, line_dash="dash", line_color=GREY)
        fig.update_layout(yaxis_range=[0, 100], xaxis_title=FACTOR_LABELS[factor], height=430)
        st.plotly_chart(fig, width="stretch")
        small = t[t["Patients"] < 50]
        if not small.empty:
            st.warning("Small groups (<50 patients): " + ", ".join(f"{r[factor]} (n={r['Patients']})" for _, r in small.iterrows())
                       + ". Their percentages are uncertain – see the wide error bars.")
        if factor in FACTOR_NOTES:
            st.info(FACTOR_NOTES[factor])
        st.dataframe(t[[factor, "Patients", "Hypertensive", "Prevalence (%)"]].round(1), hide_index=True,
                     width="stretch")

    with tab2:
        options = [f for f in FACTOR_LABELS if f not in ("Age_Band",)]
        a, b = st.columns(2)
        f1 = a.selectbox("Rows", options, index=options.index("Salt_Intake"), format_func=FACTOR_LABELS.get)
        f2 = b.selectbox("Columns", [o for o in options if o != f1],
                         index=[o for o in options if o != f1].index("Physical_Activity") if f1 != "Physical_Activity" else 0,
                         format_func=FACTOR_LABELS.get)
        t = prevalence(df, [f1, f2], OUTCOME)
        rows = [r for r in ORDERS.get(f1, sorted(t[f1].unique())) if r in set(t[f1])]
        cols = [c for c in ORDERS.get(f2, sorted(t[f2].unique())) if c in set(t[f2])]
        z = t.pivot(index=f1, columns=f2, values="Prevalence (%)").reindex(index=rows, columns=cols)
        n = t.pivot(index=f1, columns=f2, values="Patients").reindex(index=rows, columns=cols)
        text = z.round(0).astype("Int64").astype(str) + "%<br>n=" + n.astype("Int64").astype(str)
        fig = go.Figure(go.Heatmap(z=z.values, x=cols, y=rows, text=text.values, texttemplate="%{text}",
                                   colorscale="Reds", zmin=0, zmax=80, colorbar_title="Prevalence %"))
        fig.update_layout(xaxis_title=FACTOR_LABELS[f2], yaxis_title=FACTOR_LABELS[f1], height=450)
        st.plotly_chart(fig, width="stretch")
        st.caption("Each cell shows prevalence and number of patients. Treat cells with small n with caution.")

    with tab3:
        st.markdown("**Modifiable risk factors counted:** high/very high salt · sedentary · BMI ≥30 · heavy alcohol · current smoker")
        t = prevalence(df, ["Risk_Factors", "Family_History_HTN"], OUTCOME)
        fig = px.bar(t, x="Risk_Factors", y="Prevalence (%)", color="Family_History_HTN", barmode="group",
                     category_orders=ORDERS, color_discrete_map={"No": BLUE, "Yes": RED},
                     text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%",
                     hover_data={"Patients": True},
                     labels={"Risk_Factors": "Number of modifiable risk factors", "Family_History_HTN": "Family history"})
        fig.update_layout(yaxis_range=[0, 100], height=430)
        st.plotly_chart(fig, width="stretch")
        st.info("Each additional lifestyle risk factor raises prevalence, and family history adds further risk at every level. "
                "Patients with several modifiable factors are a practical group to prioritise for BP checks and lifestyle advice.")

    with tab4:
        st.markdown("Former smokers *appear* to have the highest hypertension rate – but they are much older on average.")
        c1, c2 = st.columns(2)
        t = prevalence(df, "Smoking_Status", OUTCOME)
        ages = df.groupby("Smoking_Status")["Age"].mean().reindex(ORDERS["Smoking_Status"])
        fig = px.bar(t, x="Smoking_Status", y="Prevalence (%)", category_orders=ORDERS, color_discrete_sequence=["#937860"],
                     text=t["Prevalence (%)"].round(0).astype(int).astype(str) + "%", title="Crude prevalence")
        fig.update_layout(yaxis_range=[0, 100], height=380, xaxis_title="")
        c1.plotly_chart(fig, width="stretch")
        c1.caption("Mean age – " + " · ".join(f"{k}: {v:.0f} y" for k, v in ages.items()))
        t2 = prevalence(df, ["Age_Band", "Smoking_Status"], OUTCOME)
        fig = px.line(t2, x="Age_Band", y="Prevalence (%)", color="Smoking_Status", markers=True, category_orders=ORDERS,
                      color_discrete_map={"Never": BLUE, "Former": "#DD8452", "Current": RED},
                      title="Within the same age band", hover_data={"Patients": True})
        fig.update_layout(yaxis_range=[0, 100], height=380, xaxis_title="Age band")
        c2.plotly_chart(fig, width="stretch")
        st.success("Once age is taken into account, former smokers are close to never-smokers, while current smokers remain higher. "
                   "Quitting is not harmful – the crude chart reflects age, not smoking history.")

# ------------------------------------------------------------------ PAGE 3
else:
    st.title("Key findings")
    st.caption("Based on the full population and the dataset's ≥130/80 label (sidebar filters do not apply to this page).")

    findings = [
        ("🧂 Salt is the strongest modifiable factor",
         "Prevalence is 18% with low salt vs 54% with very high salt. Combined with a sedentary lifestyle it reaches 69%."),
        ("📈 Risk factors add up",
         "Prevalence rises from 13% with no modifiable risk factors to 57% with three or more; family history adds on top."),
        ("👨 Young men are easily missed",
         "Men under 40 have about 2.5 times the prevalence of women of the same age; the gap narrows after 60."),
        ("🩸 Hypertension clusters with metabolic risk",
         "Over half of patients with impaired fasting glucose are hypertensive – an abnormal glucose, cholesterol or waist result should prompt a BP check."),
        ("⚖️ Crude comparisons can mislead",
         "The apparent effects of former smoking and short sleep disappear once age is accounted for."),
    ]
    cols = st.columns(len(findings))
    for col, (title, body) in zip(cols, findings):
        with col:
            st.markdown(f"**{title}**")
            st.write(body)

    st.subheader("Which factors remain linked to hypertension after adjusting for all the others?")
    ors = adjusted_odds_ratios(data)
    sig = ors["p"] < 0.05
    fig = go.Figure(go.Scatter(
        x=ors["OR"], y=ors.index, mode="markers",
        marker=dict(color=np.where(sig, RED, GREY), size=10),
        error_x=dict(type="data", symmetric=False, array=ors["high"] - ors["OR"], arrayminus=ors["OR"] - ors["low"],
                     color=GREY),
        hovertemplate="%{y}<br>Odds ratio %{x:.2f}<extra></extra>"))
    fig.add_vline(x=1, line_color="black")
    fig.update_layout(xaxis_type="log", xaxis_title="Adjusted odds ratio (log scale, 95% CI) – grey = not statistically significant",
                      height=650, margin=dict(l=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("An odds ratio above 1 means higher odds of hypertension compared with the reference group, "
               "holding the other factors constant. These are population associations from one snapshot in time, "
               "not causes and not individual risk predictions.")

    with st.expander("Limitations"):
        st.markdown("""
- Cross-sectional data: associations, not causation.
- Lifestyle factors are self-reported categories.
- The label uses a single BP reading at the US 130/80 threshold; NICE requires confirmation by ambulatory or home monitoring at 140/90.
- Medication, ethnicity and deprivation – all important for hypertension – are not recorded.
""")
