import io
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
from pipeline import run
from inference import predict
from agents.roles import ROLES,prompt

st.set_page_config(page_title="MLTantra AI",page_icon="🧠",layout="wide")
st.title("MLTantra AI")
st.caption("NEURATANTRA AI  /  From raw data to deployed intelligence")
with st.sidebar:
    st.header("Project setup")
    uploaded=st.file_uploader("Dataset (CSV)",type=["csv"])
    objective=st.text_area("Business objective")
    advisor=st.checkbox("Enable configured LLM advisors",False)
    dark_theme=st.toggle("Dark interface",False)
    st.caption("Optional advisors receive aggregate evidence and feature names, not full datasets.")
if dark_theme:
    st.markdown("""
    <style>
    .stApp, [data-testid="stSidebar"] { background-color:#101827; color:#E8EDF7; }
    [data-testid="stHeader"], [data-testid="stToolbar"] { background-color:#101827; }
    .stMarkdown, .stCaption, label, p, span { color:#E8EDF7; }
    .stDataFrame, [data-testid="stTable"] { background-color:#182235; }
    </style>
    """,unsafe_allow_html=True)
if not uploaded:
    st.info("Upload a CSV to begin. Try the included demo_sales.csv or demo_customers.csv.")
    st.stop()
try:
    df=pd.read_csv(uploaded).replace([float("inf"),float("-inf")],float("nan"))
except Exception as e:
    st.error(str(e)); st.stop()
if df.empty or len(df.columns)<2: st.error("CSV needs data and at least two columns."); st.stop()
import hashlib
dataset_id=hashlib.sha256(uploaded.getvalue()).hexdigest()
with st.sidebar:
    task=st.selectbox("ML task",["classification","regression","forecasting"])
    target=st.selectbox("Target column",df.columns)
    date=st.selectbox("Date column",[c for c in df if c!=target]) if task=="forecasting" else None
    horizon=st.number_input("Future periods",1,365,12) if date else 12
    if not date:
        feature_mode=st.radio("Feature selection",["Automatic: use all suitable columns","Manual: choose columns"],horizontal=False)
        if feature_mode.startswith("Manual"):
            selected=st.multiselect("Selected input features",[c for c in df if c!=target],default=[c for c in df if c!=target])
            exclude=[c for c in df if c!=target and c not in selected]
        else:
            exclude=st.multiselect("Exclude IDs, sensitive or leaky features",[c for c in df if c!=target])
    else:
        exclude=[]
    st.subheader("Validation controls")
    cv_folds=st.slider("Cross-validation folds",2,10,3)
    test_size=st.slider("Holdout size",0.05,0.40,0.20,0.05)
    random_state=st.number_input("Random seed",0,100000,42,step=1)
    confirmed=st.checkbox("I reviewed the target and feature suitability")
    start=st.button("Run agent team",type="primary",disabled=not confirmed or not objective.strip())
signature=(dataset_id,task,target,date,horizon,tuple(exclude),objective,advisor,cv_folds,test_size,random_state,dark_theme)
if start:
    st.session_state.pop("result",None)
    with st.status("Running agent workflow...",expanded=True) as status:
        try:
            result=run(df,task,target,date,horizon,exclude,advisor,lambda e:st.write("✓ "+e["agent"]),
                       cv_folds=cv_folds,test_size=test_size,random_state=random_state)
            st.session_state.result=(signature,result)
            status.update(label="Workflow completed",state="complete")
        except Exception as e:
            status.update(label="Workflow stopped",state="error"); st.error(str(e))
tabs=st.tabs(["Data intelligence","Agent control center","Model leaderboard","Predictions","Deployment"])
with tabs[0]:
    a,b,c=st.columns(3); a.metric("Rows",len(df)); b.metric("Columns",len(df.columns)); c.metric("Missing cells",int(df.isna().sum().sum()))
    st.dataframe(df.head(100)); st.dataframe(df.describe(include="all").T)
    st.subheader("Data quality profile")
    quality=pd.DataFrame({
        "missing":df.isna().sum(),
        "missing_pct":df.isna().mean().mul(100).round(2),
        "unique":df.nunique(dropna=True),
        "duplicate_rows":int(df.duplicated().sum()),
        "dtype":df.dtypes.astype(str),
    })
    st.dataframe(quality.sort_values("missing_pct",ascending=False),use_container_width=True)
    st.download_button("Download original CSV",df.to_csv(index=False),"profiled_data.csv","text/csv")
    st.subheader("Leakage and cardinality review")
    suspicious=[c for c in df.columns if c!=target and (c.lower()==target.lower() or target.lower() in c.lower())]
    high_cardinality=[c for c in df.select_dtypes(exclude="number").columns if df[c].nunique(dropna=True)>200]
    profile_warnings=[]
    if suspicious: profile_warnings.append("Potential target-related columns: "+", ".join(suspicious))
    if int(df.duplicated().sum())>0: profile_warnings.append("Duplicate rows detected.")
    if high_cardinality: profile_warnings.append("High-cardinality columns: "+", ".join(high_cardinality))
    if task=="classification":
        profile_warnings.append("Target balance: "+str(df[target].value_counts(dropna=False).to_dict()))
    if profile_warnings:
        for warning in profile_warnings: st.warning(warning)
    else:
        st.success("No obvious basic leakage or cardinality warnings found.")
    col=st.selectbox("Explore column",df.columns)
    st.plotly_chart(px.histogram(df,x=col),use_container_width=True)
    numeric=df.select_dtypes(include="number")
    if numeric.shape[1]>1: st.plotly_chart(px.imshow(numeric.corr(),color_continuous_scale="RdBu_r",zmin=-1,zmax=1),use_container_width=True)
result=st.session_state.get("result")
r=result[1] if result and result[0]==signature else None
with tabs[1]:
    if r: st.dataframe(pd.DataFrame(r["logs"]),use_container_width=True)
    for role,description in ROLES.items():
        with st.expander(role.title()): st.write(description); st.code(prompt(role),language="text")
with tabs[2]:
    if r:
        st.subheader("Champion: "+r["best"])
        cols=st.columns(len(r["metrics"]))
        for col,(k,v) in zip(cols,r["metrics"].items()): col.metric(k,round(v,4))
        st.caption("Cross-validation scores: higher is better; regression uses negative MAE. Holdout metrics above are separate.")
        score_frame=pd.DataFrame({"model":list(r["scores"]), "cross_validation_score":list(r["scores"].values())})
        st.plotly_chart(px.bar(score_frame,x="model",y="cross_validation_score",text_auto=".4f",
                               title="Cross-validation model comparison"),use_container_width=True)
        st.subheader("Holdout permutation importance (not causal)")
        importance_frame=pd.DataFrame({"feature":list(r["importance"]),
                                       "importance":list(r["importance"].values())}).sort_values("importance")
        st.plotly_chart(px.bar(importance_frame,x="importance",y="feature",orientation="h",
                               title="Permutation importance"),use_container_width=True)
    else: st.info("Run the workflow to see results.")
with tabs[3]:
    if r:
        st.dataframe(r["predictions"])
        st.download_button("Download holdout predictions",r["predictions"].to_csv(index=False),"holdout.csv")
        if r["forecast"] is not None:
            st.plotly_chart(px.line(r["forecast"],x="date",y="forecast",markers=True))
            st.download_button("Download forecast",r["forecast"].to_csv(index=False),"forecast.csv")
        else:
            batch=st.file_uploader("Upload new unseen feature rows",type="csv",key="batch")
            if batch:
                try:
                    frame=pd.read_csv(batch)
                    frame["prediction"]=predict(r,frame)
                    st.dataframe(frame); st.download_button("Download new predictions",frame.to_csv(index=False),"predictions.csv")
                except Exception as e: st.error(str(e))
with tabs[4]:
    if r:
        st.warning("Review leakage, fairness, holdout performance and intended use before deployment. No production certification.")
        if r["task"]=="forecasting":
            st.info("Forecast export is available in Predictions. Generic inference API packaging is supported only for classification and regression.")
        elif st.checkbox("Approve local model export after review"):
            buf=io.BytesIO(); joblib.dump({k:r[k] for k in ["model","features","numeric","categorical","task","target"]},buf)
            st.download_button("Download model bundle",buf.getvalue(),"model.joblib")
            st.code("python -m uvicorn api:app --host 127.0.0.1 --port 8000")
        st.subheader("Monitoring readiness")
        monitor_file=st.file_uploader("Compare a new data batch for missing columns and missingness drift",type=["csv"],key="monitor")
        if monitor_file:
            monitor_df=pd.read_csv(monitor_file)
            missing_columns=sorted(set(r["features"])-set(monitor_df.columns))
            if missing_columns:
                st.error("Missing model features: "+", ".join(missing_columns))
            else:
                st.success("All model features are present.")
                drift=pd.DataFrame({
                    "feature":r["features"],
                    "training_missing_pct":[round(float(df[c].isna().mean()*100),2) if c in df else 0 for c in r["features"]],
                    "incoming_missing_pct":[round(float(monitor_df[c].isna().mean()*100),2) for c in r["features"]],
                })
                drift["missingness_change_pp"]=drift["incoming_missing_pct"]-drift["training_missing_pct"]
                st.dataframe(drift,use_container_width=True)
                st.plotly_chart(px.bar(drift,x="feature",y=["training_missing_pct","incoming_missing_pct"],barmode="group",
                                       title="Missingness comparison"),use_container_width=True)
        audit={
            "objective":objective,
            "settings":{"task":task,"target":target,"cv_folds":cv_folds,"holdout_size":test_size,"random_seed":random_state},
            "dataset":{"rows":len(df),"columns":df.columns.tolist(),"missing_cells":int(df.isna().sum().sum()),
                       "duplicate_rows":int(df.duplicated().sum())},
            "metrics":r["metrics"],
            "cross_validation_scores":r["scores"],
            "permutation_importance":r["importance"],
            "logs":r["logs"],
        }
        st.download_button("Download JSON audit",
                           json.dumps(audit,indent=2,default=str),
                           "audit.json","application/json")
