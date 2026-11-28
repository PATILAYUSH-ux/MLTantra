import pandas as pd
from pipeline import run
from inference import predict

def test_classification():
    df=pd.read_csv("demo_customers.csv")
    r=run(df,"classification","churn")
    assert len(r["logs"])==23
    assert 0<=r["metrics"]["macro_f1"]<=1
    assert len(predict(r,df.head()))==5

def test_regression():
    df=pd.read_csv("demo_customers.csv")
    r=run(df,"regression","monthly_spend",exclude=["churn"])
    assert r["metrics"]["mae"]>=0

def test_forecast():
    df=pd.read_csv("demo_sales.csv")
    r=run(df,"forecasting","sales",date="date",horizon=6)
    assert len(r["forecast"])==6
    assert r["forecast"]["date"].min()>pd.to_datetime(df.date).max()

def test_validation_controls():
    df=pd.read_csv("demo_customers.csv")
    r=run(df,"classification","churn",cv_folds=4,test_size=.25,random_state=7)
    assert len(r["predictions"])>0
