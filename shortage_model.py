
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

def train_shortage_model(supply, macro):
    df = supply.groupby("date").agg({
        "inventory_days":"mean",
        "avg_lead_time":"mean"
    }).reset_index()
    df = df.merge(macro, on="date")

    df["risk_score"] = (
        0.3*(1/df["inventory_days"]) +
        0.3*(df["avg_lead_time"]/df["avg_lead_time"].max()) +
        0.2*(df["vix"]/df["vix"].max()) +
        0.2*(df["dxy"]/df["dxy"].max())
    )

    df["shortage_flag"] = (df["risk_score"] > df["risk_score"].quantile(0.7)).astype(int)

    X = df[["inventory_days","avg_lead_time","vix","dxy"]]
    y = df["shortage_flag"]

    model = LogisticRegression()
    model.fit(X,y)

    return model, df
