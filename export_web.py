"""Train the browser-friendly logistic regression and export its parameters to JSON."""
import json, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from train import TARGET_COL, SEED, OUT

WEB_NUM = ["q1_age","q3_grade_level","q80_social_media_frequency","q85_school_night_sleep_hours",
           "q87_self_reported_grades","q103_feel_close_to_people_at_school","q76_days_active_60_minutes",
           "q75_breakfast_days","q74_soda_frequency","q69_fruit_frequency"]
WEB_BIN = ["q24_bullied_at_school","q25_electronically_bullied"]   # 1=yes,2=no -> 1/0
WEB_SEX = "q2_sex"                                                  # 1=female -> 1/0

df = pd.read_csv(sys.argv[1]); df = df[df[TARGET_COL].notna()]
y = (df[TARGET_COL]==1).astype(int)
cols = WEB_NUM+WEB_BIN+[WEB_SEX]
tr, te = train_test_split(df.index, test_size=0.2, stratify=y, random_state=SEED)

def design(d, med, mu, sd):
    Z = d[WEB_NUM].fillna(pd.Series(med)).copy()
    Z = (Z-pd.Series(mu))/pd.Series(sd)
    for c in WEB_BIN: Z[c] = (d[c].fillna(2)==1).astype(float)
    Z["female"] = (d[WEB_SEX].fillna(1)==1).astype(float)   # missing sex -> female(base-rate-neutral enough; form requires it)
    return Z
med = df.loc[tr, WEB_NUM].median().to_dict()
filled = df.loc[tr, WEB_NUM].fillna(pd.Series(med))
mu, sd = filled.mean().to_dict(), filled.std().to_dict()
clf = LogisticRegression(max_iter=2000, C=0.5).fit(design(df.loc[tr],med,mu,sd), y[tr])
p = clf.predict_proba(design(df.loc[te],med,mu,sd))[:,1]
auc = roc_auc_score(y[te], p)
# threshold: maximise F1 on training predictions
ptr = clf.predict_proba(design(df.loc[tr],med,mu,sd))[:,1]
from sklearn.metrics import f1_score
ts = np.linspace(.05,.9,171); thr = float(ts[np.argmax([f1_score(y[tr],ptr>=t) for t in ts])])
# refit on all rows for shipping
filled = df[WEB_NUM].fillna(pd.Series(med)); mu, sd = filled.mean().to_dict(), filled.std().to_dict()
clf = LogisticRegression(max_iter=2000, C=0.5).fit(design(df,med,mu,sd), y)
names = WEB_NUM+WEB_BIN+["female"]
model = {"auc_test": auc, "threshold": thr, "base_rate": float(y.mean()), "n": int(len(df)),
         "intercept": float(clf.intercept_[0]), "numeric": WEB_NUM, "binary": WEB_BIN,
         "median": med, "mean": mu, "std": sd,
         "coef": dict(zip(names, map(float, clf.coef_[0])))}
(OUT/"web_model.json").write_text(json.dumps(model, indent=1))
# labelled option lists from the CSV's own label columns
lab = {}
for q in ["q80_social_media_frequency","q85_school_night_sleep_hours","q87_self_reported_grades"]:
    m = df[[q, q+"_label"]].dropna().drop_duplicates().sort_values(q)
    lab[q] = {int(a): b for a,b in zip(m[q], m[q+"_label"])}
(OUT/"labels.json").write_text(json.dumps(lab, indent=1))
print("web LR test AUC", round(auc,3), "thr", round(thr,3)); print(json.dumps(lab, indent=1))
print(json.dumps(model["coef"], indent=1))
