"""Score students with the saved gradient-boosting model.
  python predict.py students.csv            -> writes students_predictions.csv
  python predict.py --json '{"q2_sex":1,"q85_school_night_sleep_hours":2,"q24_bullied_at_school":1}'
Columns use the survey names in the dataset (see outputs/feature_importance.csv). Missing ones are allowed.
"""
import argparse, json
from pathlib import Path
import joblib, numpy as np, pandas as pd

bundle = joblib.load(Path(__file__).parent / "outputs" / "model.joblib")
model, thr, feats = bundle["model"], bundle["threshold"], bundle["features"]

def score(df):
    X = df.reindex(columns=feats).astype(float)
    p = model.predict_proba(X)[:, 1]
    return pd.DataFrame({"probability": p.round(4), "flag": (p >= thr).astype(int)}, index=df.index)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?"); ap.add_argument("--json")
    a = ap.parse_args()
    if a.json:
        r = score(pd.DataFrame([json.loads(a.json)])).iloc[0]
        print(f"Estimated probability of frequent poor mental health: {r.probability:.1%} (flag at >= {thr:.2f}: {'yes' if r.flag else 'no'})")
    else:
        df = pd.read_csv(a.csv); res = pd.concat([df, score(df)], axis=1)
        out = Path(a.csv).with_name(Path(a.csv).stem + "_predictions.csv"); res.to_csv(out, index=False); print("wrote", out)
