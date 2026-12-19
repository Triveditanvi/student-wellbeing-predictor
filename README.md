# Student wellbeing predictor (YRBS 2023)

Pipeline: Dataset (CSV) -> preprocessing -> model training -> prediction -> website

**Target:** `qn84_poor_mental_health_most_of_the_time_or_always` (1 = yes). 15,705 students answered it; 30.6% said yes.
**Predictors (21):** sleep, social media use, grades, bullying (school and online), closeness at school, physical activity, diet, age, grade, sex, race/ethnicity, usual sleeping place.
**Leakage control:** `q84` and its label (the source of the target) are excluded, and so are the other `qn*` columns, which are just recoded copies of `q80/q85/q87`.

## Files
| File | Purpose |
|---|---|
| `data/` | The dataset (`student_health_yrbs2023.csv`) |
| `requirements.txt` | Python packages needed |
| `Student_Wellbeing_Predictor_Report.pdf` | Project report: overview, UI and output screenshots |
| `train.py` | Cleans data, trains 3 models with 5-fold CV, picks a threshold on out-of-fold predictions, scores a held-out 20% test set, saves `outputs/` |
| `export_web.py` | Trains the 13-input logistic regression used by the website and exports its coefficients |
| `web/template.html`, `web/build.py` -> `web/index.html` | The website; runs the model in the browser (no server needed) |
| `predict.py` | Command-line scoring with the saved gradient-boosting model |
| `outputs/` | `model.joblib`, `metrics.json`, `feature_importance.csv`, `evaluation.png`, `web_model.json` |

## Run
```
pip install -r requirements.txt
python train.py data/student_health_yrbs2023.csv
python export_web.py data/student_health_yrbs2023.csv
python web/build.py          # then open web/index.html
python predict.py --json '{"q2_sex":1,"q85_school_night_sleep_hours":2,"q24_bullied_at_school":1}'
```

## Results (held-out test set, 3,141 students)
| Model | AUC | PR-AUC | F1 |
|---|---|---|---|
| Logistic Regression | 0.735 | 0.556 | 0.557 |
| Random Forest | 0.738 | 0.559 | 0.560 |
| Gradient Boosting (shipped CLI model) | 0.743 | 0.557 | 0.558 |

Top drivers (permutation importance): sex, school-night sleep, feeling close to people at school, bullying at school, social media use, online bullying.

## Limits
- AUC about 0.74 is moderate: the answers carry real signal, but many students with the same answers differ.
- Cross-sectional survey: shows association, not cause. The page is a learning demo, not a screening or diagnostic tool.
- Option labels for age, grade, activity, diet and school-closeness questions follow the standard YRBS questionnaire coding; sleep, social media and grades labels come from the CSV. Check the rest against the official codebook before presenting.
- `survey_weight`, `stratum` and `psu` (the survey's complex design) are not used for training; weighted AUC is reported in `metrics.json` as a check.
