import json
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, KeepTogether)
from PIL import Image as PI

M = json.load(open("../outputs/metrics.json"))
W = json.load(open("../outputs/web_model.json"))
INK, ACC, MUT = colors.HexColor("#13232f"), colors.HexColor("#176b87"), colors.HexColor("#546775")
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=24, leading=28, textColor=INK, spaceAfter=4)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=ACC, spaceBefore=12, spaceAfter=5)
body = ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=14.5, textColor=INK, spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11.5, textColor=MUT)
cap = ParagraphStyle("c", parent=small, spaceBefore=3, spaceAfter=8)
bul = ParagraphStyle("bul", parent=body, leftIndent=12, bulletIndent=0, spaceAfter=2)

def img(path, width):
    w, h = PI.open(path).size
    i = Image(path, width=width, height=width * h / w); i.hAlign = "CENTER"; return i
def framed(path, width):
    t = Table([[img(path, width - 4)]], colWidths=[width]); t.hAlign = "CENTER"
    t.setStyle(TableStyle([("BOX", (0,0), (-1,-1), 0.6, colors.HexColor("#c3cfd8")),
                           ("LEFTPADDING",(0,0),(-1,-1),1),("RIGHTPADDING",(0,0),(-1,-1),1),
                           ("TOPPADDING",(0,0),(-1,-1),1),("BOTTOMPADDING",(0,0),(-1,-1),1)])); return t
def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(MUT)
    c.drawString(18*mm, 10*mm, "Student wellbeing predictor | YRBS 2023"); c.drawRightString(A4[0]-18*mm, 10*mm, f"Page {d.page}"); c.restoreState()

doc = SimpleDocTemplate("../Student_Wellbeing_Predictor_Report.pdf", pagesize=A4, leftMargin=18*mm, rightMargin=18*mm,
                        topMargin=16*mm, bottomMargin=18*mm, title="Student wellbeing predictor: project overview",
                        author="Devarshi")
CW = A4[0] - 36*mm
g = M["models"]["Gradient Boosting"]["test"]
s = []
# ---- page 1: overview
s += [Paragraph("Student wellbeing predictor", h1),
      Paragraph("Machine-learning prediction system and website built on the 2023 Youth Risk Behavior Survey (YRBS)", ParagraphStyle("sub", parent=body, textColor=MUT, fontSize=11)),
      Paragraph("Project overview", h2),
      Paragraph("This project turns a survey dataset into a working prediction website. A student's answers about sleep, social media, school life and daily habits are fed to a trained model, which estimates how likely that student is to report poor mental health most of the time or always.", body),
      Paragraph("Pipeline", h2)]
steps = [["1", "Dataset", "student_health_yrbs2023.csv: 20,103 students, 35 columns"],
         ["2", "Preprocessing", f"Kept the {W['n']:,} students who answered the target question; imputed missing answers; one-hot encoded categories; removed columns derived from the target to avoid leakage"],
         ["3", "Model training", "Logistic regression, random forest and gradient boosting; 80/20 stratified split, 5-fold cross-validation, decision threshold chosen on out-of-fold predictions"],
         ["4", "Prediction", "Saved model and a command-line scorer (predict.py) for single students or whole CSV files"],
         ["5", "Website", "Single-page site with input fields; runs the logistic regression in the browser and updates the estimate live"]]
t = Table([[Paragraph(f"<b>{a}</b>", body), Paragraph(f"<b>{b}</b>", body), Paragraph(c, body)] for a, b, c in steps],
          colWidths=[8*mm, 30*mm, CW - 38*mm])
t.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("LINEBELOW",(0,0),(-1,-1),0.4,colors.HexColor("#d3dde4")),
                       ("TEXTCOLOR",(0,0),(0,-1),ACC),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),1)]))
s += [t, Paragraph("Prediction target and inputs", h2),
      Paragraph(f"<b>Target:</b> poor mental health most of the time or always (1 = yes). {W['base_rate']:.1%} of the {W['n']:,} students answered yes.", body),
      Paragraph("<b>Inputs:</b> school-night sleep, social media use, grades, bullying at school and online, feeling close to people at school, physical activity, breakfast, soda, fruit, age, grade and sex. The saved Python model also uses race/ethnicity, sleeping place and a few more.", body),
      Paragraph("Model accuracy (held-out test set, 3,141 students)", h2)]
rows = [["Model", "AUC", "Precision", "Recall", "F1"]]
for n, r in M["models"].items():
    t_ = r["test"]; rows.append([n + (" (best)" if n == "Gradient Boosting" else ""), f"{t_['roc_auc']:.3f}", f"{t_['precision']:.2f}", f"{t_['recall']:.2f}", f"{t_['f1']:.2f}"])
rows.append(["Logistic Regression (website, 13 inputs)", f"{W['auc_test']:.3f}", "-", "-", "-"])
tb = Table(rows, colWidths=[CW*0.46] + [CW*0.135]*4)
tb.setStyle(TableStyle([("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9.5),
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#d9ecf3")),("TEXTCOLOR",(0,0),(-1,-1),INK),
    ("ALIGN",(1,0),(-1,-1),"RIGHT"),("LINEBELOW",(0,0),(-1,-1),0.4,colors.HexColor("#d3dde4")),
    ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
s += [tb, Spacer(1, 5),
      Paragraph("An AUC of 0.5 is a coin flip and 1.0 is perfect. About 0.74 is a moderate result: the answers carry a real signal, but many students with identical answers still differ. The strongest predictors were sex, school-night sleep, feeling close to people at school, bullying and social media use.", body),
      Paragraph("Limits: survey data shows association, not cause. This is a learning demo, not a diagnostic or screening tool.", small),
      PageBreak()]
# ---- page 2: working UI
s += [Paragraph("Working UI", h1),
      Paragraph("The website opens with a typical student's answers already filled in. Changing any dropdown recalculates the estimate instantly.", body),
      framed("ui_default.png", CW),
      Paragraph("Screenshot 1. Input form (left) and live model estimate (right): 27%, shown against the 31% survey average. The panel lists which answers moved the estimate.", cap),
      ]
s += [PageBreak()]
# ---- page 3: scenarios
s += [Paragraph("Prediction output", h1),
      Paragraph("The same page with different answers entered. The estimate changes with the inputs.", body),
      Paragraph("Higher-risk answers", h2),
      framed("ui_high.png", CW * 0.68),
      Paragraph("Screenshot 2. Female student, 4 hours of sleep or less, social media more than once an hour, bullied at school and online, strongly disagrees that she feels close to people at school, no breakfast: <b>89%, much higher than average</b>.", cap),
      Paragraph("Lower-risk answers", h2),
      framed("ui_low.png", CW * 0.68),
      Paragraph("Screenshot 3. Male student, 9 hours of sleep, social media about once a week, strongly agrees he feels close to people at school, active 7 days, breakfast every day, no soda: <b>3%, lower than average</b>.", cap),
      PageBreak()]
# ---- page 4: model details
s += [Paragraph("Model details", h1),
      Paragraph("The page includes a section explaining how the model was built and how the three models compare.", body),
      framed("ui_about.png", CW),
      Paragraph("Screenshot 4. The expanded &quot;How this model was built&quot; section.", cap),
      Paragraph("Evaluation charts", h2),
      framed("../outputs/evaluation.png", CW),
      Paragraph("Figure 1. Left: ROC curves for all three models on the test set. Middle: permutation importance of the top features (drop in AUC when a feature is shuffled). Right: calibration, showing predicted probabilities against observed rates.", cap),
      Paragraph("Files: train.py (training and evaluation), export_web.py (website model), web/index.html (website), predict.py (command-line scoring), outputs/ (saved model and metrics).", small)]
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print("ok")
