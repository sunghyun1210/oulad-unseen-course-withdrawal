"""Build slides/Lee_SungHyun_Slides.pptx (12 slides) with speaker notes from docs/presentation_script.md,
then export slides/Lee_SungHyun_Slides.pdf through PowerPoint (Windows only, optional)."""
import re, pathlib, subprocess
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION

R = pathlib.Path(__file__).resolve().parent.parent
NAVY = RGBColor(0x0B, 0x3D, 0x66); INK = RGBColor(0x1D, 0x24, 0x33); GREY = RGBColor(0x5A, 0x63, 0x72)
PALE = RGBColor(0xEE, 0xF3, 0xF8); BLUE = RGBColor(0x1F, 0x77, 0xB4); RED = RGBColor(0xD6, 0x27, 0x28)
ORANGE = RGBColor(0xE8, 0x8A, 0x1A); WHITE = RGBColor(255, 255, 255); LBLUE = RGBColor(0x9F, 0xC4, 0xE8)

notes = {int(m.group(1)): m.group(2).strip() for m in re.finditer(
    r"\*\*Slide (\d+)[^\n]*\n(.*?)(?=\n\n\*\*Slide|\Z)", (R/"docs/presentation_script.md").read_text(encoding="utf-8"), re.S)}
assert len(notes) == 13
prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]

def tb(s, x, y, w, h, paras, size=22, color=INK, bold=False, align=None, anchor=None, after=8):
    t = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = t.text_frame; tf.word_wrap = True
    if anchor: tf.vertical_anchor = anchor
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if align: para.alignment = align
        for txt, b in (p if isinstance(p, list) else [(p, bold)]):
            r = para.add_run(); r.text = txt; r.font.size = Pt(size); r.font.bold = b; r.font.color.rgb = color; r.font.name = "Calibri"
        para.space_after = Pt(after)
    return t

def bullets(s, x, y, w, h, items, size=22):
    return tb(s, x, y, w, h, [[("• ", False)] + (i if isinstance(i, list) else [(i, False)]) for i in items], size)

def box(s, x, y, w, h, fill=PALE, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h)); b.fill.solid(); b.fill.fore_color.rgb = fill
    if line: b.line.color.rgb = line; b.line.width = Pt(1.5)
    else: b.line.fill.background()
    b.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: b.adjustments[0] = 0.06
    return b

def label(b, paras, size=18, color=INK, bold=False, align=PP_ALIGN.CENTER):
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); para.alignment = align
        for txt, bb in (p if isinstance(p, list) else [(p, bold)]):
            r = para.add_run(); r.text = txt; r.font.size = Pt(size); r.font.bold = bb; r.font.color.rgb = color; r.font.name = "Calibri"

TOTAL = 13
def slide(n, section, title):
    s = prs.slides.add_slide(blank); s.notes_slide.notes_text_frame.text = notes[n]
    tb(s, .7, .3, 8, .35, [section.upper()], 13, BLUE, True)
    tb(s, .7, .62, 12, .8, [title], 30, NAVY, True)
    tb(s, 11.9, 7.0, 1.0, .35, [f"{n}"], 12, GREY, align=PP_ALIGN.RIGHT)
    return s

def takeaway(s, text, y=6.3):
    b = box(s, .7, y, 11.95, .65, NAVY); label(b, [text], 19, WHITE, True)

def pic(s, name, x, y, w): s.shapes.add_picture(str(R/"report"/name), Inches(x), Inches(y), width=Inches(w))

# 1 title
s = prs.slides.add_slide(blank); s.notes_slide.notes_text_frame.text = notes[1]
s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
tb(s, .8, .7, 12, .5, ["EARLY WITHDRAWAL PREDICTION · OPEN UNIVERSITY DATA (OULAD)"], 17, LBLUE, True)
tb(s, .8, 1.2, 12, 2.0, ["Early Warning for a New Course:", "How Much Is Lost, and What Helps?"], 48, WHITE, True, after=2)
tb(s, .8, 3.25, 12, .6, ["Which student features transfer when a model meets a course it has never seen"], 22, RGBColor(0xDB, 0xE8, 0xF5))
for i, (h, d, c) in enumerate((("Train on past courses", "outcomes known", WHITE), ("Test on an unseen course", "no outcomes yet", ORANGE), ("How much is lost?", "gap = mixed − unseen AUC", WHITE))):
    b = box(s, .8 + i*4.1, 4.2, 3.4, 1.15, WHITE, c)
    label(b, [[(h, True)], d], 18, INK)
    if i < 2:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(4.28 + i*4.1), Inches(4.58), Inches(.4), Inches(.38)); ar.fill.solid(); ar.fill.fore_color.rgb = LBLUE; ar.line.fill.background()
tb(s, .8, 5.95, 12, 1.2, ["SungHyun Lee · CSC 586 Data Mining Methods · December 2026", "Instructor: Dr. Debesh Jha · Individual project"], 17, RGBColor(0xC5, 0xD6, 0xE8))

# 2 situation
s = slide(2, "1 Context", "A model trained on past courses must work on a new one")
steps = [("Past courses", "outcomes known:\nwho withdrew?", BLUE), ("Train a model", "learn which early\nbehaviour predicts it", GREY), ("New course", "no outcomes yet:\nwho will withdraw?", RED)]
for i, (h, d, c) in enumerate(steps):
    b = box(s, .7 + i*4.15, 1.4, 3.5, 1.45, WHITE, c); label(b, [[(h, True)], d], 19, INK)
    if i < 2:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(4.28 + i*4.15), Inches(1.95), Inches(.5), Inches(.4)); a.fill.solid(); a.fill.fore_color.rgb = NAVY; a.line.fill.background()
tb(s, .7, 3.0, 11.95, .8, [[("• Usual evaluation: ", True), ("random split of students across all courses. The model has already seen every course, so results may look better than real use.", False)]], 19)
b = box(s, .7, 3.85, 11.95, 1.85, PALE)
label(b, [[("Starting point: Lim (2026) [1], benchmark on OULAD", True)],
          "• Fixed, untuned models tested on whole unseen courses (day 28)",
          [("• AUROC ", False), ("0.716 on mixed splits → 0.661 on unseen courses", True)],
          "• Adding submission features hurt; attributed to different assessment schedules, but not tested",
          [("This project: ", True), ("tuned models, and which student representation transfers", False)]], 17, INK, False, PP_ALIGN.LEFT)
tb(s, .7, 5.75, 11.95, .5, ["Related work on cross-course transfer: Boyer & Veeramachaneni [9], [10]; Ding et al. [11]; Swamy et al. [12]"], 15, GREY)
takeaway(s, "Question: how much is lost on an unseen course, and which features help?")

# 3 questions
s = slide(3, "1 Context", "Three questions")
rows = [("Q1", "How large is the loss on an unseen course when models are tuned?", "slide 7"),
        ("Q2", "Which description of a student transfers best?", "slide 8"),
        ("Q3", "Do fewer features (PCA, PPCA, LDA) keep the performance?", "slide 9")]
for i, (q, qq, ref) in enumerate(rows):
    y = 1.6 + i*1.6
    b = box(s, .7, y, 1.3, 1.35, NAVY); label(b, [q], 28, WHITE, True)
    b = box(s, 2.15, y, 8.0, 1.35, PALE); label(b, [qq], 24, INK, False, PP_ALIGN.LEFT)
    tb(s, 10.4, y + .4, 2.3, .6, ["→ " + ref], 18, GREY)
tb(s, .7, 6.4, 12, .5, ["Answered one by one after the setup."], 18, GREY)

# 4 data and task
s = slide(4, "2 Setup", "OULAD: predict who withdraws after day d, in 7 courses")
for i, (num, lab) in enumerate((("7", "courses"), ("22", "offerings"), ("32,593", "student enrollments"))):
    b = box(s, .7 + i*4.15, 1.6, 3.7, 1.5, PALE); label(b, [[(num, True)], lab], 24, NAVY)
    b.text_frame.paragraphs[0].runs[0].font.size = Pt(44)
bullets(s, .7, 3.4, 11.95, 3.3, [
    [("Data: ", True), ("Open University Learning Analytics Dataset (OULAD) [2]", False)],
    [("Offering: ", True), ("one run of a course in a given semester.", False)],
    [("Task: ", True), ("at day d after the start, which students still enrolled will withdraw later? Cutoffs d = 0, 7, 14, 28, 42, 56.", False)],
    [("Metric: AUC", True), (" = chance that a student who withdraws is ranked above one who stays. 0.5 = random guess, 1.0 = perfect.", False)],
    [("Expect modest values (about 0.60–0.66): ", False), ("so the comparison under one fixed protocol is what matters.", True)]], 22)

# 5 design diagram
s = slide(5, "2 Setup", "Transfer is measured by holding out a whole course")
codes = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
def row(y, name, mode):
    tb(s, .7, y - .02, 2.2, .5, [name], 20, NAVY, True)
    for i, c in enumerate(codes):
        x = 3.0 + i*1.38
        if mode == "mixed":
            b = box(s, x, y, 1.2, .8, BLUE); label(b, [c], 16, WHITE, True)
            t = box(s, x + .85, y + .55, .3, .2, ORANGE, shape=MSO_SHAPE.RECTANGLE)
        else:
            test = (i == 6); b = box(s, x, y, 1.2, .8, ORANGE if test else BLUE); label(b, [c], 16, WHITE, True)
row(1.75, "Mixed", "mixed"); row(3.35, "Unseen", "unseen")
tb(s, 3.0, 2.6, 9.6, .5, ["Students split at random: the model has seen every course (orange = held-out students)."], 16, GREY)
tb(s, 3.0, 4.2, 9.6, .5, ["Train on 6 courses, test on the 7th; repeat for each course (orange = unseen course)."], 16, GREY)
bullets(s, .7, 4.85, 11.95, 1.5, [
    [("gap = mixed AUC − unseen AUC", True), ("; gap near 0 means the model transfers.", False)],
    "Average of per-course AUCs (pooling would mix in base-rate differences). Tuning only inside training courses; shuffled-label AUC 0.49."], 20)

# 6 representations
s = slide(6, "2 Setup", "We compare four ways to describe a student")
cards = [("A  Summary (20)", "Totals per student, e.g. active-day ratio, missed assessments, studied credits.", BLUE),
         ("B  Course-relative (12)", "Same activity as a percentile among classmates of the same offering.", RED),
         ("C  Click matrix", "Clicks per student per day: the full raw activity record.", GREY),
         ("D  Compressed", "PCA, probabilistic PCA [6] or LDA applied to C.", ORANGE)]
for i, (h, d, c) in enumerate(cards):
    x = .7 + i*3.02
    b = box(s, x, 1.6, 2.85, 2.35, WHITE, c); label(b, [[(h, True)], d], 17, INK)
b = box(s, .7, 4.25, 11.95, 1.55, PALE)
label(b, [[("Why B? ", True), ("120 clicks means different things in a heavy course and a light one. Illustration: 120 clicks = 40th percentile in one course, 90th in another.", False)],
          [("B uses the unlabeled feature distribution of the test offering, never its outcomes.", True)]], 19, INK, False, PP_ALIGN.LEFT)
tb(s, .7, 6.1, 12, .5, ["Models: logistic regression (LR), LightGBM [4], random forest (RF) [3], tuned inside the training courses."], 18, GREY)

# 7 Q1 chart
s = slide(7, "3 Results · Q1", "Q1: the gap is near zero for LR, about 0.02 for trees")
cd = CategoryChartData(); cd.categories = ["LR", "LightGBM", "RF"]
cd.add_series("A, day 28", (0.001, 0.022, 0.017)); cd.add_series("A, day 56", (0.009, 0.021, 0.014))
cd.add_series("B, day 28", (0.002, 0.018, 0.012)); cd.add_series("B, day 56", (0.002, 0.038, 0.025))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(.6), Inches(1.45), Inches(7.2), Inches(4.8), cd); ch = gf.chart
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(14)
ch.has_title = True; ch.chart_title.text_frame.text = "gap = mixed AUC − unseen AUC (lower = transfers better)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14); ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = False
for ser, col in zip(ch.plots[0].series, (RGBColor(0x6E, 0xA8, 0xD6), BLUE, RGBColor(0xEE, 0x8A, 0x8A), RED)):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col
pl = ch.plots[0]; pl.gap_width = 60; pl.has_data_labels = True; dl = pl.data_labels; dl.number_format = "0.000"; dl.number_format_is_linked = False
dl.font.size = Pt(11); dl.position = XL_LABEL_POSITION.OUTSIDE_END
ch.category_axis.tick_labels.font.size = Pt(16); ch.value_axis.tick_labels.font.size = Pt(12); ch.value_axis.maximum_scale = 0.045; ch.value_axis.minimum_scale = 0
ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
bullets(s, 8.1, 1.6, 4.6, 4.7, ["Tuned LR: gap close to zero.", "LightGBM and RF: about 0.01–0.04.",
    "Capacity sweep fits this: shallow RF gap 0.002, deep RF 0.025.", "More tuning changes AUC by at most 0.009.",
    "Partial replication of Lim: mixed 0.707 (0.716), unseen 0.673 (0.661)."], 19)
takeaway(s, "Transfer loss depends on the model: small for tuned LR, larger for trees")

# 8 Q2
s = slide(8, "3 Results · Q2", "Q2: course-relative features help a little, but not reliably")
pic(s, "fig_r1_auc_cutoffs.png", .6, 1.45, 6.6)
bullets(s, 7.4, 1.5, 5.3, 4.9, [
    [("LR: B − A = ", False), ("+0.018", True), (" at day 28 and 56, same in all 5 seeds", False)],
    "Trees: gain at day 28, reversed at day 56",
    "By offering: B wins 15 of 22 (p = 0.028)",
    [("By course: B wins ", False), ("4 of 7", True), ("; bootstrap interval −0.002 to 0.033", False)],
    "Largest gain in course GGG (first assessment due day 61): 0.524 → 0.597",
    "Cold start (few students on day one): percentiles from 50 students gave the same gain"], 19)
takeaway(s, "Small gain, not established at the course level")

# 9 Q3
s = slide(9, "3 Results · Q3", "Q3: compressing the click matrix did not help")
pic(s, "fig_r3_pca.png", .6, 1.45, 6.6)
bullets(s, 7.4, 1.5, 5.3, 4.9, [
    "PCA, PPCA and LDA are below summary features A at every cutoff",
    [("Raw matrix C (0.553) is no better than PCA (0.561): compression alone does ", False), ("not", True), (" explain the loss", False)],
    "Control: PCA on dense A (20 → 10) gives the same AUC as A, so fewer features are not harmful in themselves",
    "Only component 1 carries signal; component 2 mostly encodes the course"], 19)
takeaway(s, "The click matrix holds little course-independent signal")

# 10 practice
s = slide(10, "3 Results · Use", "It can prioritise support, but not judge individuals")
pic(s, "fig_r2_pr.png", .6, 1.45, 6.6)
tb(s, .7, 5.75, 6.5, .4, ["Precision–recall analysis for imbalanced targets [8]"], 13, GREY)
bullets(s, 7.4, 1.5, 5.3, 4.9, [
    "F1 ≈ flag-everyone F1 (0.288 vs 0.26–0.31): nearly uninformative",
    "Accuracy misleading: predicting nobody scores 0.83",
    "Flag the top 20% of a course (day 28): precision 0.28 vs 0.17 by chance; finds 32% of students who withdraw",
    "Finds students who withdraw within 14 days, not later ones; in course GGG 74% of them look like students who stay"], 19)
takeaway(s, "Flagging the top 20% of a course: precision 0.28 vs 0.17 by chance")

# 11 holds elsewhere
s = slide(11, "3 Results · Checks", "Elsewhere, the gap stays near zero and B does not help")
box(s, .7, 1.5, 5.85, 4.5, WHITE, BLUE); box(s, 6.8, 1.5, 5.85, 4.5, WHITE, GREY)
tb(s, .95, 1.65, 5.4, 4.2, [[("Two other course datasets", True)], "KDD Cup 2015 (39 courses) and XuetangX (19 courses); untuned, one seed (data: Zenodo record 5913337)",
    [("• Gap near zero again", True)], [("• Course-relative features (B) not better than summary features (A)", True)],
    "Different outcome and features: a supplementary check, not a replication"], 20, INK, after=12)
tb(s, 7.05, 1.65, 5.4, 4.2, [[("Other checks on OULAD", True)], "• Meta-features, CORAL, course ensembles, trend features: up to +0.013 on A, none on B",
    "• SHAP [5]: schedule feature n_due rises 0.08 → 0.21 on a new course, which may explain why trees lose more",
    "• Subgroups (age, education, IMD): descriptive only"], 20, INK, after=12)
takeaway(s, "Supplementary check: different outcomes and features, untuned, one seed")

# 12 conclusion
s = slide(12, "4 Wrap-up", "Summary")
b = box(s, .7, 1.45, 11.95, 1.05, NAVY)
label(b, ["On these data, a tuned simple model transfers to a new course with little loss; the representations I tried add little."], 21, WHITE, True)
for i, (q, a) in enumerate((("Q1", "Tuned LR loses almost nothing; trees about 0.02 AUC."),
                            ("Q2", "Course-relative features: small gain, not reliable across courses."),
                            ("Q3", "Compression did not help."))):
    y = 2.75 + i*1.1
    b = box(s, .7, y, 1.0, .9, BLUE); label(b, [q], 20, WHITE, True)
    b = box(s, 1.85, y, 5.6, .9, PALE); label(b, [a], 18, INK, False, PP_ALIGN.LEFT)
b = box(s, 7.75, 2.75, 4.9, 1.45, WHITE, NAVY)
label(b, [[("So what: ", True), ("start with a simple tuned model, and evaluate by holding out whole courses.", False)]], 19, INK, False, PP_ALIGN.LEFT)
tb(s, 7.75, 4.4, 4.9, 1.8, [[("Limits: ", True), ("one institution, 7 courses; other datasets untuned, one seed.", False)],
    [("Next: ", True), ("more courses (Q2 is uncertain with 7); time-ordered evaluation (held-out courses are not always later); formal subgroup analysis (AUC and flag rates differ by group).", False)]], 15, GREY, after=6)
tb(s, .7, 6.55, 11, .4, ["AI-tool use is stated in the report. Code, seeds, versions: README."], 13, GREY)

# 13 references
s = slide(13, "4 Wrap-up", "References")
REFS = ["[1] M. Lim, “Student-disjoint cross-module benchmarking for calibrated early warning in online learning,” Int. J. Adv. Comput. Sci. Appl. (IJACSA), vol. 17, no. 9, pp. 617–623, 2026.",
 "[2] J. Kuzilek, M. Hlosta, and Z. Zdrahal, “Open University Learning Analytics dataset,” Scientific Data, vol. 4, Art. no. 170171, 2017.",
 "[3] F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.",
 "[4] G. Ke et al., “LightGBM: A highly efficient gradient boosting decision tree,” in Proc. NeurIPS, 2017, pp. 3146–3154.",
 "[5] S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in Proc. NeurIPS, 2017, pp. 4765–4774.",
 "[6] M. E. Tipping and C. M. Bishop, “Probabilistic principal component analysis,” J. R. Stat. Soc. B, vol. 61, no. 3, pp. 611–622, 1999."]
REFS2 = ["[7] J. Platt, “Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,” in Advances in Large Margin Classifiers, MIT Press, 1999, pp. 61–74.",
 "[8] T. Saito and M. Rehmsmeier, “The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,” PLoS ONE, vol. 10, no. 3, e0118432, 2015.",
 "[9] S. Boyer and K. Veeramachaneni, “Transfer learning for predictive models in massive open online courses,” in Proc. AIED, 2015, pp. 54–63.",
 "[10] S. Boyer and K. Veeramachaneni, “Robust predictive models on MOOCs: Transferring knowledge across courses,” in Proc. EDM, 2016.",
 "[11] M. Ding, Y. Wang, E. Hemberg and U.-M. O’Reilly, “Transfer learning using representation learning in massive open online courses,” in Proc. LAK, 2019, pp. 145–154.",
 "[12] V. Swamy, M. Marras and T. Käser, “Meta transfer learning for early success prediction in MOOCs,” in Proc. ACM L@S, 2022."]
tb(s, .7, 1.5, 5.95, 5, REFS, 13, INK, after=7)
tb(s, 6.85, 1.5, 5.85, 5, REFS2, 13, INK, after=7)
tb(s, .7, 6.4, 12, .5, ["Additional datasets: KDD Cup 2015 and XuetangX, processed copies from Zenodo record 5913337."], 13, GREY)

import os
OUT = pathlib.Path(os.environ.get("S32_OUT", R / "slides"))   # set S32_OUT to build elsewhere (e.g. when the file is open in PowerPoint)
OUT.mkdir(parents=True, exist_ok=True)
pptx_path = OUT / "Lee_SungHyun_Slides.pptx"
prs.save(pptx_path); print("saved", pptx_path)
ps = ("$p=New-Object -ComObject PowerPoint.Application;$d=$p.Presentations.Open('%s',1,0,0);"
      "$d.SaveAs('%s',32);$d.Close();$p.Quit()") % (pptx_path, OUT / "Lee_SungHyun_Slides.pdf")
r = subprocess.run(["powershell", "-Command", ps], capture_output=True, text=True); print("pdf export:", r.returncode, r.stderr[-200:])
