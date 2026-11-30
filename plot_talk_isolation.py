"""Talk-version γράφημα Voxxed Days: smells vs bugs σε απομόνωση (MBPP).

Δείχνει ΔΙΑΦΟΡΑ από το clean, όχι απόλυτες τιμές. Δύο λόγοι:
- Το bugs-only βγάζει 78.0 έναντι 77.5 του clean. Σε απόλυτες μπάρες η
  μπάρα του είναι ψηλότερη και το κοινό διαβάζει "τα bugs βελτίωσαν το
  μοντέλο" — η ακριβής ένσταση που έχει ήδη διατυπωθεί πάνω στο figure
  της εργασίας. Ως διαφορά, το +0.5 φαίνεται για αυτό που είναι.
- Το clean του προηγούμενου slide είναι multi-sample (76.0) ενώ εδώ είναι
  greedy (77.5). Με διαφορές δεν εμφανίζονται δύο τιμές για το ίδιο
  μοντέλο σε διαδοχικές διαφάνειες.

Και τα τρία arms (clean, smell, bug) είναι greedy n=1 — ίδιο πρωτόκολλο.
Τα error bars είναι paired standard error ανά πρόβλημα: του bugs-only
περνάει πάνω από το μηδέν, που είναι ακριβώς το σημείο (McNemar exact
p=0.86 στο MBPP — καμία μετρήσιμη διαφορά).
"""
import json
import math
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "talk_isolation_mbpp.png")

CLEAN = "results/eval/clean"
ARMS = [
    ("bugs only", "eval/B_isol/bug"),
    ("smells only", "eval/B_isol/smell"),
]

WHITE = "#FFFFFF"
AMBER = "#FFC857"
MUTED = "#8FB3AD"


def per_problem(directory):
    """pass/fail ανά πρόβλημα (greedy — μία λύση)."""
    path = os.path.join(ROOT, directory, "mbpp_samples-sanitized_eval_results.json")
    evaluation = json.load(open(path, encoding="utf-8"))["eval"]
    return {t: (1.0 if evaluation[t][0]["base_status"] == "pass" else 0.0)
            for t in evaluation}


baseline = per_problem(CLEAN)
labels, deltas, errors = [], [], []
for label, directory in ARMS:
    scores = per_problem(directory)
    diffs = [scores[t] - baseline[t] for t in baseline]
    labels.append(label)
    deltas.append(100 * sum(diffs) / len(diffs))
    errors.append(100 * st.stdev(diffs) / math.sqrt(len(diffs)))

fig, ax = plt.subplots(figsize=(10.5, 4.0))
fig.patch.set_alpha(0)
ax.patch.set_alpha(0)

ys = range(len(labels))
colours = [MUTED, AMBER]
ax.barh(list(ys), deltas, height=0.42, color=colours, zorder=3)
ax.errorbar(deltas, list(ys), xerr=errors, fmt="none", ecolor=WHITE,
            elinewidth=2.0, capsize=7, capthick=2.0, zorder=4)

# Το μηδέν ΕΙΝΑΙ το clean μοντέλο — γι' αυτό είναι γραμμή, όχι μπάρα.
ax.axvline(0, color=WHITE, linewidth=2.2, zorder=5)
ax.text(0.5, len(labels) - 0.40, "clean model", color=WHITE, fontsize=16,
        ha="left", va="bottom", fontweight="bold")

# Το bugs-only ΔΕΝ παίρνει αριθμητικό label. Το +0.5 δεν είναι βελτίωση
# (McNemar exact p=0.86 — 18 προβλήματα κερδήθηκαν, 16 χάθηκαν) και σε μια
# διαφάνεια 40 δευτερολέπτων θα διαβαστεί ως "τα bugs έκαναν καλό στο
# μοντέλο". Στη θέση του αριθμού μπαίνει η ερμηνεία.
for y, delta, error, colour in zip(ys, deltas, errors, colours):
    if delta < 0:
        ax.annotate(f"{delta:.1f}", (delta - error - 0.6, y), ha="right",
                    va="center", fontsize=22, fontweight="bold",
                    color=colour, zorder=6)
    else:
        ax.annotate("no measurable difference", (delta + error + 1.0, y),
                    ha="left", va="center", fontsize=17, color=MUTED,
                    style="italic", zorder=6)

ax.set_yticks(list(ys))
ax.set_yticklabels(labels, fontsize=20, color=WHITE, fontweight="bold")
ax.set_xlabel("MBPP pass@1 — difference from the clean model (points)",
              fontsize=17, color=WHITE, labelpad=12)
ax.set_xlim(-21.5, 13.0)
ax.set_xticks([-15, -10, -5, 0, 5])
ax.tick_params(axis="x", labelsize=15, colors=WHITE, length=0)
ax.tick_params(axis="y", length=0)
ax.xaxis.grid(True, color=WHITE, alpha=0.15, linewidth=1.0)
ax.set_axisbelow(True)
for side in ("top", "right", "left", "bottom"):
    ax.spines[side].set_visible(False)
ax.set_ylim(-0.82, len(labels) - 0.32)

fig.tight_layout()
fig.savefig(OUT, dpi=220, transparent=True)
print(f"γράφτηκε: {OUT}")
for label, delta, error in zip(labels, deltas, errors):
    print(f"  {label:12} {delta:+6.2f} ±{error:.2f}")
