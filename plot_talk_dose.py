"""Talk-version γράφημα Voxxed Days: MBPP vs ποσοστό μόλυνσης.

Διαφορές από το plot_infection_ms.py (που είναι το γράφημα της εργασίας):
- MONO MBPP base. Το HumanEval ανεβαίνει στο 25% (θόρυβος) και σε ομιλία
  40 δευτερολέπτων θα γεννήσει ερώτηση που δεν προλαβαίνει να απαντηθεί.
- Διάφανο background + λευκή γραφή: κάθεται πάνω στο teal gradient του
  Canva χωρίς λευκό κουτί γύρω του.
- Error bars = PAIRED standard error ως προς το clean, όχι unpaired. Όλα
  τα μοντέλα αξιολογούνται στα ίδια 378 προβλήματα, οπότε η δυσκολία
  κάθε προβλήματος ακυρώνεται· τα unpaired (±1.9) θα έκρυβαν το σχήμα.
  Το 0% είναι το σημείο αναφοράς, γι' αυτό δεν έχει bar.
- Το τελευταίο segment σε amber: εκεί είναι η ιστορία (η κατάρρευση).
- Χωρίς λεκτικά annotations — τα λόγια τα κάνει το κείμενο της διαφάνειας,
  δεν διαβάζεται δύο φορές το ίδιο πράγμα.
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
OUT = os.path.join(ROOT, "talk_dose_mbpp.png")

POINTS = [
    (0, "eval_ms/clean", "0%\nclean"),
    (25, "eval_ms/inf_25", "25%"),
    (50, "eval_ms/inf_50", "50%"),
    (75, "eval_ms/inf_75", "75%"),
    (100, "eval_ms/degraded", "100%\ndegraded"),
]

WHITE = "#FFFFFF"
AMBER = "#FFC857"
FAINT = "#FFFFFF"


def per_problem(directory):
    """pass@1 ανά πρόβλημα (κλάσμα επιτυχιών στα 10 samples)."""
    path = os.path.join(ROOT, directory, "mbpp_samples-sanitized_eval_results.json")
    evaluation = json.load(open(path, encoding="utf-8"))["eval"]
    return {
        task: sum(1 for s in samples if s["base_status"] == "pass") / len(samples)
        for task, samples in evaluation.items()
    }


scores = [per_problem(d) for _, d, _ in POINTS]
baseline = scores[0]

means = [100 * sum(s.values()) / len(s) for s in scores]
# paired SEM: διαφορά ανά πρόβλημα ως προς το clean
errors = []
for s in scores:
    diffs = [s[t] - baseline[t] for t in baseline]
    errors.append(100 * st.stdev(diffs) / math.sqrt(len(diffs)) if any(diffs) else 0.0)

xs = [p for p, _, _ in POINTS]

fig, ax = plt.subplots(figsize=(10.5, 5.8))
fig.patch.set_alpha(0)
ax.patch.set_alpha(0)

# Λεπτό οριζόντιο grid μόνο: δίνει αναγνωσιμότητα ύψους χωρίς να κλέβει βλέμμα.
ax.yaxis.grid(True, color=FAINT, alpha=0.18, linewidth=1.0)
ax.set_axisbelow(True)

# Η καμπύλη σε δύο κομμάτια ώστε το τελευταίο βήμα να ξεχωρίζει χρωματικά.
ax.errorbar(xs[:4], means[:4], yerr=errors[:4], color=WHITE, linewidth=3.2,
            marker="o", markersize=11, capsize=6, capthick=2.0,
            elinewidth=2.0, ecolor=WHITE, zorder=3)
ax.errorbar(xs[3:], means[3:], yerr=[errors[3], errors[4]], color=AMBER,
            linewidth=3.2, marker="o", markersize=11, capsize=6, capthick=2.0,
            elinewidth=2.0, ecolor=AMBER, zorder=4)
ax.plot([xs[4]], [means[4]], "o", color=AMBER, markersize=15, zorder=5)

# Τιμές πάνω από κάθε σημείο: το κοινό δεν προλαβαίνει να διαβάσει άξονα.
for x, value, error in zip(xs, means, errors):
    colour = AMBER if x == 100 else WHITE
    ax.annotate(f"{value:.1f}", (x, value + error), textcoords="offset points",
                xytext=(0, 14), ha="center", fontsize=19, fontweight="bold",
                color=colour, zorder=6)

ax.set_xlabel("Share of defective files in the training set",
              fontsize=18, color=WHITE, labelpad=12)
ax.set_ylabel("MBPP pass@1 (%)", fontsize=18, color=WHITE, labelpad=12)
ax.set_xticks(xs)
ax.set_xticklabels([label for _, _, label in POINTS], fontsize=17, color=WHITE)
ax.set_xlim(-9, 109)
ax.set_ylim(62, 79.5)
ax.set_yticks([65, 70, 75])
ax.tick_params(axis="y", labelsize=16, colors=WHITE, length=0)
ax.tick_params(axis="x", colors=WHITE, length=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(WHITE)
ax.spines["bottom"].set_alpha(0.45)
ax.spines["bottom"].set_linewidth(1.4)

fig.tight_layout()
fig.savefig(OUT, dpi=220, transparent=True)
print(f"γράφτηκε: {OUT}")
for x, value, error in zip(xs, means, errors):
    print(f"  {x:3}%  {value:5.2f}  ±{error:.2f} (paired vs clean)")
