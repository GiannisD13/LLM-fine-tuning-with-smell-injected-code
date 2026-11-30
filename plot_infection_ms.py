"""Τελικό διάγραμμα Μέρους Α2: pass@1 vs ποσοστό μόλυνσης (multi-sample).

Διαβάζει τα eval_ms/ (10 λύσεις/πρόβλημα) αντί για τα single-greedy eval/.

Δύο panels γιατί τα δύο μαζί λένε την πλήρη ιστορία:
- αριστερά οι απόλυτες τιμές (τι απόδοση έχει κάθε μοντέλο)
- δεξιά η paired διαφορά ως προς το clean. Όλα τα μοντέλα αξιολογούνται στα
  ΙΔΙΑ προβλήματα, οπότε η δυσκολία του κάθε προβλήματος ακυρώνεται και το
  σφάλμα μικραίνει δραστικά — εκεί φαίνεται τι ξεχωρίζει πραγματικά από
  τον θόρυβο (τα error bars αριστερά είναι υπερβολικά συντηρητικά).
"""
import json
import math
import os
import statistics as st
import sys

import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Και τα 5 σημεία αξιολογήθηκαν με το ΙΔΙΟ πρωτόκολλο (n=10, temp=0.2) ώστε
# η καμπύλη να είναι δίκαιη — γι' αυτό ξανατρέξαμε και τα clean/degraded.
POINTS = [
    (0, "eval_ms/clean"),
    (25, "eval_ms/inf_25"),
    (50, "eval_ms/inf_50"),
    (75, "eval_ms/inf_75"),
    (100, "eval_ms/degraded"),
]

CURVES = [
    ("HumanEval (base)", "humaneval", False, "r", "-", "o"),
    ("HumanEval+", "humaneval", True, "r", "--", "s"),
    ("MBPP (base)", "mbpp", False, "b", "-", "o"),
    ("MBPP+", "mbpp", True, "b", "--", "s"),
]


def per_problem_scores(directory: str, dataset: str, plus: bool):
    """pass@1 ανά πρόβλημα (κλάσμα επιτυχιών στα n samples).

    Το evalplus θεωρεί μια λύση "plus" σωστή μόνο αν περνάει base ΚΑΙ extra
    tests. Με n λύσεις/πρόβλημα το σκορ κάθε προβλήματος είναι κλάσμα αντί
    για 0/1, που κάνει τον μέσο όρο πιο σταθερό.
    """
    path = os.path.join(directory, f"{dataset}_samples-sanitized_eval_results.json")
    if not os.path.exists(path):
        print(f"προσοχή: λείπει {path}")
        return None
    evaluation = json.load(open(path, encoding="utf-8"))["eval"]
    return {
        task_id: sum(
            1 for s in samples
            if s["base_status"] == "pass" and (not plus or s["plus_status"] == "pass")
        ) / len(samples)
        for task_id, samples in evaluation.items()
    }


def mean_and_error(values):
    n = len(values)
    mean = 100 * sum(values) / n
    sem = 100 * st.stdev(values) / math.sqrt(n) if n > 1 else 0.0
    return mean, sem


percentages = [p for p, _ in POINTS]
fig, (ax_abs, ax_diff) = plt.subplots(1, 2, figsize=(14, 6))

for label, dataset, plus, color, style, marker in CURVES:
    scores = [per_problem_scores(d, dataset, plus) for _, d in POINTS]
    baseline = scores[0]

    absolute = [mean_and_error(list(s.values())) for s in scores]
    ax_abs.errorbar(
        percentages, [m for m, _ in absolute], yerr=[e for _, e in absolute],
        label=label, color=color, linestyle=style, marker=marker,
        capsize=4, markersize=6, linewidth=1.8, elinewidth=1.2, alpha=0.9,
    )

    paired = [mean_and_error([s[t] - baseline[t] for t in baseline]) for s in scores]
    ax_diff.errorbar(
        percentages, [m for m, _ in paired], yerr=[e for _, e in paired],
        label=label, color=color, linestyle=style, marker=marker,
        capsize=4, markersize=6, linewidth=1.8, elinewidth=1.2, alpha=0.9,
    )

    line = "  ".join(f"{m:5.1f}±{e:.1f}" for m, e in absolute)
    diff = "  ".join(f"{m:+5.1f}±{e:.1f}" for m, e in paired[1:])
    print(f"{label:18} abs: {line}")
    print(f"{'':18} Δ vs clean: {diff}")

ax_abs.set_xlabel("Ποσοστό μολυσμένων αρχείων στο training set (%)", fontsize=11)
ax_abs.set_ylabel("pass@1 (%)", fontsize=11)
ax_abs.set_title("Απόλυτη απόδοση", fontsize=12, fontweight="bold")
ax_abs.set_xticks(percentages)
ax_abs.grid(True, linestyle="--", alpha=0.5)
ax_abs.legend(fontsize=9)

ax_diff.axhline(0, color="black", linewidth=1)
ax_diff.set_xlabel("Ποσοστό μολυσμένων αρχείων στο training set (%)", fontsize=11)
ax_diff.set_ylabel("Διαφορά pass@1 ως προς το clean (μονάδες)", fontsize=11)
ax_diff.set_title("Paired διαφορά ως προς το clean (ίδια προβλήματα)",
                  fontsize=12, fontweight="bold")
ax_diff.set_xticks(percentages)
ax_diff.grid(True, linestyle="--", alpha=0.5)
ax_diff.legend(fontsize=9)

fig.suptitle("Επίπεδο μόλυνσης training data και απόδοση μοντέλου "
             "(10 λύσεις/πρόβλημα, error bars = standard error)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("plot_infection_ms.png", dpi=200)
print("→ plot_infection_ms.png")
plt.show()
