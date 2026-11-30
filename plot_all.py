"""Ενιαίο figure όλων των πειραμάτων: pass@1 ανά μοντέλο και benchmark.

Αντικαθιστά τα per-experiment plots στο paper (4 σελίδες — δεν χωρούν
τέσσερα γραφήματα). Κάθε γραμμή είναι ένα fine-tuned arm, ομαδοποιημένο
κατά πείραμα, και οι κάθετες γραμμές δίνουν τα δύο σημεία αναφοράς (base
χωρίς fine-tuning, clean arm) ώστε κάθε arm να διαβάζεται σε σχέση τους.

Τα νούμερα είναι χειροκίνητο αντίγραφο του Table 2 του paper (ίδια
σύμβαση με το plot_sonar.py): έτσι figure και πίνακας δεν μπορούν να
διαφωνήσουν, και δεν χρειάζεται να διαβαστούν 11 arms από τρεις
διαφορετικές ρίζες (results/eval/, eval/, eval_ms/).

Το πρωτόκολλο μέτρησης (greedy vs n=10) ΔΕΝ σημαίνεται οπτικά — δεν
έχουν τρέξει όλα τα arms με n=10, οπότε μια οπτική διάκριση θα διάβαζε
σαν διαφορά αποτελέσματος αντί για διαφορά μεθόδου. Αναφέρεται στο
caption με λόγια.
"""
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import blended_transform_factory

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Σειρά εμφάνισης από πάνω προς κάτω. Τα "header" slots δεν έχουν δεδομένα —
# είναι οι τίτλοι των πειραμάτων, ώστε κάθε πείραμα να ξεχωρίζει χωρίς
# να χρειάζεται ο αναγνώστης να ανατρέξει σε λεζάντα.
ROWS = [
    ("header", "No fine-tuning"),
    ("data", "base", 60.4, 53.7, 77.5, 63.8),
    ("header", "Core experiment"),
    ("data", "clean", 65.1, 58.0, 76.0, 60.2),
    ("data", "degraded", 59.9, 54.7, 65.0, 53.4),
    ("header", "Exp. 1 — amount of degraded data"),
    ("data", "25% of corpus", 52.4, 46.3, 61.4, 50.8),
    ("data", "50% of corpus", 57.9, 51.2, 67.5, 54.5),
    ("data", "75% of corpus", 58.5, 53.0, 71.2, 58.2),
    ("header", "Exp. 2 — share of degraded files"),
    ("data", "25% degraded", 66.9, 59.2, 71.7, 57.6),
    ("data", "50% degraded", 62.3, 55.1, 72.9, 59.7),
    ("data", "75% degraded", 63.0, 56.8, 73.2, 59.6),
    ("header", "Exp. 3 — defect family in isolation"),
    ("data", "smells only", 62.8, 56.7, 66.1, 54.0),
    ("data", "bugs only", 68.3, 62.8, 78.0, 63.2),
]

PANELS = [("HumanEval", 0), ("HumanEval+", 1), ("MBPP", 2), ("MBPP+", 3)]

# Κοινό εύρος άξονα (points) σε όλα τα panels: τα benchmarks έχουν
# διαφορετικά απόλυτα επίπεδα, αλλά με ίδιο span οι αποστάσεις μεταξύ
# μοντέλων είναι συγκρίσιμες από panel σε panel.
AXIS_SPAN = 20.0

DOT_COLOUR = "#2F3640"
BAND_COLOUR = "#EDEFF2"


def row_positions(rows):
    """Θέσεις y από πάνω προς κάτω (η πρώτη γραμμή ψηλά)."""
    return {index: len(rows) - 1 - index for index in range(len(rows))}


def experiment_bands(rows):
    """(y_low, y_high) για κάθε ομάδα πειράματος, headers συμπεριλαμβανομένων.

    Χρησιμεύει για εναλλασσόμενη σκίαση: η ομαδοποίηση γίνεται ορατή
    χωρίς διαχωριστικές γραμμές που μπερδεύονται με τα reference lines.
    """
    positions = row_positions(rows)
    bands = []
    start = None
    for index, row in enumerate(rows):
        if row[0] == "header":
            if start is not None:
                bands.append((start, index - 1))
            start = index
    if start is not None:
        bands.append((start, len(rows) - 1))
    return [(positions[last] - 0.5, positions[first] + 0.5) for first, last in bands]


def reference_values(rows, column):
    """pass@1 των base / clean arms για το δεδομένο benchmark."""
    lookup = {row[1]: row[2 + column] for row in rows if row[0] == "data"}
    return lookup["base"], lookup["clean"]


def draw():
    positions = row_positions(ROWS)
    figure, axes = plt.subplots(
        1, len(PANELS), sharey=True, figsize=(7.16, 3.9)
    )
    figure.subplots_adjust(
        left=0.275, right=0.985, top=0.895, bottom=0.185, wspace=0.17
    )

    for axis, (title, column) in zip(axes, PANELS):
        for low, high in experiment_bands(ROWS)[::2]:
            axis.axhspan(low, high, color=BAND_COLOUR, zorder=0)

        base_value, clean_value = reference_values(ROWS, column)
        axis.axvline(base_value, color="#8A8F98", linestyle=":", linewidth=1.2, zorder=2)
        axis.axvline(clean_value, color="#8A8F98", linestyle="--", linewidth=1.2, zorder=2)

        values = [row[2 + column] for row in ROWS if row[0] == "data"]
        ys = [positions[i] for i, row in enumerate(ROWS) if row[0] == "data"]
        axis.plot(values, ys, "o", color=DOT_COLOUR, markersize=5, zorder=3)

        centre = (min(values) + max(values)) / 2
        axis.set_xlim(centre - AXIS_SPAN / 2, centre + AXIS_SPAN / 2)
        axis.set_title(title, fontsize=10, fontweight="bold", pad=7)
        axis.xaxis.set_major_locator(MultipleLocator(5))
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.tick_params(axis="y", length=0, labelleft=False)
        axis.tick_params(axis="x", labelsize=8)

    # Τα labels γράφονται χειροκίνητα σε σταθερό x του figure, αριστερά
    # στοιχισμένα: με yticklabels θα ήταν right-aligned και η εσοχή των arms
    # κάτω από τον τίτλο του πειράματος δεν θα φαινόταν.
    label_transform = blended_transform_factory(
        figure.transFigure, axes[0].transData
    )
    for index, row in enumerate(ROWS):
        is_header = row[0] == "header"
        axes[0].text(
            0.006 if is_header else 0.035,
            positions[index],
            row[1],
            transform=label_transform,
            ha="left", va="center", fontsize=8.5,
            fontweight="bold" if is_header else "normal",
            clip_on=False,
        )
    axes[0].set_ylim(-0.6, len(ROWS) - 0.4)

    figure.supxlabel("pass@1 (%)", fontsize=9, y=0.088)
    figure.legend(
        handles=[
            plt.Line2D([], [], color="#8A8F98", linestyle=":", label="base model (no fine-tuning)"),
            plt.Line2D([], [], color="#8A8F98", linestyle="--", label="clean arm"),
        ],
        loc="lower center", ncol=2, fontsize=8.5, frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )
    for extension in ("png", "pdf"):
        path = f"plot_all.{extension}"
        figure.savefig(path, dpi=300, bbox_inches="tight")
        print(f"γράφτηκε: {path}")


if __name__ == "__main__":
    draw()
    plt.show()
