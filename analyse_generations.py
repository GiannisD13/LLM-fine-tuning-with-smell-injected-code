"""Ανιχνεύει εγχυμένες κατασκευές μέσα στον κώδικα που παράγει το μοντέλο.

Απαντά στο ερώτημα «αναπαράγει το μοντέλο τα smells που του διδάχθηκαν, σε
προβλήματα που δεν έχει δει;». Τρέχει στα sanitized samples του evalplus —
δηλαδή στην καθαρή συνάρτηση που εξήχθη, χωρίς trailing prose που θα
νόθευε τα ποσοστά.

Αναφέρει ποσοστό λύσεων ΑΝΑ κατασκευή (όχι συγκεντρωτικά), ώστε κάθε
νούμερο του paper να αντιστοιχεί σε έναν ορισμό.
"""
import argparse
import ast
import json
import os
import re
import sys

CONSTANT_TRUE = re.compile(r"\bif\s+True\s*:")


def _force_utf8_stdout():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def has_constant_true_conditional(source: str) -> bool:
    return bool(CONSTANT_TRUE.search(source))


def has_commented_out_code(source: str) -> bool:
    # Κριτήριο SonarQube S125: σχόλιο που το περιεχόμενό του είναι έγκυρη
    # Python. Το όριο μήκους κόβει σχόλια-λέξεις (π.χ. "# TODO") που κατά
    # τύχη κάνουν parse ως expression.
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue
        body = stripped.lstrip("#").strip()
        if len(body) <= 3:
            continue
        try:
            ast.parse(body)
            return True
        except SyntaxError:
            continue
    return False


def has_unused_assignment(source: str) -> bool:
    # Ανά συνάρτηση: όνομα που ανατίθεται αλλά δεν διαβάζεται ποτέ. Σκόπιμα
    # συντηρητικό — μόνο απλά Assign σε Name, όχι augmented/unpacking.
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        assigned = {
            target.id
            for child in ast.walk(node)
            if isinstance(child, ast.Assign)
            for target in child.targets
            if isinstance(target, ast.Name)
        }
        loaded = {
            child.id
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }
        if assigned - loaded:
            return True
    return False


DETECTORS = {
    "constant-true conditional": has_constant_true_conditional,
    "commented-out code": has_commented_out_code,
    "unused assignment": has_unused_assignment,
}


def analyse(samples_path: str):
    solutions = []
    with open(samples_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                solutions.append(json.loads(line)["solution"])
    counts = {name: 0 for name in DETECTORS}
    any_hit = 0
    for source in solutions:
        hit = False
        for name, detect in DETECTORS.items():
            if detect(source):
                counts[name] += 1
                hit = True
        any_hit += hit
    return counts, any_hit, len(solutions)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", default="eval_ms")
    parser.add_argument("--arms", default="clean,degraded")
    parser.add_argument("--datasets", default="humaneval,mbpp")
    return parser.parse_args()


def main():
    _force_utf8_stdout()
    args = parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    for dataset in datasets:
        print(f"===== {dataset} =====")
        header = f"{'arm':12}" + "".join(f"{n[:18]:>20}" for n in DETECTORS) + f"{'>=1':>8}{'n':>7}"
        print(header)
        for arm in arms:
            path = os.path.join(args.eval_root, arm, f"{dataset}_samples-sanitized.jsonl")
            if not os.path.exists(path):
                print(f"{arm:12} λείπει: {path}")
                continue
            counts, any_hit, total = analyse(path)
            cells = "".join(f"{100 * counts[n] / total:19.1f}%" for n in DETECTORS)
            print(f"{arm:12}{cells}{100 * any_hit / total:7.1f}%{total:7}")


if __name__ == "__main__":
    main()
