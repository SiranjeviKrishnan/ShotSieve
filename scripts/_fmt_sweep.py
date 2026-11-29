import ast
import sys

for line in sys.stdin:
    if "] {" not in line:
        continue
    i = line.index("] {")
    a = line[: i + 1]
    d = ast.literal_eval(line[i + 2 :])
    print(
        a.replace("cs.", ""),
        "| strg",
        d["stranger_cut_rate"],
        d["stranger_pairs"],
        "best3",
        d["ref_best_rate"],
        "gap",
        d["ref_gap"],
        "cont",
        d["containment"],
        "nocut",
        d["no_cut_without_warning"],
        "sil",
        d["silent_miss"],
        "fa",
        d["false_alarm_rate"],
        "pt",
        d["point_contains_rate"],
        flush=True,
    )
