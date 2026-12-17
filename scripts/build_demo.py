"""Build the offline report from a snapshot or fresh experiment outputs."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wmlab.horizon import RolloutCurve

SNAPSHOT = ROOT / "assets" / "rollouts.json"


def extract(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf8"))

    def rows(name):
        with (folder / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    val = read("02_world_model_pendulum.json")
    channel = read("04_channel.json")
    for key in ("seed", "env", "model", "train", "data"):
        if val["config"][key] != channel["config"][key]:
            raise ValueError(f"Mismatched runs: {key}")
    curves = {}
    for loop in ("open", "closed"):
        short = RolloutCurve.from_result(val[f"curve_{loop}_loop"])
        long = RolloutCurve.from_result(channel[f"offline_curve_{loop}_global"], pooled=True)
        if short.steps != long.steps:
            raise ValueError("Mismatched evaluation grids")
        curves[loop] = dict(steps=short.steps, point=short.pointwise,
                            prefix=short.cumulative, held=long.pointwise)
    seeds = rows("07_seeds_threshold.csv")
    tasks = rows("16_task_horizon.csv")
    return dict(curves=curves, seed=val["config"]["seed"],
                seeds=[float(r["open_sparse"]) for r in seeds if float(r["threshold"]) == .05],
                tasks=[[int(r["T"]), float(r["tx_rate"]), float(r["mean_dist"]),
                        float(r["escape_rate"])] for r in tasks if r["estimator"] == "model"])


def report(data):
    from wmlab.horizon import reliable_horizon
    table = {}
    for loop, c in data["curves"].items():
        curve = RolloutCurve(c["steps"], c["point"], c["prefix"])
        table[loop] = [[*curve.compare(i / 100),
                        reliable_horizon(c["steps"], c["held"], i / 100)]
                       for i in range(1, 21)]
        print(loop, *[f"{h:.2f}" if h is not None else "未越阈" for h in table[loop][4]])
    values = data["seeds"]
    print(f"Open @ 0.05 (n={len(values)}): {statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}")
    return dict(data, table=table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, help="Directory containing runs 02, 04, 07, 16")
    parser.add_argument("--save-snapshot", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "demo.html")
    args = parser.parse_args()
    data = extract(args.outputs) if args.outputs else json.loads(SNAPSHOT.read_text(encoding="utf8"))
    payload = json.dumps(report(data), allow_nan=False)
    if args.save_snapshot:
        SNAPSHOT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    template = (ROOT / "scripts/demo.template.html").read_text(encoding="utf8")
    args.out.write_text(template.replace("__REPORT__", payload), encoding="utf8")
