"""Collect the primary P2 results with common protocol and budget checks."""
import argparse
import json
from pathlib import Path

from protocol import write_json


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    records = {}
    shared = None
    for arm in ("R0", "R2", "R6"):
        run = args.out / (arm + "_seed42")
        protocol = read(run / "protocol.json")
        common = {key: protocol[key] for key in (
            "git", "seed", "detector_init_sha256", "pretrained_sha256", "train_manifest",
            "val_manifest", "val_annotations_sha256", "gpu", "torch", "ultralytics")}
        if shared is None:
            shared = common
        if common != shared:
            raise ValueError("Arms differ on frozen comparison variables")
        history = read(run / "history.json")
        if [row["epoch"] for row in history] != list(range(1, 101)):
            raise ValueError("Incomplete epoch history")
        best = read(run / "best_metrics.json")
        robust = read(run / "posteval/robustness.json")
        if best["epoch"] != max(history, key=lambda row: row["validation"]["AP"])["epoch"]:
            raise ValueError("Checkpoint selection differs from COCO history")
        if abs(best["original"]["AP"] - robust["clean"]["AP"]) > 1e-8:
            raise ValueError("Independent validation differs from selection metrics")
        budget = {key: sum(row[key] for row in history) for key in (
            "base_images", "views", "optimizer_updates", "forward_calls", "train_elapsed_seconds", "val_elapsed_seconds")}
        if budget["optimizer_updates"] != 71000:
            raise ValueError("Unexpected optimizer update count")
        records[arm] = dict(best=best, budget=budget, validation_robustness=robust,
                            efficiency=read(run / "posteval/efficiency.json"))
    contrasts = {}
    for variant, base in (("R2", "R0"), ("R6", "R2"), ("R6", "R0")):
        new, old = records[variant], records[base]
        effects = {metric: value - old["best"]["original"][metric]
                   for metric, value in new["best"]["original"].items()
                   if value is not None and old["best"]["original"][metric] is not None}
        effects["mean_synthetic_AP"] = (new["validation_robustness"]["mean_degraded_AP"]
                                       - old["validation_robustness"]["mean_degraded_AP"])
        effects["forward_P50_ms"] = (new["efficiency"]["forward"]["pooled"]["p50_ms"]
                                    - old["efficiency"]["forward"]["pooled"]["p50_ms"])
        contrasts[variant + "_minus_" + base] = effects
    write_json(args.out / "primary_summary.json", dict(shared=shared, arms=records, contrasts=contrasts,
                                                       split="DUO validation", seed_count=1))


if __name__ == "__main__":
    main()
