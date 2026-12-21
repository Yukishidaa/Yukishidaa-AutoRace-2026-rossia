"""Pack all paired 10 Hz traces into an offline viewer."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def export(root, output):
    data = []
    with (root / "before/laps.csv").open() as stream:
        for r in csv.DictReader(stream):
            item = dict(
                seed=int(r["seed"]),
                length=round(float(r["length_m"]), 2),
                width=float(r["width_m"]),
                bends=1 if r["course"] == "single_s" else 2,
                runs=[],
            )
            for name in ("before", "after"):
                with np.load(root / name / (r["seed"] + ".npz")) as trace:
                    if name == "before":
                        item.update(
                            route=trace["route"][::3].round(4).tolist(),
                            blocks=trace["blocks"].round(4).tolist(),
                        )
                    result = json.loads(str(trace["row"]))["result"]
                    item["runs"].append(
                        dict(
                            result=result,
                            poses=trace["poses"].round(4).tolist(),
                            stops=(
                                np.flatnonzero(np.char.startswith(trace["reasons"], "braking_")) + 1
                            ).tolist(),
                        )
                    )
            data.append(item)
    template = Path(__file__).with_name("lap_viewer.html").read_text()
    output.write_text(template.replace("/*DATA*/[]", json.dumps(data, separators=(",", ":"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    export(a.folder, a.output)
