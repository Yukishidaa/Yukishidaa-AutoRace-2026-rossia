"""Choose by validation only. Keep the parent if no new checkpoint beats it."""

import argparse
import json
from pathlib import Path
import shutil
from evaluate_block import evaluate

PARENT = Path(__file__).parent / "examples/ppo-block/final.zip"


def suite(path, test=False):
    base = 26000 if test else 22000
    counts = (20, 25, 30) if test else (5, 5, 10)
    return {
        key: evaluate(path, counts[i], base + 1000 * i, pair=i > 0, tight=i == 2)
        for i, key in enumerate(("single", "pair", "tight"))
    }


def score(data):
    rows = sum(data.values(), [])
    unsafe = sum(r["result"] in ("collision", "outside") for r in rows)
    finishes = [r for r in rows if r["result"] == "success"]
    return (
        -unsafe,
        len(finishes),
        -sum(r["braking_steps"] for r in rows),
        -sum(r["end_offset_cm"] for r in finishes),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("action", choices=("validate", "select", "test"))
    parser.add_argument("--phase", type=int, choices=range(5), default=0)
    parser.add_argument("--target", choices=("before", "trained"))
    args = parser.parse_args()
    folder = args.folder

    def weights(i):
        return folder / f"phase-{i}.zip" if i else PARENT

    def validation(i):
        return folder / f"validation-{i}.json"

    if args.action == "validate":
        data = suite(weights(args.phase))
        validation(args.phase).write_text(json.dumps(data, indent=2))
        print(args.phase, score(data))
    elif args.action == "select":
        scores = [score(json.loads(validation(i).read_text())) for i in range(5)]
        trained = max(range(1, 5), key=scores.__getitem__)
        winner = max(range(5), key=scores.__getitem__)
        shutil.copyfile(weights(trained), folder / "best-trained.zip")
        shutil.copyfile(weights(winner), folder / "best.zip")
        summary = dict(scores=scores, trained=trained, winner=winner)
        (folder / "selection.json").write_text(json.dumps(summary, indent=2))
        print(summary)
    else:
        for name, path in [("before", PARENT), ("trained", folder / "best-trained.zip")]:
            if args.target and args.target != name:
                continue
            data = suite(path, test=True)
            (folder / f"test-{name}.json").write_text(json.dumps(data, indent=2))
            print(name, score(data))


if __name__ == "__main__":
    main()
