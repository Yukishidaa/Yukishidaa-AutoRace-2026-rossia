"""Show matched courses side by side at the same simulated clock."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from lap_highlights import Replay, label, WHITE, MINT, GRAY
from compare_laps import rows
from lane_reward import LaneReward


def examples(before, after):
    pairs = list(zip(before, after, strict=True))
    for a, b in pairs:
        assert a["seed"] == b["seed"] and a["route_hash"] == b["route_hash"]
    changes = [(a, b) for a, b in pairs if a["result"] != b["result"]]
    result = []
    for col in (1, 0):
        group = [pair for pair in changes if pair[col]["result"] == "success"]
        if group:
            result.append(max(group, key=lambda pair: float(pair[1 - col]["progress_m"])))
    if len(result) < 2:
        common = [pair for pair in pairs if pair[0]["result"] == pair[1]["result"] == "success"]
        common.sort(
            key=lambda pair: int(pair[0]["braking_steps"]) + int(pair[1]["braking_steps"]),
            reverse=True,
        )
        result += common[: 2 - len(result)]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lane", action="store_true")
    a = parser.parse_args()
    folders = [a.folder / "before", a.folder / "after"]
    chosen = examples(*map(rows, folders))
    print([x["seed"] for x, y in chosen])
    panels = [
        Replay(f, r, title)
        for pair in chosen
        for f, r, title in zip(folders, pair, ["До обучения на кругах", "После обучения на кругах"])
    ]
    lanes = [None] * len(panels)
    if a.lane:
        for j, r in enumerate(panels):
            with np.load(folders[j % 2] / (r.row["seed"] + ".npz")) as trace:
                metric = LaneReward(r.env, trace["positions"])
                lanes[j] = np.asarray(
                    [
                        metric.measures(pose, s)
                        for pose, s in zip(r.poses, trace["progress"], strict=True)
                    ]
                )
    end = max(len(r.poses) - 1 for r in panels)
    pauses = set()
    for r in panels:
        for i in np.flatnonzero(r.braking):
            if all(abs(i - j) > 22 for j in pauses):
                pauses.add(int(i))
    frames = []
    delays = []
    for step in sorted(set(range(0, end, 8)) | pauses | {end}):
        page = Image.new("RGB", (970, 803), "#0a111c")
        pen = ImageDraw.Draw(page)
        label(pen, (18, 14), "PPO + Pace    /    Полный круг", 21, MINT, True)
        label(pen, (950, 17), "Одинаковые старты   •   2D", 16, WHITE, True, "ra")
        for j, r in enumerate(panels):
            r.draw(page, 14 + j % 2 * 477, 58 + j // 2 * 354, step, lanes[j])
        label(
            pen,
            (20, 771),
            "Кольцо — торможение защиты. «К центру» — участок оценки возврата. Зазор измерен по всему корпусу."
            if a.lane
            else "Оранжевый круг отмечает торможение защиты. Время указано в секундах симуляции.",
            15,
            GRAY,
        )
        if not frames:
            palette = page.quantize(192)
        frames.append(page.quantize(palette=palette, dither=Image.Dither.NONE))
        delays.append(2000 if step == end else 450 if step in pauses else 80)
    frames[0].save(
        a.output, save_all=True, append_images=frames[1:], loop=0, duration=delays, optimize=False
    )


if __name__ == "__main__":
    main()
