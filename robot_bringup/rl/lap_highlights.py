"""Animate four recorded laps at the same simulated clock, without policy inference."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from track2d import BOX, Track2D
from panel2d import Panel, WHITE, MINT, GRAY, AMBER, label
from robocar_controller.mppi_geometry import transform


def highlights(rows):
    chosen = {}
    if "blocks" in rows[0]:
        ok = [r for r in rows if r["result"] == "success"]
        failed = [r for r in rows if r["result"] == "held"]
        for group, key, op, title in [
            (ok, "braking_steps", max, "Выход из остановки"),
            (ok, "hairpin_m", min, "Тесная шпилька"),
            (ok, "length_m", max, "Длинный круг"),
            (failed, "progress_m", max, "Остановка защиты"),
        ]:
            candidates = [r for r in group if r["seed"] not in chosen]
            r = op(candidates, key=lambda r: float(r[key]))
            chosen[r["seed"]] = (r, title)
        return chosen.values()
    if rows[0].get("course", "oval") != "oval":
        failures = [r for r in rows if r["result"] != "success"]
        if failures:
            r = min(failures, key=lambda r: float(r["progress_m"]) / float(r["length_m"]))
            chosen[r["seed"]] = (r, "Незавершённый круг")
        for key, op, title in [
            ("min_margin_cm", min, "Ближе всего к краю"),
            ("radius_m", min, "Самая тесная шпилька"),
            ("max_s_angle_deg", max, "Резкая смена направления"),
            ("bend_m", max, "Наибольший изгиб"),
            ("length_m", max, "Самый длинный круг"),
            ("time_s", min, "Самый быстрый круг"),
        ]:
            r = op(rows, key=lambda r: float(r[key]))
            chosen.setdefault(r["seed"], (r, title))
            if len(chosen) == 4:
                return chosen.values()
    for key, op, title in [
        ("time_s", min, "Самый быстрый круг"),
        ("min_margin_cm", min, "Ближе всего к краю"),
        ("bend_m", max, "Наибольший изгиб"),
        ("length_m", max, "Самая длинная трасса"),
        ("mean_error_cm", min, "Ближе всего к центру"),
        ("radius_m", min, "Самый крутой поворот"),
        ("width_m", min, "Самая узкая полоса"),
    ]:
        eligible = [r for r in rows if r["result"] == "success" or key != "time_s"]
        if not eligible:
            continue
        row = op(eligible, key=lambda r: float(r[key]))
        chosen.setdefault(row["seed"], (row, title))
        if len(chosen) == 4:
            break
    if len(chosen) != 4:
        raise ValueError("Need four distinct highlights")
    return chosen.values()


class Replay:
    def __init__(self, folder, row, title):
        self.row, self.title = row, title
        self.env = Track2D(stage="lap", layout="empty", course=row.get("course", "oval"))
        self.env.reset(seed=int(row["seed"]))
        with np.load(folder / (row["seed"] + ".npz")) as trace:
            assert np.array_equal(self.env.route, trace["route"])
            self.poses = trace["poses"]
            self.obstacles = "blocks" in trace
            if self.obstacles:
                self.env.blocks = trace["blocks"]
                self.progress = trace["progress"] / float(row["length_m"])
                self.braking = np.r_[False, np.char.startswith(trace["reasons"], "braking_")]
            else:
                self.gap = trace["margins"] * 100
        assert len(self.poses) == int(row["steps"]) + 1
        self.panel = Panel(self.env)
        self.panel.background(self.env)
        for block in self.env.blocks:
            cv2.fillConvexPoly(
                self.panel.bg, self.panel.xy(transform(BOX, block)), (255, 117, 69), cv2.LINE_AA
            )
        self.path = self.panel.xy(self.poses[:, :2])

    def draw(self, page, x, y, step, lane=None):
        i = min(step, len(self.poses) - 1)
        pose = self.poses[i]
        image = self.panel.bg.copy()
        cv2.polylines(image, [self.path[: i + 1]], False, (89, 239, 193), 4, cv2.LINE_AA)
        if self.obstacles and self.braking[i]:
            cv2.circle(image, self.panel.xy(pose[:2]), 26, (255, 189, 97), 4, cv2.LINE_AA)
        hull = self.panel.xy(transform(self.env.hull, pose))
        cv2.fillConvexPoly(image, hull, (245, 250, 255), cv2.LINE_AA)
        tail, head = self.panel.xy(transform(np.array([[-0.16, 0], [0.045, 0]]), pose))
        cv2.arrowedLine(image, tail, head, (18, 43, 61), 4, cv2.LINE_AA, tipLength=0.45)
        crop = Image.fromarray(image[142:550, 26:748]).resize((444, 251), Image.Resampling.LANCZOS)
        pen = ImageDraw.Draw(page)
        pen.rounded_rectangle((x, y, x + 464, y + 341), radius=15, fill="#101e2c")
        label(pen, (x + 16, y + 11), self.title, 17, WHITE, True)
        label(pen, (x + 449, y + 12), "№ " + self.row["seed"], 15, GRAY, False, "ra")
        page.paste(crop, (x + 10, y + 39))
        done = i == len(self.poses) - 1
        result = {"timeout": "Лимит", "success": "Финиш", "outside": "Выезд"}.get(
            self.row["result"], "Стоп"
        )
        status = "В пути"
        if self.obstacles and self.braking[i]:
            status = "Защита"
        if lane is not None and lane[i, 2] and not self.braking[i]:
            status = "К центру"
        fraction = (
            (self.progress[i] if not done or result != "Финиш" else 1.0)
            if self.obstacles
            else i / (len(self.poses) - 1)
        )
        label(
            pen,
            (x + 16, y + 294),
            f"{result if done else status}   {i / 10:.1f} с",
            15,
            (MINT if result == "Финиш" else AMBER) if done else WHITE,
            True,
        )
        label(
            pen,
            (x + 448, y + 294),
            f"До края ≈ {100 * lane[i, 0]:.0f} см   •   {fraction:.0%}"
            if lane is not None
            else f"Блоков {len(self.env.blocks)}   •   {fraction:.0%}"
            if self.obstacles
            else f"Мин. зазор   {self.gap[: i + 1].min():.1f} см",
            15,
            AMBER if lane is None or lane[i, 0] < 0.06 else MINT,
            False,
            "ra",
        )
        pen.rounded_rectangle((x + 15, y + 323, x + 449, y + 327), radius=2, fill="#274051")
        pen.rounded_rectangle(
            (x + 15, y + 323, x + 15 + round(434 * fraction), y + 327),
            radius=2,
            fill=MINT,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("gif", type=Path)
    args = parser.parse_args()
    with (args.folder / "laps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 100
    replays = [Replay(args.folder, r, title) for r, title in highlights(rows)]
    print([(r.title, r.row["seed"]) for r in replays])
    obstacles = "blocks" in rows[0]
    frames = []
    end = max(len(r.poses) - 1 for r in replays)
    stops = set()
    if obstacles:
        for replay in replays:
            for index in np.flatnonzero(replay.braking):
                if not any(abs(index - s) < 15 for s in stops):
                    stops.add(int(index))
    steps = sorted(set(range(0, end, 8)) | stops | {end})
    for step in steps:
        page = Image.new("RGB", (970, 803), "#0a111c")
        pen = ImageDraw.Draw(page)
        label(
            pen,
            (18, 14),
            "AutoRace    /    PPO + Pace" if obstacles else "AutoRace    /    PPO",
            21,
            MINT,
            True,
        )
        label(
            pen,
            (950, 17),
            "4 из 100 трасс    /    Пауза при торможении"
            if obstacles
            else "4 из 100 трасс     •     2D     /     ×10",
            16,
            WHITE,
            True,
            "ra",
        )
        for j, replay in enumerate(replays):
            replay.draw(page, 14 + j % 2 * 477, 58 + j // 2 * 354, step)
        label(
            pen,
            (20, 771),
            "Оранжевые блоки — препятствия. Зелёная линия показывает путь робота."
            if obstacles
            else "Зелёный след — путь робота. Зазор измерен от корпуса до края полосы.",
            15,
            GRAY,
        )
        if not frames:
            palette = page.quantize(192)
        frames.append(page.quantize(palette=palette, dither=Image.Dither.NONE))
    frames[0].save(
        args.gif,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[580 if i in stops else 80 for i in steps[:-1]] + [2300],
        optimize=False,
    )


if __name__ == "__main__":
    main()
