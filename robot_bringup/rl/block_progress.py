"""Render selected real training trajectories and trailing success from the full log."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

from track2d import BOX, Track2D, transform
from panel2d import label, WHITE, GRAY, MINT, AMBER

BG = "#0a111c"
BLUE = "#7ebeff"


def draw_episode(folder, episode, log, hull):
    with np.load(folder / f"episode-{episode:04}.npz") as rec:
        states = rec["states"]
        blocks = rec["blocks"] if "blocks" in rec else rec["block"][None, :]
        block = blocks[0]
        start = rec["start"][:2]
        side = "слева" if int(rec["side"]) == 1 else "справа"
        goal = float(rec["goal"])
        width = float(rec["width"])
        assert len(states) == log[episode - 1]["l"]
        assert str(rec["result"]) == log[episode - 1]["result"]
    offset = log[episode - 1]["step"] - len(states)

    pair = len(blocks) == 2
    title = "PPO   /   Объезд двух блоков" if pair else "PPO   /   Объезд одного блока"
    config_path = folder / "run.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    scale = 666 / goal
    if "steps_per_phase" in config:
        # VecEnv resets before the phase change if an episode ends on a boundary.
        elapsed = offset - (log[0]["step"] - log[0]["l"])
        phase = max(0, elapsed - 1) // config["steps_per_phase"]
        low, high = config["gaps"][phase]
        title = f"PPO   /   Этап {phase + 1} из {len(config['gaps'])}   /   Интервал пар {low * 100:.0f}–{high * 100:.0f} см"
        scale = 666 / 2.55

    def xy(p):
        return np.rint((p - start) * [scale, -scale] + [130, 242]).astype(np.int32)

    base = Image.new("RGB", (900, 610), BG)
    p = ImageDraw.Draw(base)
    label(
        p,
        (24, 18),
        title,
        23,
        MINT,
        True,
    )
    label(p, (875, 22), f"Попытка  {episode} / {len(log)}", 19, WHITE, True, "ra")
    label(
        p,
        (24, 67),
        f"Первый блок {side}   •   между центрами по ходу движения {blocks[1, 0] - block[0]:.2f} м"
        if pair
        else f"Блок {side}   •   расстояние на старте {block[0] - start[0]:.2f} м",
        16,
        GRAY,
    )
    edge = round(width * scale / 2)
    p.rectangle((20, 242 - edge, 880, 242 + edge), fill="#2b3b4c")
    for sign in (-1, 1):
        p.line((20, 242 + sign * edge, 880, 242 + sign * edge), fill=WHITE, width=4)
    for x in range(20, 874, 28):
        p.line((x, 242, x + 12, 242), fill="#6b849e", width=2)
    for k in range(16):
        for j in range(2):
            x = 130 + round(scale * goal) + j * 9
            y0 = 242 - edge + int(k * edge / 8)
            y1 = 242 - edge + int((k + 1) * edge / 8)
            p.rectangle((x, y0, x + 9, y1), fill=WHITE if (j + k) % 2 else BG)
    label(p, (24, 432), "Финиши за последние 20 попыток", 17, WHITE, True)
    for y, name in [(472, "100%"), (508, "50%"), (544, "0%")]:
        label(p, (28, y), name, 14, GRAY, False, "lm")
        p.line((82, y, 875, y), fill="#273e54")
    label(
        p,
        (24, 572),
        "Запись обучения   /   случайная выборка команд   /   защита включена",
        15,
        GRAY,
    )
    base = np.array(base)
    for block in blocks:
        cv2.fillConvexPoly(base, xy(transform(BOX, block)), (255, 123, 72), cv2.LINE_AA)
    path = xy(states[:, :2])
    outcomes = np.array([r["result"] == "success" for r in log])
    ends = {
        "success": "Финиш",
        "stalled": "Остановка защиты",
        "timeout": "Лимит шагов",
        "outside": "Выезд",
        "collision": "Контакт",
    }
    for i in [*range(0, len(states) - 1, 7 if pair else 5), len(states) - 1]:
        last = i == len(states) - 1
        x, y, a, v, w, brake = states[i]
        pose = (x, y, a)
        arr = base.copy()
        cv2.polylines(arr, [path[: i + 1]], False, (89, 239, 193), 4, cv2.LINE_AA)
        cv2.fillConvexPoly(arr, xy(transform(hull, pose)), (245, 248, 255), cv2.LINE_AA)
        tail, head = xy(transform(np.array([[-0.16, 0], [0.045, 0]]), pose))
        cv2.arrowedLine(arr, tail, head, (18, 43, 61), 5, cv2.LINE_AA, tipLength=0.3)
        page = Image.fromarray(arr)
        p = ImageDraw.Draw(page)
        label(p, (875, 67), f"Шаг {offset + i + 1:,}".replace(",", " "), 16, GRAY, True, "ra")
        status = (
            ends[log[episode - 1]["result"]] if last else ("Торможение" if brake else "Движение")
        )
        label(p, (24, 385), status, 18, AMBER if brake else MINT, True)
        label(p, (875, 385), f"{v * 100:.1f} см/с      {w:+.2f} рад/с", 18, WHITE, True, "ra")
        n = episode if last else episode - 1
        if n:
            win = outcomes[max(0, n - 20) : n]
            label(p, (875, 430), f"{sum(win)} из {len(win)}", 18, MINT, True, "ra")
        points = [
            (
                82 + round(793 * (j - 1) / max(1, len(log) - 1)),
                544 - round(72 * outcomes[j - 20 : j].mean()),
            )
            for j in range(20, n + 1)
        ]
        if points:
            p.line(points, fill=BLUE, width=3)
            x, y = points[-1]
            p.ellipse((x - 4, y - 4, x + 4, y + 4), fill=MINT)
        yield page, 1050 if last else 80


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("episodes", type=int, nargs="+")
    args = parser.parse_args()
    log = [json.loads(line) for line in (args.folder / "episodes.jsonl").read_text().splitlines()]
    frames = []
    times = []
    hull = Track2D().hull
    for ep in args.episodes:
        for page, duration in draw_episode(args.folder, ep, log, hull):
            if not frames:
                palette = page.quantize(192)
                colors = palette.getpalette()
                colors[0:6] = [126, 190, 255, 255, 189, 97]
                palette.putpalette(colors)
            frames.append(page.quantize(palette=palette, dither=Image.Dither.NONE))
            times.append(duration)
    frames[0].save(
        args.output, save_all=True, append_images=frames[1:], loop=0, duration=times, optimize=False
    )


if __name__ == "__main__":
    main()
