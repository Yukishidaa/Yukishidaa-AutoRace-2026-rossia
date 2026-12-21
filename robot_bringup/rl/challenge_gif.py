"""Side-by-side playback at identical simulated times."""

import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from track2d import BOX, transform
from panel2d import label, WHITE, MINT, GRAY, AMBER


def scene(folder, other, seed):
    data = []
    for name in ("base", other):
        with np.load(folder / name / f"{seed}.npz") as rec:
            data.append(dict(rec))
    route = data[0]["route"]
    assert np.array_equal(route, data[1]["route"])
    assert np.array_equal(data[0]["blocks"], data[1]["blocks"])
    width = float(data[0]["width"])
    extent = np.ptp(route, axis=0) + width
    scale = min(432 / extent[0], 320 / extent[1])
    center = (route.min(axis=0) + route.max(axis=0)) / 2

    def xy(p):
        return np.rint((p - center) * [scale, -scale] + [236, 188]).astype(np.int32)

    bg = np.full((380, 472, 3), (15, 26, 41), np.uint8)
    road = xy(route)
    for color, extra in [((195, 211, 228), 4), ((45, 63, 81), 0)]:
        cv2.polylines(bg, [road], False, color, round(scale * width) + extra, cv2.LINE_AA)
    for i in range(0, len(route) - 5, 12):
        cv2.line(bg, road[i], road[i + 5], (125, 149, 173), 1, cv2.LINE_AA)
    for b in data[0]["blocks"]:
        cv2.fillConvexPoly(bg, xy(transform(BOX, b)), (255, 117, 69), cv2.LINE_AA)
    length = max(len(d["states"]) for d in data)
    title = {1: "Блок на повороте", 2: "Тесная пара", 3: "Три блока подряд"}[len(data[0]["blocks"])]
    pace = data[1]["states"].shape[1] == 6
    titles = {
        "final": "PPO + выбор скорости",
        "first": "После первого торможения",
        "last": "Позднее восстановление",
    }
    samples = set(range(0, length - 1, 7)) | {length - 1}
    pauses = set()
    if pace:
        for d in data:
            stops = np.flatnonzero(d["states"][:, 5])
            if len(stops):
                pauses.add(int(stops[0]))
                samples.update(range(max(0, int(stops[0]) - 2), min(length, int(stops[0]) + 12), 2))
    for i in sorted(samples):
        page = Image.new("RGB", (980, 538), "#09121e")
        pen = ImageDraw.Draw(page)
        label(pen, (18, 15), title, 23, WHITE, True)
        label(pen, (960, 19), f"Сцена {seed}    /    {(i + 1) * 0.1:.1f} с", 17, GRAY, False, "ra")
        for j, d in enumerate(data):
            x = 14 + j * 480
            label(
                pen,
                (x + 6, 60),
                ["Исходная PPO", titles.get(other, "После дообучения")][j],
                17,
                [GRAY, MINT][j],
                True,
            )
            arr = bg.copy()
            states = d["states"]
            k = min(i, len(states) - 1)
            pose = states[k, :3]
            cv2.polylines(
                arr,
                [xy(states[: k + 1, :2])],
                False,
                [(124, 190, 255), (89, 239, 193)][j],
                4,
                cv2.LINE_AA,
            )
            cv2.fillConvexPoly(arr, xy(transform(d["hull"], pose)), (245, 248, 255), cv2.LINE_AA)
            p, q = xy(transform(np.array([[-0.16, 0], [0.045, 0]]), pose))
            cv2.arrowedLine(arr, p, q, (18, 43, 61), 2, cv2.LINE_AA, tipLength=0.35)
            page.paste(Image.fromarray(arr), (x, 90))
            end = k == len(states) - 1
            if end:
                status = {
                    "success": "Финиш",
                    "stalled": "Остановка защиты",
                    "held": "Остановка защиты",
                    "timeout": "Лимит времени",
                }[str(d["result"])]
            else:
                status = "Торможение" if states[k, 3] == 0 else "Движение"
                if pace and states[k, 3] == 0 and states[k, 4] != 0:
                    status = "Поворот на месте"
                if pace and states[k, 5]:
                    status = "Стоп защиты"
            label(pen, (x + 6, 488), status, 17, AMBER if states[k, 3] == 0 else WHITE, True)
            label(
                pen,
                (x + 464, 488),
                f"{(k + 1) * 0.1:.1f} с" if end else f"{100 * states[k, 3]:.1f} см/с",
                17,
                GRAY,
                False,
                "ra",
            )
        yield page, 1350 if i == length - 1 else (550 if i in pauses else 85)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("other")
    parser.add_argument("output", type=Path)
    parser.add_argument("seeds", nargs="+", help="seed or variant/seed")
    a = parser.parse_args()
    frames = []
    times = []
    for seed in a.seeds:
        variant, _, number = seed.rpartition("/")
        for page, duration in scene(a.folder, variant or a.other, int(number)):
            frames.append(page.quantize(128, dither=Image.Dither.NONE))
            times.append(duration)
    frames[0].save(
        a.output, save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=False
    )


if __name__ == "__main__":
    main()
