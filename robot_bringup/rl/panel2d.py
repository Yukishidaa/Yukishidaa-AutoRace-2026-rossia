"""Top-down rendering and playback controls for the 2D Gymnasium environment."""

from functools import lru_cache
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robocar_controller.mppi_geometry import transform

TITLE = "AutoRace   /   Gymnasium 2D"
WHITE = "#edf5fd"
MINT = "#59efc1"
GRAY = "#97adc4"
AMBER = "#ffbd61"


@lru_cache
def font(size, bold):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def label(pen, xy, s, size=15, color=WHITE, bold=False, anchor="la"):
    pen.text(xy, s, font=font(size, bold), fill=color, anchor=anchor)


class Panel:
    def __init__(self, env):
        self.episode = -1
        self.paused = False
        self.live = False
        self.last = time.monotonic()

    def xy(self, p):
        return np.rint((p - self.center) * [self.scale, -self.scale] + [387, 325]).astype(np.int32)

    def background(self, e):
        self.episode = e.episode
        self.center = (e.route.min(0) + e.route.max(0)) / 2
        self.scale = min(
            690 / (np.ptp(e.route[:, 0]) + e.width),
            (354 if e.geometry else 422) / (np.ptp(e.route[:, 1]) + e.width),
        )
        if e.layout in ("single_random", "pair_random"):
            self.center = e.at(e.start + e.goal / 2)[:2]
            self.scale = 270 if e.layout == "single_random" else 220
        page = Image.new("RGB", (1100, 680), "#0a111c")
        p = ImageDraw.Draw(page)
        label(p, (25, 18), "AutoRace", 25, MINT, True)
        label(p, (184, 23), "GYMNASIUM   /   2D", 16, GRAY, True)
        p.rounded_rectangle((18, 70, 753, 608), 18, fill="#101e2c")
        p.rounded_rectangle((770, 70, 1082, 608), 18, fill="#142335")
        for i, s in enumerate(("ЭПИЗОД", "ШАГ", "ПРОГРЕСС", "ЦЕЛЬ")):
            label(p, (40 + i * 178, 90), s, 12, GRAY, True)
        for y, s in [(92, "УПРАВЛЕНИЕ"), (306, "НАГРАДА"), (453, "ИТОГИ ЭПИЗОДОВ")]:
            label(p, (792, y), s, 13, GRAY, True)
        for x, s in [(912, "см/с"), (1001, "рад/с")]:
            label(p, (x, 125), s, 13, GRAY)
        for y, s in [
            (155, "Запрос"),
            (191, "Разрешено"),
            (235, "Защита"),
            (346, "За шаг"),
            (389, "Сумма"),
        ]:
            label(p, (791, y), s, 15)
        for y in [285, 434]:
            p.line((790, y, 1062, y), fill="#2c4257")
        for x, c, s in [
            (44, MINT, "След"),
            (174, "#78b6ff", "Центр полосы"),
            (332, AMBER, "Лидар"),
            (466, "#ff7850", "Блок"),
            (607, WHITE, "Финиш"),
        ]:
            p.ellipse((x, 573, x + 9, 582), fill=c)
            label(p, (x + 16, 567), s, 14, GRAY)
        label(
            p,
            (24, 633),
            "Пробел   пауза       N   один шаг       + / −   темп       Esc   выход",
            15,
            GRAY,
        )
        self.bg = np.array(page)
        self.base = self.bg.copy() if e.layout in ("single_random", "pair_random") else None
        path = self.xy(e.route)
        # White outer edge, yellow inner edge, asphalt and dashed centreline.
        for color, pad in [((240, 244, 251), 0), ((43, 59, 76), -6)]:
            cv2.polylines(
                self.bg, [path], True, color, round(e.width * self.scale) + pad, cv2.LINE_AA
            )
        normal = np.gradient(e.route, axis=0)[:, ::-1] * [-1, 1]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        inner = e.route + normal * (e.width / 2) * np.sign(-e.route[0, 1])
        cv2.polylines(self.bg, [self.xy(inner)], True, (250, 197, 72), 3, cv2.LINE_AA)
        for i in range(0, len(path) - 6, 14):
            cv2.polylines(self.bg, [path[i : i + 6]], False, (104, 124, 145), 1, cv2.LINE_AA)
        goal = e.at(e.start + e.goal)
        for k in range(10):
            for j in range(2):
                xy = transform(
                    np.array(
                        [
                            [j * 0.03, (k - 5) * e.width / 10],
                            [(j + 1) * 0.03, (k - 5) * e.width / 10],
                            [(j + 1) * 0.03, (k - 4) * e.width / 10],
                            [j * 0.03, (k - 4) * e.width / 10],
                        ]
                    ),
                    goal,
                )
                cv2.fillConvexPoly(
                    self.bg, self.xy(xy), (232, 238, 245) if (k + j) % 2 else (12, 20, 34)
                )

    def draw(self, e):
        if self.episode != e.episode:
            self.background(e)
        image = self.bg.copy()
        for b in e.blocks:
            corners = self.xy(
                transform(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [0.0425, 0.09], b)
            )
            cv2.fillConvexPoly(image, corners, (255, 120, 80), cv2.LINE_AA)
        cv2.polylines(image, [self.xy(np.array(e.trace))], False, (89, 239, 193), 3, cv2.LINE_AA)
        origin = self.xy(transform(np.array([[-0.13, 0]]), e.pose))[0]
        for point in self.xy(e.points[::5]):
            cv2.line(image, origin, point, (181, 135, 75), 1, cv2.LINE_AA)
            cv2.circle(image, point, 2, (255, 197, 83), -1)
        for i, (x, y, _, _, valid) in enumerate(e.widths):
            if valid:
                if i == 3 and getattr(e, "following", False):
                    cv2.circle(
                        image,
                        self.xy(transform(np.array([x, y]), e.pose)),
                        7,
                        (214, 236, 255),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.circle(
                    image,
                    self.xy(transform(np.array([x, y]), e.pose)),
                    3,
                    (120, 182, 255),
                    -1,
                    cv2.LINE_AA,
                )
        cv2.fillConvexPoly(image, self.xy(transform(e.hull, e.pose)), (239, 248, 255), cv2.LINE_AA)
        tail, head = self.xy(transform(np.array([[-0.15, 0], [0.045, 0]]), e.pose))
        cv2.arrowedLine(image, tail, head, (18, 43, 61), 3, cv2.LINE_AA, tipLength=0.4)
        if self.base is not None:
            viewport = self.base.copy()
            viewport[148:538, 27:744] = image[148:538, 27:744]
            image = viewport
        page = Image.fromarray(image)
        p = ImageDraw.Draw(page)
        label(p, (1070, 24), e.display_mode, 16, AMBER, True, "ra")
        for i, s in enumerate((str(e.episode), str(e.count), f"{e.best:.2f} м", f"{e.goal:.2f} м")):
            label(p, (40 + i * 178, 109), s, 22, WHITE, True)
        for y, (v, w) in [(150, e.request), (186, e.applied)]:
            label(p, (955, y), f"{v * 100:.1f}", 19, MINT, True, "ra")
            label(p, (1058, y), f"{w:+.2f}", 19, MINT, True, "ra")
        state = {
            "blocked": "перекрыто",
            "run": "движение",
            "braking_obstacle": "блок",
            "braking_corridor": "граница",
            "stop": "стоп",
            "stalled": "остановка",
            "success": "финиш",
            "timeout": "лимит",
        }.get(e.result or e.reason, e.result or e.reason)
        label(p, (1058, 233), state, 16, MINT if e.reason == "run" else AMBER, True, "ra")
        for y, value in [(336, e.reward), (379, e.total)]:
            label(p, (1058, y), f"{value:+.3f}", 24, MINT if value >= 0 else AMBER, True, "ra")
        values = e.scores
        if not values:
            label(p, (791, 513), "Ждём завершения заезда", 15, GRAY)
        else:
            lo, hi = min(0, min(values)), max(1, max(values))
            zero = 578 + lo * 96 / (hi - lo)
            p.line((790, zero, 1060, zero), fill=GRAY)
            for i, val in enumerate(values):
                x = 792 + 6 * i
                y = zero - val * 96 / (hi - lo)
                p.rectangle(
                    (x, min(y, zero), x + 4, max(y, zero)), fill=MINT if val >= 0 else AMBER
                )
        speed = f"×{e.pace}" if e.pace else "MAX"
        label(p, (1060, 630), "ПАУЗА" if self.paused else speed, 20, MINT, True, "ra")
        rgb = np.asarray(page)
        if e.render_mode == "rgb_array":
            return rgb
        self.live = True
        cv2.imshow(TITLE, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        while True:
            delay = (
                max(1, int(1000 * (self.last - time.monotonic() + 0.1 / e.pace))) if e.pace else 1
            )
            key = cv2.waitKey(35 if self.paused else delay) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt
            if key == 32:
                self.paused = not self.paused
                if self.paused:
                    p.rectangle((935, 615, 1099, 678), fill="#0a111c")
                    label(p, (1060, 630), "ПАУЗА", 20, MINT, True, "ra")
                    cv2.imshow(TITLE, cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR))
            if key in (ord("+"), ord("="), ord("-")):
                rates = [1, 2, 4, 8, 16, 0]
                e.pace = rates[max(0, min(5, rates.index(e.pace) + (-1 if key == 45 else 1)))]
            if key in (ord("n"), ord("N")):
                self.paused = True
                break
            if not self.paused:
                break
        self.last = time.monotonic()

    def close(self):
        if self.live:
            cv2.destroyAllWindows()
