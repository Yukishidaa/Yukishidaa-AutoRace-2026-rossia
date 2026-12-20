"""Read-only dashboard for a Gymnasium rollout."""

from functools import lru_cache
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache
def font(size):
    return ImageFont.truetype("DejaVuSans.ttf", size)


def draw(env):
    page = Image.new("RGB", (868, 592), "#101923")
    pen = ImageDraw.Draw(page)

    def label(x, y, s, size=16, color="#ecf4fa"):
        pen.text((x, y), s, font=font(size), fill=color)

    mint, amber = "#54e6b7", "#ffbd69"
    label(18, 12, "AutoRace   /   Gymnasium", 21)
    label(424, 14, getattr(env, "display_mode", "Сценарий  •  без обучения"), 17, amber)
    label(738, 14, f"Шаг {env.count:04}", 16)
    label(18, 53, "01   Камера")
    label(300, 53, "02   Маска U-Net")
    page.paste(Image.fromarray(env.image[:, :, ::-1]).resize((268, 201)), (18, 82))
    colors = np.array(
        [
            [14, 23, 36],
            [83, 101, 119],
            [244, 244, 244],
            [254, 210, 61],
            [26, 38, 53],
            [230, 112, 54],
        ],
        np.uint8,
    )
    page.paste(Image.fromarray(colors[env.mask]).resize((268, 201)), (300, 82))
    label(584, 53, "03   Дорога и лидар")
    pen.rectangle((584, 82, 849, 379), fill="#192837")
    cx, cy = 716, 291
    for radius in (55, 110):
        pen.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline="#31475b")
    for i, r in enumerate(env.sectors):
        a = (i + 0.5) * math.tau / 72
        x, y = cx - r * 440 * math.sin(a), cy + 28.6 - r * 440 * math.cos(a)
        if r < 1 and 587 < x < 846 and 85 < y < 376:
            pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill=amber)
    prev = (cx, cy)
    for x, y, l, r, valid in env.widths:
        if valid:
            pt = (cx - y * 220, cy - x * 220)
            a = math.atan2(pt[0] - prev[0], prev[1] - pt[1])
            dx, dy = 220 * math.cos(a), 220 * math.sin(a)
            pen.line(
                (pt[0] - l * dx, pt[1] - l * dy, pt[0] + r * dx, pt[1] + r * dy),
                fill="#658bb4",
                width=3,
            )
            pen.line((prev, pt), fill=mint, width=3)
            prev = pt
    pen.polygon(
        [
            (cx, cy - 14),
            (cx + 21, cy - 7),
            (cx + 18, cy + 46),
            (cx - 18, cy + 46),
            (cx - 21, cy - 7),
        ],
        fill="#eff5fa",
    )
    label(594, 88, "• лидар", 14, amber)
    label(690, 88, "— ориентир", 14, mint)
    label(18, 298, "04   Действие", 17)
    label(224, 298, "см/с")
    label(345, 298, "рад/с")
    for y, name, cmd in [(330, "Запрос", env.request), (358, "После защиты", env.applied)]:
        label(18, y, name)
        label(224, y, f"{100 * cmd[0]:5.1f}", 17, mint)
        label(345, y, f"{cmd[1]:+.2f}", 17, mint)
    pen.line((18, 402, 849, 402), fill="#354759")
    label(18, 421, "05   Оценка шага", 18)
    label(18, 463, "Награда")
    label(18, 491, f"{env.reward:+.3f}", 28, mint if env.reward >= 0 else amber)
    label(216, 463, "Сумма за эпизод")
    label(216, 491, f"{env.total:+.2f}", 28)
    label(460, 463, "Прогресс")
    label(460, 491, f"{env.judge.best:.2f} м", 28)
    label(632, 463, "Статус защиты")
    label(632, 495, env.reason, 17, amber if env.reason != "run" else mint)
    label(
        18,
        553,
        "Наблюдение → команда → защита → 0,1 с физики → награда и новый кадр",
        16,
        "#a4bdd2",
    )
    return cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
