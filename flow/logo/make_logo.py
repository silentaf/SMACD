# SPDX-FileCopyrightText: 2026 Aman Gupta
# SPDX-License-Identifier: Apache-2.0
#
# Generates deltawake_logo_mono.png (600 x 470 px, 1 px = 2 um on TopMetal2) for scripts/add_logo_fill.sh.
# Usage: python3 flow/logo/make_logo.py (needs Pillow and the DejaVu fonts)

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
W, H = 600, 470
img = Image.new("1", (W, H), 1)
d = ImageDraw.Draw(img)
bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f1 = ImageFont.truetype(bold, 92)
f2 = ImageFont.truetype(bold, 40)
def centre(y, text, font):
    w = d.textlength(text, font=font)
    d.text(((W - w) / 2, y), text, font=font, fill=0)
# sound wave that turns into a sparse spike train (temporal sparsity)
pts = []
for x in range(40, 330):
    t = (x - 40) / 290
    a = 55 * math.exp(-((t - 0.45) / 0.28) ** 2)
    pts.append((x, 105 + a * math.sin(2 * math.pi * 9 * t)))
d.line(pts, fill=0, width=9)
for i, x in enumerate(range(360, 570, 42)):
    h = [70, 35, 85, 25, 55][i]
    d.rectangle([x, 105 - h, x + 12, 105 + h], fill=0)
centre(192, "DeltaWake", f1)
centre(325, "SMACD 2027 OSDC", f2)
centre(385, "IHP SG13G2", f2)
img.save(str(Path(__file__).resolve().parent / "deltawake_logo_mono.png"))
