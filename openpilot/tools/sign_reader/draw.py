"""Draws the training pictures: speed limit signs in Western or Arabic numerals, pasted on road pictures."""

from functools import cache
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from openpilot.starpilot.sign_reader.network import LIMITS

ARABIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
FONT_DIR = "/usr/share/fonts/"
ARABIC_FONTS = [FONT_DIR + name for name in ("truetype/dejavu/DejaVuSans-Bold.ttf", "truetype/dejavu/DejaVuSans.ttf", "truetype/freefont/FreeSerifBold.ttf")]
WESTERN_FONTS = ARABIC_FONTS[:2] + [FONT_DIR + name for name in ("opentype/inter/Inter-SemiBold.otf", "opentype/inter/InterDisplay-Medium.otf",
                                                             "opentype/inter/Inter-Medium.otf", "truetype/liberation/LiberationSans-Regular.ttf")]
WORDS = ("SLOW", "KEY", "STOP", "BUS", "EXIT", "TAXI", "تمهل", "قف", "مدخل", "خروج", "مخرج", "P", "R", "A", "H")
SIZE = 160


@cache
def _font(path: str):
  return ImageFont.truetype(path, 200, layout_engine=ImageFont.Layout.BASIC)


def _number(rng: random.Random, limit: int) -> Image.Image:
  arabic = rng.random() < 0.5
  return _text(rng, str(limit).translate(ARABIC) if arabic else str(limit), arabic)


def _text(rng: random.Random, text: str, arabic: bool) -> Image.Image:
  font = _font(rng.choice(ARABIC_FONTS if arabic else WESTERN_FONTS))
  x0, y0, x1, y1 = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=font, anchor="ls")
  picture = Image.new("L", (int(x1 - x0) + 4, int(y1 - y0) + 4), 0)
  ImageDraw.Draw(picture).text((2 - x0, 2 - y0), text, font=font, fill=255, anchor="ls")
  if rng.random() < (0.6 if arabic else 0.4):  # Signs are painted bolder than the fonts.
    picture = Image.fromarray(cv2.dilate(np.array(picture), np.ones((rng.choice([5, 11, 17] if arabic else [5, 9]),) * 2)))
  return picture


def draw_sign(rng: random.Random, kind: str, limit: int = LIMITS[0]) -> np.ndarray:
  """RGBA. `kind`: number, symbol (another ban), words, arrow, blank (glare), blue (no parking) or red (no entry)."""
  image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
  draw, last = ImageDraw.Draw(image), SIZE - 1
  red = (rng.randint(140, 225), rng.randint(15, 70), rng.randint(20, 75), 255)
  ring, light, ink = rng.randint(9, 24), rng.randint(215, 255), (rng.randint(5, 50),) * 3 + (255,)
  white, edge = (light, light, rng.randint(200, 255), 255), 0
  if rng.random() < 0.25:
    draw.ellipse((0, 0, last, last), fill=white)
    edge = rng.randint(2, 6)
  whole = (edge, edge, last - edge, last - edge)
  if kind == "blue":
    draw.ellipse(whole, fill=(20, 60, rng.randint(130, 200), 255))
    draw.line((40, 120, 120, 40), fill=red, width=12)
  elif kind == "red":
    draw.ellipse(whole, fill=red)
    draw.rectangle((30, 65, 130, 95), fill=white)
  else:
    draw.ellipse(whole, fill=red)
    draw.ellipse((edge + ring, edge + ring, last - edge - ring, last - edge - ring), fill=white)
    if kind == "number":
      number, room = _number(rng, limit), SIZE - 2 * (edge + ring)
      width, height = room * rng.uniform(0.66, 0.9) * (1.0 if limit >= 100 else 0.92), room * rng.uniform(0.38, 0.6)
      number = number.resize((max(int(min(width, height / number.height * number.width * 1.35)), 4), int(height)))
      image.paste(ink, (SIZE // 2 - number.width // 2 + rng.randint(-4, 4), SIZE // 2 - number.height // 2 + rng.randint(-5, 5)), number)
    elif kind == "words":
      lines = rng.choice([1, 2, 2, 3])
      for line in range(lines):
        word = rng.choice(WORDS)
        text, high = _text(rng, word, word >= "\u0600"), 0.62 * SIZE / lines * rng.uniform(0.5, 0.85)
        text = text.resize((max(int(min(rng.uniform(70, 115), high / text.height * text.width * 1.3)), 4), max(int(high), 4)))
        image.paste(ink, (SIZE // 2 - text.width // 2, int(SIZE * (0.5 + 0.62 * ((line + 0.5) / lines - 0.5)) - text.height / 2)), text)
    elif kind == "arrow":
      side, wide = rng.choice([-1, 1]), rng.randint(10, 18)
      tip, foot = (80 + side * rng.randint(22, 38), rng.randint(48, 72)), 80 - side * rng.randint(0, 25)
      draw.line([(foot, 125), (foot, tip[1]), tip], fill=ink, width=wide, joint="curve")
      draw.polygon([(tip[0] + side * 18, tip[1]), (tip[0], tip[1] - 18), (tip[0], tip[1] + 18)], fill=ink)
      if rng.random() < 0.7:
        draw.line((35, 35, 125, 125), fill=red, width=rng.randint(8, 15))
    elif kind != "blank":
      for _ in range(rng.randint(1, 3)):
        draw.line([rng.randint(45, 115) for _ in range(4)], fill=ink, width=rng.randint(8, 18))
      if rng.random() < 0.8:
        draw.line((35, 35, 125, 125), fill=red, width=14)
  return np.array(image)


def paste_sign(rng: random.Random, picture: np.ndarray, sign: np.ndarray, height: float, x: float, y: float) -> np.ndarray:
  """`sign` on the BGR float `picture`: turned, slanted, blurred and in some other light."""
  narrow, turn = rng.choice([1.0, 1.0, rng.uniform(0.6, 1.0)]), np.radians(rng.uniform(-12, 12))
  slant, scale = rng.uniform(-0.2, 0.2), height / SIZE
  matrix = np.array([[np.cos(turn) * scale * narrow, -np.sin(turn) * scale + slant * scale * narrow], [np.sin(turn) * scale, np.cos(turn) * scale]])
  matrix = np.c_[matrix, np.array([x, y]) - matrix @ [SIZE / 2, SIZE / 2]]
  paint = sign.astype(np.float32)
  paint[..., :3] *= paint[..., 3:] / 255
  paint = cv2.GaussianBlur(paint, (0, 0), max(0.42 / scale, 0.1)) if scale < 1 else paint
  paint = cv2.warpAffine(paint, matrix, picture.shape[1::-1], flags=cv2.INTER_LINEAR)
  cover = paint[..., 3:] / 255
  tint = np.array([rng.uniform(0.8, 1.1) for _ in range(3)])
  light, lifted = rng.uniform(0.35, 1.05), rng.uniform(0, 45)
  color = paint[..., 2::-1] * light * tint + lifted * cover
  if rng.random() < 0.6:  # The light behind it, haze, glare at night or worn paint: the number is only a little darker than the sign.
    kept = [rng.uniform(0.3, 1.0)] * 2 if rng.random() < 0.7 else [rng.uniform(0.25, 1.0) for _ in range(2)]  # Or fading to one side.
    kept = np.interp(np.arange(picture.shape[1]), [x - height / 2, x + height / 2], kept)[None, :, None]
    color = color * kept + cover * (1 - kept) * (235 * light * tint + lifted) * rng.uniform(0.6, 1.0)
  if height > 18 and rng.random() < 0.25:  # Out of focus.
    blur = rng.uniform(0.02, 0.045) * height
    color, cover = cv2.GaussianBlur(color, (0, 0), blur), cv2.GaussianBlur(cover, (0, 0), blur)[..., None]
  if rng.random() < 0.3:  # Motion.
    length, sideways = rng.randint(2, 4), rng.random() < 0.6
    kernel = (length, 1) if sideways else (1, length)
    color, cover = cv2.blur(color, kernel), cv2.blur(cover, kernel)[..., None]
  return np.clip(picture * (1 - cover) + color, 0, 255)


def finish(rng: random.Random, noise: np.random.Generator, picture: np.ndarray) -> np.ndarray:
  """Camera noise, contrast, brightness and video compression."""
  if rng.random() < 0.5:
    picture = picture + noise.normal(0, rng.uniform(0, 7), picture.shape)
  picture = np.clip((picture - 128) * rng.uniform(0.8, 1.2) + 128 + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
  if rng.random() < 0.6:
    picture = cv2.imdecode(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 90)])[1], cv2.IMREAD_COLOR)
  return picture
