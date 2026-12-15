"""Convert handwritten digit images into the format used by the classifier."""

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

CANVAS_SIZE = 28
INK_SIZE = 20
FEATURE_SIZE = 14


def normalize_digit(ink):
    """Fit a cropped white-on-black digit on a 28×28 black canvas."""
    digit = Image.fromarray(ink.astype(np.uint8))
    if not digit.getbbox():
        raise ValueError("The digit contains no foreground pixels.")
    digit = digit.crop(digit.getbbox())
    digit.thumbnail((INK_SIZE, INK_SIZE), Image.Resampling.LANCZOS)
    # thumbnail only shrinks, so also scale small source images up.
    scale = INK_SIZE / max(digit.size)
    if scale > 1:
        digit = digit.resize(
            tuple(max(1, round(size * scale)) for size in digit.size),
            Image.Resampling.LANCZOS,
        )
    canvas = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE))
    canvas.paste(digit, tuple((CANVAS_SIZE - size) // 2 for size in digit.size))
    return canvas


def features(ink):
    """Return a flattened, downsampled vector of grayscale intensities."""
    small = normalize_digit(ink).resize(
        (FEATURE_SIZE, FEATURE_SIZE), Image.Resampling.BOX
    )
    return np.asarray(small, dtype=np.float32).ravel() / 255


def segment_image(image):
    """Return the binary image and individual characters in left-to-right order."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", image.size, "white")
    gray = Image.alpha_composite(background, image).convert("L")
    gray.thumbnail((1600, 600), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if np.median(border) > 127:
        pixels = 255 - pixels

    smoothed = ndimage.median_filter(pixels, size=3)
    if int(smoothed.max()) - int(np.median(smoothed)) < 12:
        raise ValueError("No clear ink found. Use dark ink and a plain background.")

    # Otsu chooses the threshold that maximizes separation of two pixel groups.
    histogram = np.bincount(smoothed.ravel(), minlength=256).astype(float)
    weights = np.cumsum(histogram)
    inverse_weights = weights[-1] - weights
    moments = np.cumsum(histogram * np.arange(256))
    numerator = (moments[-1] * weights - moments * weights[-1]) ** 2
    denominator = weights * inverse_weights
    scores = np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
    )
    foreground = smoothed > np.argmax(scores)

    labels, count = ndimage.label(foreground, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= max(4, round(foreground.size * 0.00005))
    keep[0] = False
    foreground = keep[labels]
    ink = foreground.astype(np.uint8) * 255

    # Blank columns separate characters written in one row.
    occupied = foreground.any(axis=0)
    boundaries = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
    crops = [ink[:, left:right] for left, right in boundaries.reshape(-1, 2)]
    if not crops:
        raise ValueError("No characters remained after noise removal.")
    return Image.fromarray(ink), crops
