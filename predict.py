"""Predict letters and digits from an image and save the preprocessing output."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError

from processing import features, normalize_digit, segment_image

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model" / "characters.joblib"


def recognize(path):
    if not MODEL.is_file():
        raise ValueError("Run python train.py to train the EMNIST classifier.")
    with Image.open(path) as image:
        binary, crops = segment_image(image)
    model = joblib.load(MODEL)
    vectors = np.stack([features(crop) for crop in crops])
    characters = model["classifier"].predict(vectors)
    prediction = "".join(str(character) for character in characters)
    previews = [normalize_digit(crop) for crop in crops]
    return prediction, binary, previews, model["dataset"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    try:
        prediction, binary, previews, dataset = recognize(args.image)
    except (OSError, ValueError, UnidentifiedImageError) as error:
        parser.exit(1, f"Could not recognize the image. {error}\n")

    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    binary.save(output / "processed.png")
    strip = Image.new("L", (32 * len(previews), 28))
    for index, digit in enumerate(previews):
        strip.paste(digit, (32 * index, 0))
    strip.save(output / "segmented_characters.png")
    print(f"Prediction: {prediction} ({dataset} model)")
    print(f"Images saved to {output}")


if __name__ == "__main__":
    main()
