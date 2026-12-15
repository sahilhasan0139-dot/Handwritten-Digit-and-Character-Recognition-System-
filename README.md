# Ink Reader

A small interface update to the original Handwritten Digit and Character Recognition System. The count shows detected segments. Clear resets the screen. The KNN model and recognition code are unchanged.

# Handwritten Digit and Character Recognition System

This project reads one row of separated handwritten characters from a scanned
image or phone photo. It supports digits 0–9, uppercase A–Z, and lowercase a–z.

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Tkinter desktop interface |
| `processing.py` | Noise removal, Otsu binarization, segmentation, and normalization |
| `predict.py` | Shared recognition pipeline and terminal interface |
| `dataset.py` | EMNIST download, IDX loading, label conversion, and sampling |
| `train.py` | Train and evaluate the 62-class KNN classifier |
| `requirements.txt` | Python dependencies |
| `model/` | Serialized classifier |
| `samples/` | Mixed-case demonstration image |
| `results/` | Measured results and processed previews |
| `PROJECT_GUIDE.md` | Report outline, method, demo plan, and viva material |

## Windows setup

1. Extract the ZIP and open the inner `InkReader` folder in VS Code.
2. Open **Terminal → New Terminal** and run these commands in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Run the commands with Python 3.12 installed. If you already have a Python 3.12
environment from the digits-only project, creating the new environment above
keeps the two project copies independent.

Click **Choose image** and select the supplied image under `samples/`. The app
shows the original image, the binary image, and the individual character crops.
The supplied sample should read **Ab3Z7**. It combines five selected glyphs
from the held-out EMNIST test split to demonstrate the full pipeline.
To exit, close the app window.

## Run in the terminal

```powershell
.\.venv\Scripts\python.exe predict.py samples/Ab3Z7.png
```

The two image files in `results/` show the binary input and normalized crops
from the most recent terminal prediction.

## Train the classifier yourself

```powershell
.\.venv\Scripts\python.exe train.py
```

The first training run downloads four EMNIST ByClass files and caches them in
`data/`. Subsequent training runs reuse the files. By default, training uses up
to 500 labeled samples per class, and evaluation uses up to 100 per class from
the separate official test split. Use `--train-per-class` and `--test-per-class`
to change those limits. Training saves a classifier, JSON metrics, and a
confusion matrix. The bundled model achieved **63.32% accuracy on 6,200**
held-out individual glyphs after training on 31,000 examples. This measures
glyph classification and should be reported separately from recognition of
complete rows in photos.

If the automatic download fails, use the **Binary format** link on the
[NIST EMNIST page](https://www.nist.gov/itl/products-and-services/emnist-dataset).
Place the archive at `data/gzip.zip` and rerun training. You can also put the four
`emnist-byclass-*.gz` image and label files directly inside `data/`.

## Input tips

Write one row in dark ink on plain paper and leave a visible gap between
characters. Use even lighting and crop away other writing. Touching symbols can
merge into a single segment. Some isolated shapes, such as O and 0 or C and c,
are difficult to distinguish when they are written alike. For a reliable demo,
try letters with distinct lowercase shapes, such as b and g.

## Dataset credit

Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). *EMNIST: an extension
of MNIST to handwritten letters*. [Paper](https://arxiv.org/abs/1702.05373).
Raw files are from the [Heliosoph EMNIST mirror](https://huggingface.co/datasets/Heliosoph/EMNIST)
or the official NIST distribution when using the manual setup.
