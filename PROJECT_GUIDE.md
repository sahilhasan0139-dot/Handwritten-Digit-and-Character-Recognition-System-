# Project 7 — Handwritten Digit and Character Recognition System

## Objective

Read a cropped handwritten field from a scan or photo and output alphanumeric
text. Demonstrate preprocessing, segmentation, and classification.

## Workflow

```mermaid
flowchart TB
    A["Scanned image or photo"] --> B["Grayscale and median filtering"]
    B --> C["Otsu binarization"]
    C --> D["Separate characters using blank columns"]
    D --> E["Normalize each crop and extract pixel features"]
    E --> F["Classify with KNN"]
    F --> G["Join labels from left to right"]
```

1. **Denoising.** Grayscale conversion keeps pixel brightness. A 3 × 3
   median filter removes some isolated noise. Small connected components
   are also removed after binarization.
2. **Binarization.** Otsu's method chooses a brightness threshold to separate
   ink from background. The border brightness determines image polarity.
3. **Segmentation.** Blank columns separate adjacent groups of ink. Each group
   becomes a character crop.
4. **Normalization.** Each glyph is fitted on a 28 × 28 canvas without stretching
   its aspect ratio. The app downsamples the canvas to 14 × 14, producing 196
   grayscale features.
5. **Classification.** The distance-weighted KNN classifier predicts a label
   from the five nearest stored examples. The app preserves case and joins
   the labels in order.

## Dataset and evaluation

EMNIST ByClass provides handwritten digits and uppercase and lowercase letters.
The code samples each class from the dataset's separate training and test
splits and reports accuracy, precision, recall, F1 and a confusion matrix.
The matrix rows are actual labels, and its columns are predicted labels.
Diagonal cells show correct classifications.

For end-to-end testing, collect 10 fresh handwritten rows on plain paper.
Record the expected text and predicted text, including the case of each letter.
The exact-match score is the number of correctly read rows divided by 10.
Report that result separately from the dataset classification accuracy.

## Report outline

1. Title page and student details
2. Problem statement and objective
3. Technology and EMNIST dataset
4. System diagram and preprocessing steps
5. Implementation screenshots and a sample prediction
6. Dataset results and fresh handwriting tests
7. Limitations, conclusion, and references

## Viva questions

**Why use EMNIST ByClass?** It has separate labels for digits, uppercase letters
and lowercase letters.

**Why binarize the image?** A binary image makes it easier to separate
foreground ink from the background.

**Why leave gaps?** The segmenter looks for blank columns between adjacent
characters. Touching handwriting can turn two characters into one crop.

**Why normalize?** The model needs a consistent feature vector size for each
character, even when the original writing varies in size.

**Why can O and 0 be confused?** Their shape can be almost identical in an
isolated crop. The model sees the glyph shape and does not use word or field
context to decide.
