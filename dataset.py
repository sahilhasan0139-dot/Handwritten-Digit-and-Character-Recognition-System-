"""Download and read the four EMNIST ByClass IDX gzip files."""

import gzip
import io
import shutil
import string
import struct
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

CLASSES = string.digits + string.ascii_uppercase + string.ascii_lowercase
MIRROR = "https://huggingface.co/datasets/Heliosoph/EMNIST/resolve/e1ce0ec731a6482d8a708c641c2030d6a6cc1f31/"


def dataset_stream(data_dir, name):
    path = data_dir / name
    if not path.is_file():
        archive = data_dir / "gzip.zip"
        if archive.is_file():
            with ZipFile(archive) as bundle:
                return io.BytesIO(bundle.read(f"gzip/{name}"))
        partial = path.with_suffix(".part")
        print(f"Downloading {name}", flush=True)
        try:
            with urlopen(MIRROR + name, timeout=90) as response, partial.open("wb") as dest:
                shutil.copyfileobj(response, dest)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    return path.open("rb")


def read_split(data_dir, split, limit_per_class, seed):
    """Sample each class reproducibly from the requested official split."""
    data_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"emnist-byclass-{split}-"
    with dataset_stream(data_dir, prefix + "labels-idx1-ubyte.gz") as raw:
        with gzip.GzipFile(fileobj=raw) as source:
            magic, count = struct.unpack(">II", source.read(8))
            labels = np.frombuffer(source.read(), dtype=np.uint8)
    if magic != 2049 or len(labels) != count or set(labels.tolist()) != set(range(62)):
        raise ValueError("The labels are not a complete EMNIST ByClass split.")

    rng = np.random.default_rng(seed)
    groups = []
    for index in range(len(CLASSES)):
        available = np.flatnonzero(labels == index)
        groups.append(rng.choice(available, min(len(available), limit_per_class), replace=False))
    indices = np.sort(np.concatenate(groups))

    images = []
    batch_size = 8192
    with dataset_stream(data_dir, prefix + "images-idx3-ubyte.gz") as raw:
        with gzip.GzipFile(fileobj=raw) as source:
            if struct.unpack(">IIII", source.read(16)) != (2051, count, 28, 28):
                raise ValueError("The images do not match the EMNIST ByClass labels.")
            for start in range(0, count, batch_size):
                rows = min(batch_size, count - start)
                block = np.frombuffer(source.read(rows * 784), dtype=np.uint8)
                block = block.reshape(rows, 28, 28)
                first, last = np.searchsorted(indices, [start, start + rows])
                # The EMNIST IDX glyphs are stored with the two axes swapped.
                images.append(block[indices[first:last] - start].transpose(0, 2, 1))

    characters = np.asarray(list(CLASSES))[labels[indices]]
    return np.concatenate(images), characters
