"""Data pipeline for the FER2013 facial-expression images (Assessment W2, Task 1).

The images are small (48 x 48, one channel), so the whole dataset is decoded once into
a uint8 tensor. Every run then reads from memory, which is much faster than opening
28,709 JPEG files per epoch.

`preprocess_face` is the only route from an image to a network input. Training,
evaluation and the webcam application all use it, so they cannot drift apart.
"""
import hashlib
import json
import math
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE = 48
VAL_FRACTION = 0.15
SPLIT_SEED = 42            # the split never changes, whatever seed a training run uses
BLANK_STD = 5.0            # images with a pixel std (0-255 scale) below this are near-blank
FLAT_SHARE = 0.7           # images with more pure white or black than this are not photographs

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
# The notebooks point this at a shared Google Drive folder, so the group's runs collect in one place.
OUT_DIR = Path(os.environ.get("W2_OUTPUT_DIR", ROOT / "outputs"))


# ---------------------------------------------------------------- preprocessing
def to_gray48(image):
    """PIL image or numpy array (grey or RGB) -> 48 x 48 uint8 array."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert("L")
    if image.size != (IMG_SIZE, IMG_SIZE):
        image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def normalise(batch_uint8, mean, std):
    """uint8 tensor (N, 1, 48, 48) -> float tensor, scaled to 0-1 and standardised."""
    return (batch_uint8.float() / 255.0 - mean) / std


def preprocess_face(image, mean, std):
    """One image -> network input of shape (1, 1, 48, 48)."""
    return normalise(torch.from_numpy(to_gray48(image).copy())[None, None], mean, std)


# ---------------------------------------------------------------- loading
def find_split_dir(split, search_root):
    """Return the folder for `split` ('train' or 'test') that holds the seven class folders."""
    candidates = [search_root / split, *sorted((search_root / split).glob("**/"))]
    for folder in candidates:
        if all((folder / c).is_dir() for c in CLASSES):
            return folder
    return None


def prepare_folders(zip_dir=ROOT):
    """Unzip train.zip and test.zip into data/ when needed. The originals are not modified."""
    for split in ("train", "test"):
        if find_split_dir(split, DATA_DIR) is not None:
            continue
        archive = Path(zip_dir) / f"{split}.zip"
        if not archive.exists():
            raise FileNotFoundError(
                f"{archive} not found. Place train.zip and test.zip next to the notebook.")
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA_DIR / split)
        if find_split_dir(split, DATA_DIR) is None:
            raise RuntimeError(f"{archive} does not contain the seven class folders {CLASSES}.")


def load_split_images(split):
    """Decode one split. Returns images (N, 1, 48, 48) uint8, labels (N,) and file names."""
    folder = find_split_dir(split, DATA_DIR)
    if folder is None:
        raise FileNotFoundError(f"No '{split}' images in {DATA_DIR}; call prepare_folders() first.")
    images, labels, names = [], [], []
    for label, cls in enumerate(CLASSES):
        for path in sorted((folder / cls).iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with Image.open(path) as im:
                images.append(to_gray48(im))
            labels.append(label)
            names.append(f"{cls}/{path.name}")
    return (torch.from_numpy(np.stack(images))[:, None],
            torch.tensor(labels, dtype=torch.long), names)


# ---------------------------------------------------------------- audit
def image_hashes(images):
    """MD5 of the decoded pixels, so identical pictures match whatever their file name."""
    return [hashlib.md5(im.numpy().tobytes()).hexdigest() for im in images]


def not_a_face(images):
    """Mark near-blank pictures and the text messages or icons that websites show for missing ones.

    Such placeholders are almost entirely pure white or pure black. The limit was chosen by
    looking at training images only. A few grey icons are not caught.
    """
    x = images.flatten(1)
    white, black = (x >= 250).float().mean(1), (x <= 5).float().mean(1)
    return (x.float().std(1) < BLANK_STD) | (white > FLAT_SHARE) | (black > FLAT_SHARE)


def audit(train_images, train_labels, test_images, test_labels):
    """Count exact duplicates, contradictory labels and pictures that show no face."""
    h_train, h_test = image_hashes(train_images), image_hashes(test_images)
    labels_of = {}
    for h, y in zip(h_train, train_labels.tolist()):
        labels_of.setdefault(h, []).append(y)
    repeated = {h: ys for h, ys in labels_of.items() if len(ys) > 1}
    in_train = [h in labels_of for h in h_test]
    contradict = [h in labels_of and y not in labels_of[h]
                  for h, y in zip(h_test, test_labels.tolist())]

    return {
        "train_images": len(h_train),
        "test_images": len(h_test),
        "train_unique_images": len(labels_of),
        "train_redundant_copies": len(h_train) - len(labels_of),
        "train_duplicate_groups": len(repeated),
        "train_duplicate_groups_with_conflicting_labels":
            sum(len(set(ys)) > 1 for ys in repeated.values()),
        "test_images_also_in_train": sum(in_train),
        "test_images_in_train_with_a_different_label": sum(contradict),
        "test_redundant_copies": len(h_test) - len(set(h_test)),
        "train_not_a_face": int(not_a_face(train_images).sum()),
        "test_not_a_face": int(not_a_face(test_images).sum()),
    }


def clean_indices(images, labels):
    """Training images worth keeping: one copy of each picture, no contradictions, only faces.

    A picture that occurs with two different labels is removed altogether, because the pixels
    cannot say which label is right.
    """
    groups = {}
    for i, h in enumerate(image_hashes(images)):
        groups.setdefault(h, []).append(i)
    unusable = not_a_face(images)
    return torch.tensor(sorted(
        g[0] for g in groups.values()
        if len(set(labels[g].tolist())) == 1 and not unusable[g[0]]))


# ---------------------------------------------------------------- validation split
def make_split(images, labels, names):
    """Stratified 85/15 split of the training folder, saved to outputs/w2_split.json.

    Exact copies of a picture always go to the same side. A plain random split would put
    some copies in training and others in validation, and validation scores would then
    partly reward memorisation.
    """
    path = OUT_DIR / "w2_split.json"
    position = {n: i for i, n in enumerate(names)}
    if path.exists():
        saved = json.loads(path.read_text())
        if len(saved["train"]) + len(saved["val"]) != len(names):
            raise RuntimeError(f"{path} was made from a different dataset; delete it and re-run.")
        return (torch.tensor([position[n] for n in saved["train"]]),
                torch.tensor([position[n] for n in saved["val"]]))

    groups = {}
    for i, h in enumerate(image_hashes(images)):
        groups.setdefault(h, []).append(i)
    by_class = {c: [] for c in range(len(CLASSES))}
    for members in groups.values():                 # a group counts under its first label
        by_class[int(labels[members[0]])].append(members)

    rng = np.random.default_rng(SPLIT_SEED)
    train_idx, val_idx = [], []
    for members_list in by_class.values():
        target = VAL_FRACTION * sum(len(m) for m in members_list)
        taken = 0
        for g in rng.permutation(len(members_list)):
            if taken < target:
                val_idx += members_list[g]
                taken += len(members_list[g])
            else:
                train_idx += members_list[g]
    train_idx, val_idx = sorted(train_idx), sorted(val_idx)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": SPLIT_SEED, "val_fraction": VAL_FRACTION,
                                "train": [names[i] for i in train_idx],
                                "val": [names[i] for i in val_idx]}))
    return torch.tensor(train_idx), torch.tensor(val_idx)


def load_development_data():
    """Training and validation tensors, with the mean and std of the training part only.

    The test folder is deliberately not read here, so no training run can see it.
    """
    images, labels, names = load_split_images("train")
    tr, va = make_split(images, labels, names)
    pixels = images[tr].float() / 255.0
    return {"train_x": images[tr], "train_y": labels[tr],
            "val_x": images[va], "val_y": labels[va],
            "mean": round(float(pixels.mean()), 6), "std": round(float(pixels.std()), 6)}


# ---------------------------------------------------------------- augmentation
def augment(x, max_degrees=10.0, max_shift=0.10, erase_p=0.25):
    """Random flip, rotation, translation and erasing. Each image gets its own draw.

    x is a normalised batch, so 0 is the mean grey level; it fills erased areas. The
    training loop is the only caller: validation and test images stay unchanged.
    """
    n, _, h, w = x.shape
    dev = x.device
    angle = (torch.rand(n, device=dev) * 2 - 1) * math.radians(max_degrees)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    # affine_grid coordinates run from -1 to 1, so a shift of 10% of the width is 0.2
    shift = (torch.rand(n, 2, device=dev) * 2 - 1) * 2 * max_shift
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack([torch.stack([flip * cos, -sin, shift[:, 0]], 1),
                         torch.stack([flip * sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    # random erasing (Zhong et al., 2020): one rectangle, each side 15-45% of the image
    size = (torch.rand(n, 2, device=dev) * 0.30 + 0.15) * torch.tensor([h, w], device=dev)
    start = torch.rand(n, 2, device=dev) * (torch.tensor([h, w], device=dev) - size)
    rows = torch.arange(h, device=dev)[None, :]
    cols = torch.arange(w, device=dev)[None, :]
    in_rows = (rows >= start[:, :1]) & (rows < start[:, :1] + size[:, :1])
    in_cols = (cols >= start[:, 1:]) & (cols < start[:, 1:] + size[:, 1:])
    chosen = torch.rand(n, device=dev) < erase_p
    mask = in_rows[:, :, None] & in_cols[:, None, :] & chosen[:, None, None]
    return x.masked_fill(mask[:, None], 0.0)
