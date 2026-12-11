"""Load PlantVillage from the Hugging Face Hub and turn it into PyTorch DataLoaders.

Dataset: mohanty/PlantVillage (colour images), ~54k leaf photos, 38 classes
(14 crops, healthy + diseases). Its official 80/20 train/test split keeps all
photos of the same physical leaf on one side, so the test set has no
near-duplicates of training images.

The Hub repo is now a loading *script* plus a 2 GB data.zip, which recent
versions of `datasets` refuse to run. So we download data.zip and the official
split lists ourselves and build the dataset from the files.
"""

from pathlib import Path

import torch
from datasets import ClassLabel, Image
from torch.utils.data import DataLoader
from torchvision import transforms

DATASET = "mohanty/PlantVillage"
CONFIG = "color"   # which image set to use: color, grayscale or segmented
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet stats


def train_transform():
    # Augmentation: the model sees slightly different crops / angles / lighting
    # every epoch, which helps it generalise beyond the lab photos.
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def find_columns(ds):
    """Find the image and label column names, whatever the dataset calls them."""
    img = next(k for k, f in ds.features.items() if isinstance(f, Image))
    lab = next(k for k, f in ds.features.items() if isinstance(f, ClassLabel))
    return img, lab


def pretty_name(raw: str) -> str:
    """'Tomato___Late_blight' -> 'Tomato - Late blight'."""
    crop, _, condition = raw.partition("___")
    clean = lambda s: s.replace("_", " ").replace(",", "").replace("  ", " ").strip()
    return f"{clean(crop)} - {clean(condition)}" if condition else clean(crop)


def _with(ds, img_col, lab_col, tf):
    def apply(batch):
        return {"pixels": [tf(im.convert("RGB")) for im in batch[img_col]],
                "label": batch[lab_col]}
    return ds.with_transform(apply)


def collate(examples):
    return (torch.stack([e["pixels"] for e in examples]),
            torch.tensor([e["label"] for e in examples]))


def make_loaders(dsdict, batch_size=64, val_fraction=0.1, subset=None,
                 num_workers=2, seed=42):
    """Build train / val / test loaders from a DatasetDict with 'train' and 'test'.

    val is carved out of train (stratified by class) and used to pick the best
    epoch. test is only touched once, at the very end.
    """
    train_full, test = dsdict["train"], dsdict["test"]
    img_col, lab_col = find_columns(train_full)
    if subset:   # quick experiments: use only N training images
        train_full = train_full.shuffle(seed=seed).select(range(min(subset, len(train_full))))
    split = train_full.train_test_split(test_size=val_fraction, seed=seed,
                                        stratify_by_column=lab_col)
    class_names = train_full.features[lab_col].names

    kw = dict(batch_size=batch_size, num_workers=num_workers, collate_fn=collate)
    return (
        DataLoader(_with(split["train"], img_col, lab_col, train_transform()), shuffle=True, **kw),
        DataLoader(_with(split["test"], img_col, lab_col, eval_transform()), **kw),
        DataLoader(_with(test, img_col, lab_col, eval_transform()), **kw),
        class_names,
    )


def build_dataset(root, splits):
    """Turn {'train': [relative paths], 'test': [...]} into a DatasetDict.

    Each path looks like 'raw/color/<Crop___Condition>/<file>.JPG'; the label is
    the folder name. Images stay on disk and are decoded lazily.
    """
    from datasets import ClassLabel, Dataset, DatasetDict, Features, Image
    root = Path(root)
    classes = sorted({Path(p).parent.name for paths in splits.values() for p in paths})
    index = {c: i for i, c in enumerate(classes)}
    features = Features({"image": Image(), "label": ClassLabel(names=classes)})
    return DatasetDict({
        name: Dataset.from_dict(
            {"image": [str(root / p) for p in paths],
             "label": [index[Path(p).parent.name] for p in paths]},
            features=features)
        for name, paths in splits.items()})


def load_plantvillage(cache_dir=None):
    """Download PlantVillage (first run only, ~2 GB) and return a DatasetDict."""
    import zipfile
    from huggingface_hub import hf_hub_download

    root = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "plantvillage"
    splits = {}
    for name in ("train", "test"):
        path = hf_hub_download(DATASET, f"splits/{CONFIG}_{name}.txt", repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            splits[name] = [line.strip() for line in f if line.strip()]

    done = root / ".extracted"
    if not done.exists():
        print("Downloading and extracting PlantVillage (first run only) ...")
        archive = hf_hub_download(DATASET, "data.zip", repo_type="dataset")
        wanted = set(splits["train"]) | set(splits["test"])
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if member in wanted:
                    zf.extract(member, root)
        done.touch()
    return build_dataset(root, splits)


if __name__ == "__main__":
    ds = load_plantvillage()
    print(ds)
    _, lab = find_columns(ds["train"])
    print([pretty_name(n) for n in ds["train"].features[lab].names])
