import random
import importlib.util
from typing import List, Tuple
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

_cfg_spec = importlib.util.spec_from_file_location("cfg_module", Path(__file__).with_name("2_train_config.py"))
if _cfg_spec is None or _cfg_spec.loader is None:
    raise ImportError("Cannot load 2_train_config.py")
_cfg_module = importlib.util.module_from_spec(_cfg_spec)
_cfg_spec.loader.exec_module(_cfg_module)
TrainConfig = _cfg_module.TrainConfig

# AUGMENTATION 
def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),

        transforms.RandomHorizontalFlip(p=0.5),

        # transforms.RandomVerticalFlip(p=0.5),

        transforms.RandomRotation(degrees=10),

        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),

        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.1,
            saturation=0.0,
            hue=0.0
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # VALIDATION / TEST
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    return train_tf, eval_tf

def split_train_val(dataset_len: int, val_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    indices = list(range(dataset_len))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_size = int(dataset_len * val_ratio)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    return train_indices, val_indices

def make_dataloaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:

    train_dir = cfg.data_root / "train"
    test_dir  = cfg.data_root / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError("Expected folders: <data_root>/train and <data_root>/test")

    train_tf, eval_tf = build_transforms(cfg.image_size)

    # Load dataset 2 lần để tránh leakage transform
    train_ds_aug  = datasets.ImageFolder(str(train_dir), transform=train_tf)
    train_ds_eval = datasets.ImageFolder(str(train_dir), transform=eval_tf)

    classes = train_ds_aug.classes

    # Split train/val
    train_indices, val_indices = split_train_val(
        len(train_ds_aug),
        cfg.val_ratio,
        cfg.seed
    )

    # Train dùng augmentation
    train_subset = Subset(train_ds_aug, train_indices)

    # Val KHÔNG augmentation
    val_subset   = Subset(train_ds_eval, val_indices)

    # Test độc lập
    test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tf)

    train_loader = DataLoader(
        train_subset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader, classes