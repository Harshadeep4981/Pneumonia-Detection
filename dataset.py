"""Official MedMNIST splits and shared image preprocessing."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
CLASS_NAMES = ["Normal", "Pneumonia"]


def preprocess_image(image):
    """Resize to 28x28 grayscale and map uint8 pixels to [0, 1]."""
    if isinstance(image, Image.Image):
        image = image.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
        arr = np.asarray(image, dtype=np.float32)
    else:
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim == 3:
            arr = np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("L").resize((28, 28), Image.Resampling.BILINEAR), dtype=np.float32)
        elif arr.shape != (28, 28):
            arr = np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("L").resize((28, 28), Image.Resampling.BILINEAR), dtype=np.float32)
        arr = arr.astype(np.float32)
    if arr.max(initial=0) > 1:
        arr /= 255.0
    return torch.from_numpy(arr.copy()).unsqueeze(0).float()


class MedMNISTDataset(Dataset):
    def __init__(self, split, augment=False, download=True):
        from medmnist import PneumoniaMNIST
        self.base = PneumoniaMNIST(split=split, root=str(DATA_DIR), download=download, size=28)
        self.augment = augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        x = preprocess_image(image)
        # Mild training-only spatial augmentation; no changes to validation/test.
        if self.augment:
            if torch.rand(()) < 0.5:
                x = torch.flip(x, dims=(2,))
            if torch.rand(()) < 0.25:
                x = torch.rot90(x, int(torch.randint(1, 4, (1,))), dims=(1, 2))
        return x, int(np.asarray(label).reshape(-1)[0])


def make_loaders(batch_size=64, workers=0):
    train = MedMNISTDataset("train", augment=True)
    val = MedMNISTDataset("val", augment=False)
    test = MedMNISTDataset("test", augment=False)
    pin = torch.cuda.is_available()
    return (DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin),
            DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin),
            DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin), train, val, test)
