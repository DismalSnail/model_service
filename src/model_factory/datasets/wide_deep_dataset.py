from typing import Dict, List, Tuple, Union

import numpy as np
import torch
from sklearn.utils import Bunch
from torch.utils.data import Dataset
from torchvision.transforms import Compose

from src.model_factory.utils.wdtypes import Optional, Transforms


class WideDeepDataset(Dataset):
    def __init__(
        self,
        x_wide: Optional[np.ndarray] = None,
        x_text: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        target: Optional[np.ndarray] = None,
        transforms: Optional[Union[Transforms, Compose]] = None,
    ):
        super(WideDeepDataset, self).__init__()
        self.x_wide = x_wide
        self.x_text = x_text
        self.transforms = transforms
        if self.transforms:
            if isinstance(self.transforms, Compose):
                self.transforms_names = [
                    tr.__class__.__name__ for tr in self.transforms.transforms
                ]
            else:
                self.transforms_names = [self.transforms.__class__.__name__]
        else:
            self.transforms_names = []
        self.y = target

    def __getitem__(self, idx: int):  # noqa: C901
        x = Bunch()
        if self.x_wide is not None:
            x.wide = self.x_wide[idx]
        if self.x_text is not None:
            if isinstance(self.x_text, list):
                x.deep_text = [self.x_text[i][idx] for i in range(len(self.x_text))]
            else:
                x.deep_text = self.x_text[idx]
        if self.y is None:
            return x
        else:
            y = self.y[idx]
            return x, y

    def _prepare_images(self, xdi: np.ndarray):
        if "int" in str(xdi.dtype) and "uint8" != str(xdi.dtype):
            xdi = xdi.astype("uint8")
        if "float" in str(xdi.dtype) and "float32" != str(xdi.dtype):
            xdi = xdi.astype("float32")
        if not self.transforms or "ToTensor" not in self.transforms_names:
            if xdi.ndim == 2:
                xdi = xdi[:, :, None]
            if xdi.shape[0] != 3:
                xdi = xdi.transpose(2, 0, 1)
            if "int" in str(xdi.dtype):
                xdi = (xdi / xdi.max()).astype("float32")
        if "ToTensor" in self.transforms_names:
            xdi = self.transforms(xdi)
        elif self.transforms:
            xdi = self.transforms(torch.tensor(xdi))
        return xdi

    def __len__(self):
        if self.x_wide is not None:
            return len(self.x_wide)
        if self.x_text is not None:
            if isinstance(self.x_text, list):
                return len(self.x_text[0])
            else:
                return len(self.x_text)


class GroupWideDeepDataset(Dataset):
    def __init__(
        self,
        group_sizes: np.ndarray,
        x_wide: Optional[np.ndarray] = None,
        x_text: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        target: Optional[np.ndarray] = None,
        transforms: Optional[Union[Transforms, Compose]] = None,
    ):
        super(GroupWideDeepDataset, self).__init__()
        self.group_sizes = group_sizes
        self.group_cumsum = np.cumsum([0] + self.group_sizes)
        self.group_cumsum = np.insert(self.group_cumsum, 0, 0)
        self.num_groups = len(self.group_sizes)

        self.x_wide = x_wide
        self.x_text = x_text

        self.transforms = transforms
        if self.transforms:
            if isinstance(self.transforms, Compose):
                self.transforms_names = [
                    tr.__class__.__name__ for tr in self.transforms.transforms
                ]
            else:
                self.transforms_names = [self.transforms.__class__.__name__]
        else:
            self.transforms_names = []

        self.y = target

    def __getitem__(self, idx: int):
        print(idx)
        start_idx = self.group_cumsum[idx]
        end_idx = self.group_cumsum[idx + 1]

        x = Bunch()
        if self.x_wide is not None:
            x.wide = self.x_wide[start_idx:end_idx]
        if self.x_text is not None:
            if isinstance(self.x_text, list):
                x.deep_text = [
                    self.x_text[i][start_idx:end_idx] for i in range(len(self.x_text))
                ]
            else:
                x.deep_text = self.x_text[start_idx:end_idx]

        if self.y is None:
            return x
        else:
            y = self.y[start_idx:end_idx]
            return x, y

    def _prepare_images(self, xdi: np.ndarray):
        if "int" in str(xdi.dtype) and "uint8" != str(xdi.dtype):
            xdi = xdi.astype("uint8")
        if "float" in str(xdi.dtype) and "float32" != str(xdi.dtype):
            xdi = xdi.astype("float32")
        if not self.transforms or "ToTensor" not in self.transforms_names:
            # first dim will be the size of the group, so ndim == 3 implies
            # 2D images
            if xdi.ndim == 3:
                xdi = xdi[:, :, :, None]
            # Group Size, Height, Width, Channel -> Group Size, Channel,
            # Height, Width
            if xdi.shape[1] != 3:
                xdi = xdi.transpose(0, 3, 1, 2)
            if "int" in str(xdi.dtype):
                xdi = (xdi / xdi.max()).astype("float32")
        # if ToTensor() is included, simply apply transforms
        if "ToTensor" in self.transforms_names:
            xdi = self.transforms(xdi)
        # else apply transforms on the result of calling torch.tensor on
        # xdi after all the previous manipulation
        elif self.transforms:
            xdi = self.transforms(torch.tensor(xdi))
        return xdi

    def __len__(self):
        return self.num_groups

def group_collate_fn(batch: List[Tuple[Bunch, np.ndarray]]):

    all_targets: List[np.ndarray] = []
    all_features: Dict[str, Union[List[np.ndarray], List[List[np.ndarray]]]] = {
        "wide": [],
        "deep_text": []
    }
    for features, targets in batch:
        for key in all_features.keys():
            if key in features:
                all_features[key].append(features[key])
        all_targets.append(targets)
    all_features = {k: v for k, v in all_features.items() if v}

    batch_features: Dict[str, Union[torch.Tensor, List[torch.Tensor]]] = {}

    for key, value in all_features.items():
        if isinstance(value[0], list):
            value = [
                np.concatenate([v[i] for v in value], axis=0)
                for i in range(len(value[0]))
            ]
            batch_features[key] = [torch.from_numpy(v) for v in value]
        else:
            batch_features[key] = torch.from_numpy(np.concatenate(value, axis=0))

    batch_targets = torch.from_numpy(np.concatenate(all_targets, axis=0))

    return batch_features, batch_targets
