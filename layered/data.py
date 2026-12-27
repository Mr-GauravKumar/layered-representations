"""COCO instance annotations turned into 6-group semantic masks."""
import json, os, random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from . import GROUPS, IGNORE

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def group_of(supercategory):
    return GROUPS.index(supercategory) if supercategory in GROUPS[1:5] else GROUPS.index("object")


def split_ids(ids, n_val=500, n_test=500, seed=42):
    """Fixed, disjoint train/val/test split of image ids."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n_test = min(n_test, len(ids) // 5)
    n_val = min(n_val, len(ids) // 5)
    return ids[n_test + n_val:], ids[n_test:n_test + n_val], ids[:n_test]


class Coco:
    def __init__(self, image_dir, ann_file):
        from pycocotools.coco import COCO
        self.api = COCO(ann_file)
        self.image_dir = image_dir
        self.cat_group = {c["id"]: group_of(c["supercategory"]) for c in self.api.dataset["categories"]}

    def ids(self):
        return list(self.api.imgs)

    def image(self, i):
        path = os.path.join(self.image_dir, self.api.imgs[i]["file_name"])
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def mask(self, i):
        info = self.api.imgs[i]
        out = np.zeros((info["height"], info["width"]), np.uint8)
        anns = self.api.loadAnns(self.api.getAnnIds(imgIds=i))
        # large first, so small objects stay on top; crowds are ignored in loss and metrics
        for a in sorted(anns, key=lambda a: -a["area"]):
            m = self.api.annToMask(a).astype(bool)
            out[m] = IGNORE if a.get("iscrowd") else self.cat_group[a["category_id"]]
        return out


class GroupDataset(Dataset):
    def __init__(self, coco, ids, size=512):
        self.coco, self.ids, self.size = coco, ids, size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        i, s = self.ids[k], self.size
        img, mask = self.coco.image(i), self.coco.mask(i)
        scale = s / min(img.shape[:2]) * random.uniform(0.75, 1.5)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        ph, pw = max(0, s - img.shape[0]), max(0, s - img.shape[1])
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
        y, x = random.randint(0, img.shape[0] - s), random.randint(0, img.shape[1] - s)
        img, mask = img[y:y + s, x:x + s], mask[y:y + s, x:x + s]
        if random.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        img = cv2.convertScaleAbs(np.ascontiguousarray(img), alpha=random.uniform(0.8, 1.2), beta=random.uniform(-20, 20))
        x_t = torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))
        return x_t, torch.from_numpy(np.ascontiguousarray(mask)).long()
