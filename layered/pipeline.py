"""Image -> ordered stack of RGBA layers (with optional albedo and shading)."""
import json, os, urllib.request, warnings, zipfile
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from . import GROUPS
from .model import build, predict

LAMA_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
DEPTH_ID = "depth-anything/Depth-Anything-V2-Small-hf"
INTRINSIC_ID = "prs-eth/marigold-iid-lighting-v1-1"


class LaMa:
    def __init__(self, path, device):
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            print("Downloading inpainting model (about 200 MB)...")
            urllib.request.urlretrieve(LAMA_URL, path + ".part")
            os.replace(path + ".part", path)
        load = getattr(torch.jit, "load", None)
        if load is None:
            from torch.jit._serialization import load
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = load(path, map_location=device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, image, hole):
        if not hole.any():
            return image.copy()
        h, w = image.shape[:2]
        pad = ((0, -h % 8), (0, -w % 8))
        img = np.pad(image, pad + ((0, 0),), mode="symmetric")
        msk = np.pad(hole.astype(np.uint8), pad, mode="symmetric")
        x = torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float().to(self.device) / 255
        m = torch.from_numpy(msk.copy())[None, None].float().to(self.device)
        out = self.model(x, m)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:h, :w]
        out = (out * 255).round().astype(np.uint8)
        return np.where(hole[..., None], out, image)


class LayerPipeline:
    def __init__(self, seg_dir="checkpoints/best", lama_path="weights/big-lama.pt",
                 intrinsic=True, device=None):
        from transformers import pipeline
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seg = build(seg_dir).to(self.device).eval()
        self.depth_model = pipeline("depth-estimation", model=DEPTH_ID, device=self.device)
        self.inpaint = LaMa(lama_path, self.device)
        self.intrinsic = None
        if intrinsic:
            import diffusers
            kw = {"variant": "fp16", "torch_dtype": torch.float16} if self.device == "cuda" else {}
            self.intrinsic = diffusers.MarigoldIntrinsicsPipeline.from_pretrained(INTRINSIC_ID, **kw).to(self.device)

    def depth(self, image):
        """Relative depth in [0, 1]; larger means nearer."""
        d = self.depth_model(Image.fromarray(image))["predicted_depth"]
        d = np.asarray(d.detach().cpu().float()).squeeze()
        d = cv2.resize(d, (image.shape[1], image.shape[0]))
        return (d - d.min()) / max(float(d.max() - d.min()), 1e-6)

    def decompose(self, image):
        pipe = self.intrinsic
        out = pipe(Image.fromarray(image))
        vis = pipe.image_processor.visualize_intrinsics(out.prediction, pipe.target_properties)[0]
        size = (image.shape[1], image.shape[0])
        return {k: np.array(vis[k].convert("RGB").resize(size)) for k in ("albedo", "shading")}

    def __call__(self, pil, max_side=1024, min_area=0.005):
        pil = ImageOps.exif_transpose(pil).convert("RGB")
        pil.thumbnail((max_side, max_side))
        image = np.array(pil)
        groups = predict(self.seg, image)
        return compose_layers(image, groups, self.depth, self.inpaint,
                              self.decompose if self.intrinsic else None, min_area)


def compose_layers(image, groups, depth_fn, inpaint_fn, decompose_fn=None, min_area=0.005):
    h, w = image.shape[:2]
    depth = depth_fn(image)
    kernel = np.ones((3, 3), np.uint8)
    objects, union = [], np.zeros((h, w), bool)
    for g in range(1, len(GROUPS)):
        binary = cv2.morphologyEx((groups == g).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(binary)
        for c in range(1, n):
            if stats[c, cv2.CC_STAT_AREA] < min_area * h * w:
                continue
            mask = comp == c
            union |= mask
            objects.append((float(np.median(depth[mask])), GROUPS[g], mask))
    objects.sort(key=lambda o: -o[0])

    grow = max(5, round(max(h, w) / 100)) | 1
    hole = cv2.dilate(union.astype(np.uint8), np.ones((grow, grow), np.uint8)).astype(bool)
    background = inpaint_fn(image, hole)
    bg_depth = depth_fn(background) if union.any() else depth
    near = bg_depth > np.median(bg_depth)

    maps_fg = decompose_fn(image) if decompose_fn else {}
    maps_bg = (decompose_fn(background) if union.any() else maps_fg) if decompose_fn else {}

    def layer(name, group, d, rgb, alpha, maps):
        item = {"name": name, "group": group, "depth": round(d, 4), "rgba": np.dstack([rgb, alpha])}
        for k, v in maps.items():
            item[k] = np.dstack([v, alpha])
        return item

    layers, count = [], {}
    for d, group, mask in objects:
        count[group] = count.get(group, 0) + 1
        soft = cv2.GaussianBlur(mask.astype(np.uint8) * 255, (3, 3), 0)
        layers.append(layer(f"{group}_{count[group]}", group, d, image, soft, maps_fg))
    if near.any():
        layers.append(layer("background_near", "background", float(np.median(bg_depth[near])),
                            background, near.astype(np.uint8) * 255, maps_bg))
    layers.append(layer("background_far", "background",
                        float(np.median(bg_depth[~near])) if (~near).any() else 0.0,
                        background, np.full((h, w), 255, np.uint8), maps_bg))
    composite = flatten([l["rgba"] for l in layers])
    mse = float(np.mean((composite.astype(np.float32) - image.astype(np.float32)) ** 2))
    return {"image": image, "layers": layers, "composite": composite, "depth": (depth * 255).astype(np.uint8),
            "psnr": round(10 * float(np.log10(255 ** 2 / max(mse, 1e-10))), 2)}


def flatten(rgbas):
    """Composite a near-to-far list of RGBA layers."""
    out = np.zeros(rgbas[0].shape[:2] + (3,), np.float32)
    for rgba in reversed(rgbas):
        a = rgba[..., 3:].astype(np.float32) / 255
        out = out * (1 - a) + rgba[..., :3] * a
    return out.round().astype(np.uint8)


def parallax_gif(result, path, frames=24, width=480):
    layers = result["layers"]
    h, w = result["image"].shape[:2]
    scale = min(1.0, width / w)
    size = (round(w * scale), round(h * scale))
    small = [(cv2.resize(l["rgba"], size, interpolation=cv2.INTER_AREA), l["depth"]) for l in layers]
    out = []
    for t in range(frames):
        phase = np.sin(2 * np.pi * t / frames)
        moved = []
        for rgba, d in small:
            m = np.float32([[1, 0, phase * d * size[0] * 0.03], [0, 1, 0]])
            moved.append(cv2.warpAffine(rgba, m, size, borderMode=cv2.BORDER_REPLICATE))
        out.append(Image.fromarray(flatten(moved)))
    out[0].save(path, save_all=True, append_images=out[1:], duration=80, loop=0)
    return path


def save(result, folder):
    os.makedirs(folder, exist_ok=True)
    files, manifest = [], []

    def write(name, array):
        path = os.path.join(folder, name)
        Image.fromarray(array).save(path)
        files.append(path)

    for i, l in enumerate(result["layers"]):
        stem = f"{i:02d}_{l['name']}"
        write(stem + ".png", l["rgba"])
        for k in ("albedo", "shading"):
            if k in l:
                write(f"{stem}_{k}.png", l[k])
        manifest.append({"order_near_to_far": i, "name": l["name"], "group": l["group"],
                         "depth": l["depth"], "file": stem + ".png"})
    write("composite.png", result["composite"])
    write("depth.png", result["depth"])
    path = os.path.join(folder, "manifest.json")
    json.dump({"recomposition_psnr_db": result["psnr"], "layers": manifest}, open(path, "w"), indent=2)
    files.append(path)
    files.append(parallax_gif(result, os.path.join(folder, "parallax.gif")))
    zpath = os.path.join(folder, "layers.zip")
    with zipfile.ZipFile(zpath, "w") as z:
        for f in files:
            z.write(f, os.path.basename(f))
    return zpath
