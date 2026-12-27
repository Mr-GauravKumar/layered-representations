"""Compare the fine-tuned model with baselines on the held-out test split, and make figures."""
import argparse, json, os, time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from layered import GROUPS, IGNORE
from layered.data import Coco, group_of, split_ids
from layered.model import build, confusion, predict, scores

COLORS = np.array([[40, 40, 40], [220, 60, 60], [240, 160, 40], [60, 120, 220], [60, 170, 90], [160, 90, 200]], np.uint8)
ALIASES = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch", "pottedplant": "potted plant",
           "diningtable": "dining table", "tvmonitor": "tv"}


class Mask2Former:
    """Pretrained COCO instance model, mapped to the 6 groups (baseline)."""
    def __init__(self, name, coco, device):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(name).to(device).eval()
        cats = {c["name"].replace(" ", ""): group_of(c["supercategory"]) for c in coco.api.dataset["categories"]}
        self.map = {}
        for i, label in self.model.config.id2label.items():
            key = ALIASES.get(label.strip(), label.strip()).replace(" ", "")
            if key not in cats:
                print("warning: unmapped baseline label", label)
            self.map[int(i)] = cats.get(key, GROUPS.index("object"))
        self.device = device

    @torch.inference_mode()
    def __call__(self, image):
        inputs = self.proc(images=Image.fromarray(image), return_tensors="pt").to(self.device)
        res = self.proc.post_process_instance_segmentation(self.model(**inputs), target_sizes=[image.shape[:2]])[0]
        seg = res["segmentation"].cpu().numpy()
        out = np.zeros(image.shape[:2], np.uint8)
        for s in sorted(res["segments_info"], key=lambda s: s["score"]):
            out[seg == s["id"]] = self.map[s["label_id"]]
        return out


def figures(coco, ids, ours, results, history):
    os.makedirs("results", exist_ok=True)
    if history:
        ep = [r["epoch"] for r in history]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        ax[0].plot(ep, [r["train_loss"] for r in history], marker="o"); ax[0].set_title("Training loss")
        ax[1].plot(ep, [r["miou"] for r in history], marker="o"); ax[1].set_title("Validation mIoU")
        for x in ax:
            x.set_xlabel("epoch")
        fig.tight_layout(); fig.savefig("results/curves.png", dpi=160); plt.close(fig)
    names = list(results)
    x = np.arange(len(GROUPS))
    fig, ax = plt.subplots(figsize=(9, 3.5))
    for k, n in enumerate(names):
        ax.bar(x + (k - (len(names) - 1) / 2) * 0.27, [results[n]["iou"][g] or 0 for g in GROUPS], 0.27, label=n)
    ax.set_xticks(x, GROUPS); ax.set_ylabel("IoU (test)"); ax.legend()
    fig.tight_layout(); fig.savefig("results/iou.png", dpi=160); plt.close(fig)
    rows = []
    for i in ids[:4]:
        img, true = coco.image(i), coco.mask(i)
        truth = COLORS[np.where(true == IGNORE, 0, true)]
        row = [img, truth, COLORS[predict(ours, img)]]
        rows.append(np.hstack([cv2.resize(p, (320, 240), interpolation=cv2.INTER_NEAREST) for p in row]))
    Image.fromarray(np.vstack(rows)).save("results/examples.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="data/val2017")
    p.add_argument("--ann", default="data/annotations/instances_val2017.json")
    p.add_argument("--seg", default="checkpoints/best")
    p.add_argument("--baseline", default="facebook/mask2former-swin-tiny-coco-instance")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--layer-images", type=int, default=20)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    coco = Coco(a.images, a.ann)
    ids = split_ids(coco.ids())[2][:a.limit]
    ours = build(a.seg).to(device).eval()
    methods = {"All background": lambda im: np.zeros(im.shape[:2], np.uint8),
               "SegFormer-B1 (fine-tuned)": lambda im: predict(ours, im)}
    if a.baseline:
        methods["Mask2Former (pretrained)"] = Mask2Former(a.baseline, coco, device)
    results = {}
    for name, fn in methods.items():
        cm, t = 0, time.time()
        for i in ids:
            cm = cm + confusion(fn(coco.image(i)), coco.mask(i))
        results[name] = {**scores(cm), "seconds_per_image": round((time.time() - t) / len(ids), 3)}
        print(name, results[name], flush=True)
    history = json.load(open("results/history.json")) if os.path.exists("results/history.json") else {}
    figures(coco, ids, ours, results, history.get("epochs"))
    out = {"n_test": len(ids), "segmentation": results}
    if a.layer_images:
        from layered.pipeline import LayerPipeline, save
        del methods
        pipe = LayerPipeline(a.seg)
        psnr, count, secs = [], [], []
        for k, i in enumerate(ids[:a.layer_images]):
            t = time.time()
            r = pipe(Image.fromarray(coco.image(i)))
            secs.append(time.time() - t); psnr.append(r["psnr"]); count.append(len(r["layers"]))
            if k < 4:
                save(r, f"results/sample_{k}")
        out["layers"] = {"n_images": len(psnr), "mean_psnr_db": round(float(np.mean(psnr)), 2),
                         "mean_layers": round(float(np.mean(count)), 1),
                         "mean_seconds": round(float(np.mean(secs)), 1)}
    json.dump(out, open("results/results.json", "w"), indent=2)
    print("wrote results/results.json")


if __name__ == "__main__":
    main()
