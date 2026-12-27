"""Fine-tune SegFormer to group pixels into 6 semantic classes."""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from layered import IGNORE
from layered.data import Coco, GroupDataset, split_ids
from layered.model import build, confusion, predict, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="data/val2017")
    p.add_argument("--ann", default="data/annotations/instances_val2017.json")
    p.add_argument("--model", default="nvidia/mit-b1")
    p.add_argument("--out", default="checkpoints/best")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    coco = Coco(a.images, a.ann)
    train_ids, val_ids, _ = split_ids(coco.ids())
    loader = DataLoader(GroupDataset(coco, train_ids, a.size), batch_size=a.batch, shuffle=True,
                        num_workers=a.workers, drop_last=True, pin_memory=device == "cuda")
    model = build(a.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total) ** 0.9)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    os.makedirs("results", exist_ok=True)
    history, best = [], -1.0
    for epoch in range(1, a.epochs + 1):
        model.train(); t = time.time(); losses = []
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(pixel_values=x).logits
                logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                loss = F.cross_entropy(logits, y, ignore_index=IGNORE)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {loss.item():.3f}", flush=True)
        model.eval()
        cm = sum(confusion(predict(model, coco.image(i), a.size), coco.mask(i)) for i in val_ids)
        row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
               "minutes": round((time.time() - t) / 60, 1), **scores(cm)}
        history.append(row)
        print(f"== epoch {epoch}: loss {row['train_loss']} val mIoU {row['miou']} ({row['minutes']} min)", flush=True)
        if row["miou"] > best:
            best = row["miou"]; model.save_pretrained(a.out)
        json.dump({"config": vars(a), "n_train": len(train_ids), "n_val": len(val_ids), "epochs": history},
                  open("results/history.json", "w"), indent=2)


if __name__ == "__main__":
    main()
