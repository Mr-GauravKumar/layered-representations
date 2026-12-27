"""Command line: python infer.py photo.jpg --out outputs/photo"""
import argparse
from PIL import Image
from layered.pipeline import LayerPipeline, save

p = argparse.ArgumentParser()
p.add_argument("image")
p.add_argument("--out", default="outputs/result")
p.add_argument("--seg", default="checkpoints/best")
p.add_argument("--no-intrinsic", action="store_true")
a = p.parse_args()
result = LayerPipeline(a.seg, intrinsic=not a.no_intrinsic)(Image.open(a.image))
print("saved", save(result, a.out), "| recomposition PSNR", result["psnr"], "dB")
