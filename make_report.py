"""Build report.docx and slides.pptx from the measured results."""
import glob, json, os
from docx import Document
from docx.shared import Inches
from PIL import Image
from pptx import Presentation
from pptx.util import Inches as In, Pt
from layered import GROUPS

AUTHOR = "Gaurav Kumar (21F2000615), IIT Madras"
TITLE = "Layered Representations from a Single Image"

res = json.load(open("results/results.json"))
hist = json.load(open("results/history.json"))
seg = res["segmentation"]
OURS, BASE = "SegFormer-B1 (fine-tuned)", "Mask2Former (pretrained)"
cfg = hist["config"]

PROBLEM = ("Given one RGB image, produce a stack of re-composable RGBA layers that are grouped by meaning "
           "(person, animal, vehicle, furniture, object, background), ordered from near to far, and, as a "
           "stretch goal, split into albedo and shading. Such layers help editing, parallax animation and relighting.")
METHOD = [
    ("Semantic grouping (trained)", f"SegFormer with an {cfg['model']} encoder, fine-tuned for 6 classes."),
    ("Instances", "Connected components of each foreground class; very small regions stay in the background."),
    ("Depth order", "Depth Anything V2 (pretrained, relative depth); layers sorted by median depth."),
    ("Background completion", "LaMa (pretrained) fills the area hidden behind foreground objects."),
    ("Background planes", "The completed background is split at its median depth into near and far planes."),
    ("Intrinsic split", "Marigold IID Lighting (pretrained) gives albedo and shading for each layer."),
]
DATA = (f"COCO val2017 images with instance annotations. COCO supercategories are mapped to the 6 groups and crowd "
        f"regions are ignored. Fixed disjoint split with seed 42: {hist['n_train']} train, {hist['n_val']} validation, "
        f"{res['n_test']} test images.")
TRAIN = (f"{cfg['epochs']} epochs, batch size {cfg['batch']}, {cfg['size']}x{cfg['size']} random crops with scaling, "
         f"flipping and brightness/contrast jitter, AdamW (learning rate {cfg['lr']}) with polynomial decay, "
         "cross-entropy loss, mixed precision. The checkpoint with the best validation mIoU is kept.")


def compare():
    text = (f"On the test split the fine-tuned model reaches mIoU {seg[OURS]['miou']:.3f} and pixel accuracy "
            f"{seg[OURS]['pixel_acc']:.3f}; predicting only background gives mIoU {seg['All background']['miou']:.3f}.")
    if BASE in seg:
        diff = seg[OURS]["miou"] - seg[BASE]["miou"]
        text += (f" The pretrained Mask2Former baseline, trained on the much larger COCO train set, reaches "
                 f"{seg[BASE]['miou']:.3f}, so the fine-tuned model is {abs(diff):.3f} "
                 f"{'higher' if diff >= 0 else 'lower'} in mIoU. It takes {seg[OURS]['seconds_per_image']} s per image "
                 f"against {seg[BASE]['seconds_per_image']} s.")
    ious = {g: v for g, v in seg[OURS]["iou"].items() if v is not None and g != "background"}
    text += f" The strongest foreground class is {max(ious, key=ious.get)} and the weakest is {min(ious, key=ious.get)}."
    if "layers" in res:
        l = res["layers"]
        text += (f" Across {l['n_images']} test images the pipeline produced {l['mean_layers']} layers on average, "
                 f"recomposed the input with {l['mean_psnr_db']} dB PSNR and took {l['mean_seconds']} s per image. "
                 "PSNR measures only how faithfully the stack rebuilds the input, not whether the layers are correct.")
    return text


LIMITS = [
    "Touching objects of the same class can merge into one layer.",
    "Only the background is completed; hidden parts of objects behind other objects are not reconstructed.",
    "Depth is relative and each object gets a single depth, so interlocking objects can be misordered.",
    "Depth, inpainting and intrinsic outputs have no ground truth here and are judged only visually.",
    "Training used a small dataset and few epochs.",
]
FUTURE = ["Train on the full COCO train set.", "Use instance-level masks and amodal completion.",
          "Add alpha matting for hair and other fine edges."]
REFS = [
    "Lin et al., Microsoft COCO: Common Objects in Context, ECCV 2014.",
    "Xie et al., SegFormer, NeurIPS 2021.",
    "Cheng et al., Masked-attention Mask Transformer (Mask2Former), CVPR 2022.",
    "Yang et al., Depth Anything V2, NeurIPS 2024.",
    "Suvorov et al., Resolution-robust Large Mask Inpainting (LaMa), WACV 2022.",
    "Ke et al., Repurposing Diffusion-Based Image Generators (Marigold), CVPR 2024.",
]
TABLE = [["Method", "mIoU", "Pixel acc."] + GROUPS]
for name, r in seg.items():
    TABLE.append([name, f"{r['miou']:.3f}", f"{r['pixel_acc']:.3f}"] +
                 ["-" if r["iou"][g] is None else f"{r['iou'][g]:.3f}" for g in GROUPS])
samples = [f for f in sorted(glob.glob("results/sample_*")) if os.path.isdir(f)]

# ---- report
d = Document()
d.add_heading(TITLE, 0); d.add_paragraph(AUTHOR + " | Deep Learning for Computer Vision project")
d.add_heading("1. Problem and motivation", 1); d.add_paragraph(PROBLEM)
d.add_heading("2. Method", 1)
for k, v in METHOD:
    par = d.add_paragraph(style="List Bullet"); par.add_run(k + ": ").bold = True; par.add_run(v)
d.add_heading("3. Data", 1); d.add_paragraph(DATA)
d.add_heading("4. Training", 1); d.add_paragraph(TRAIN)
if os.path.exists("results/curves.png"):
    d.add_picture("results/curves.png", width=Inches(6))
d.add_heading("5. Results", 1); d.add_paragraph(compare())
for cols in ([0, 1, 2], [0, 3, 4, 5, 6, 7, 8]):
    t = d.add_table(rows=len(TABLE), cols=len(cols), style="Light Grid Accent 1")
    for i, row in enumerate(TABLE):
        for j, c in enumerate(cols):
            t.cell(i, j).text = row[c]
    d.add_paragraph()
d.add_picture("results/iou.png", width=Inches(6))
d.add_paragraph("Examples: input, ground truth, fine-tuned prediction.")
d.add_picture("results/examples.png", width=Inches(6))
for folder in samples:
    d.add_paragraph("Layer stack, near to far:")
    run = d.add_paragraph().add_run()
    for f in sorted(glob.glob(folder + "/[0-9]*.png")):
        if not f.endswith(("_albedo.png", "_shading.png")):
            run.add_picture(f, width=Inches(1.4))
d.add_heading("6. Limitations", 1)
for x in LIMITS:
    d.add_paragraph(x, style="List Bullet")
d.add_heading("7. Future work", 1)
for x in FUTURE:
    d.add_paragraph(x, style="List Bullet")
d.add_heading("References", 1)
for x in REFS:
    d.add_paragraph(x, style="List Number")
d.save("report.docx")

# ---- slides
prs = Presentation()
prs.slide_width, prs.slide_height = In(13.333), In(7.5)


def slide(title, bullets=(), picture=None, table=None):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    if bullets:
        tf = s.shapes.add_textbox(In(0.8), In(1.7), In(11.7), In(5.2)).text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            par.text = "• " + b; par.font.size = Pt(20); par.space_after = Pt(12)
    if picture:
        w, h = Image.open(picture).size
        scale = min(11.7 / w, 5.3 / h)
        s.shapes.add_picture(picture, In((13.333 - w * scale) / 2), In(1.7), In(w * scale), In(h * scale))
    if table:
        t = s.shapes.add_table(len(table), len(table[0]), In(0.5), In(2), In(12.3), In(2)).table
        for i, row in enumerate(table):
            for j, v in enumerate(row):
                t.cell(i, j).text = v
                t.cell(i, j).text_frame.paragraphs[0].font.size = Pt(13)


slide(TITLE, [AUTHOR, "Deep Learning for Computer Vision project"])
slide("Problem", [PROBLEM])
slide("Pipeline", [f"{k}: {v}" for k, v in METHOD])
slide("Data and training", [DATA, TRAIN])
if os.path.exists("results/curves.png"):
    slide("Training curves", picture="results/curves.png")
slide("Test results", table=TABLE)
slide("IoU per class", picture="results/iou.png")
slide("Input, ground truth, prediction", picture="results/examples.png")
for folder in samples[:2]:
    slide("Parallax sample (animates in slideshow)", picture=folder + "/parallax.gif")
slide("Limitations", LIMITS)
slide("Future work", FUTURE)
prs.save("slides.pptx")
print("wrote report.docx and slides.pptx")
