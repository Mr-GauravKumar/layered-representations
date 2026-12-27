"""Gradio demo."""
import os, tempfile
import gradio as gr
from layered.pipeline import LayerPipeline, save

pipe = LayerPipeline(os.environ.get("SEG_DIR", "checkpoints/best"))


def run(img):
    if img is None:
        raise gr.Error("Upload an image first.")
    r = pipe(img)
    folder = tempfile.mkdtemp()
    zpath = save(r, folder)
    layers = [(l["rgba"], f"{i}: {l['name']}") for i, l in enumerate(r["layers"])]
    albedo = [(l["albedo"], l["name"]) for l in r["layers"] if "albedo" in l]
    shading = [(l["shading"], l["name"]) for l in r["layers"] if "shading" in l]
    return (layers, os.path.join(folder, "parallax.gif"), r["composite"], r["depth"],
            albedo, shading, zpath, f"{r['psnr']} dB")


with gr.Blocks(title="Layered Representations") as demo:
    gr.Markdown("# Layered Representations from a Single Image\nLayers are listed from near to far.")
    inp = gr.Image(type="pil", label="Input photo")
    btn = gr.Button("Make layers", variant="primary")
    layers = gr.Gallery(label="RGBA layers", columns=4, format="png")
    with gr.Row():
        gif = gr.Image(label="Parallax", type="filepath")
        comp = gr.Image(label="Recomposed")
        depth = gr.Image(label="Depth (bright = near)")
    albedo = gr.Gallery(label="Albedo per layer", columns=4, format="png")
    shading = gr.Gallery(label="Shading per layer", columns=4, format="png")
    with gr.Row():
        zfile = gr.File(label="Download all layers")
        psnr = gr.Textbox(label="Recomposition PSNR")
    btn.click(run, inp, [layers, gif, comp, depth, albedo, shading, zfile, psnr])

if __name__ == "__main__":
    demo.launch(share=True)
