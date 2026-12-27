# Layered Representations from a Single Image

One RGB photo in; a near-to-far stack of RGBA layers out, grouped as person, animal, vehicle, furniture,
object and background, with albedo and shading per layer.

| Step | Model | Trained here? |
|---|---|---|
| Semantic grouping | SegFormer-B1 | Yes, fine-tuned on COCO |
| Depth order | Depth Anything V2 Small | No |
| Background completion | LaMa | No |
| Albedo and shading | Marigold IID Lighting | No |

## Run on Google Colab (T4 GPU)
Open `notebooks/colab_run.ipynb` and run the cells in order.

## Run locally
```bash
pip install -r requirements.txt
mkdir -p data && cd data
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q val2017.zip && unzip -q annotations_trainval2017.zip && cd ..
python train.py          # fine-tune
python evaluate.py       # metrics and figures in results/
python make_report.py    # report.docx and slides.pptx
python app.py            # Gradio demo
python infer.py photo.jpg --out outputs/photo
```
