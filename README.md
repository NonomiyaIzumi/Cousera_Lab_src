# Coursera Lab Notebooks

Lab notebooks and exercises from DPL302m / deep learning specialization courses (MOOC1–MOOC5).

## Large files

A few pretrained model weights, datasets, and sample media exceed GitHub's 100MB file limit and are
hosted separately on Hugging Face instead:

**https://huggingface.co/datasets/NonomiyaIzumi/lab-assets**

| Path in this repo | File | Size |
|---|---|---|
| `MOOC4/W2A1/resnet50.h5` | ResNet50 weights | 271MB |
| `MOOC4/W2A1/models/` | ResNet50 checkpoint (data + index) | 270MB |
| `MOOC4/W3A1/model_data/` | YOLO model data (weights + variables) | 195MB |
| `MOOC4/W4A1/keras-facenet-h5/` | FaceNet weights (h5) | 88MB |
| `MOOC4/W4A1/keras-facenet_tf23/` | FaceNet weights (SavedModel) | 88MB |
| `MOOC4/W4A2/pretrained-model/` | VGG19 weights (.mat + .h5) | 409MB |
| `MOOC5/W2A1/data/glove.6B.50d.txt` | GloVe word embeddings | 164MB |
| `MOOC5/W2A2/data/glove.6B.50d.txt` | GloVe word embeddings | 164MB |
| `MOOC5/W3A2/XY_dev/X_dev.npy` | Dev set array | 107MB |
| `MOOC5/W3A2/XY_train/X.npy` | Train set array | 136MB |
| `MOOC4/W3A1/nb_images/pred_video.mp4` | Sample video | 86MB |
| `MOOC4/W3A1/nb_images/road_video.mp4` | Sample video | 82MB |
| `MOOC5/W1A3/data/training_example.wav` | Sample audio | 79MB |

### Downloading

Download everything and place it back into this repo's folder structure:

```bash
pip install -U huggingface_hub
hf download NonomiyaIzumi/lab-assets --repo-type dataset --local-dir .
```

Or download a single file/folder:

```bash
hf download NonomiyaIzumi/lab-assets MOOC4/W4A2/pretrained-model --repo-type dataset --local-dir .
```
