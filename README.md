# 🌿 Plant Disease Detector

[![tests](https://github.com/SUBHAM09713/plant-disease-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/plant-disease-detector/actions/workflows/tests.yml)

> **Highlights**
> - CNN (EfficientNet-B0, transfer learning) that recognises **38 diseases across 14 crops** from one leaf photo
> - **Grad-CAM** heatmaps show which part of the leaf the model used, to check it looks at the disease, not the background
> - Leak-free data split (same leaf never in train and test), two-phase fine-tuning, mixed precision, macro-F1 for imbalanced classes
>
> **Tech:** Python · PyTorch · torchvision · Hugging Face Datasets · Streamlit · pytest

A deep learning model that identifies **38 plant diseases (and healthy leaves) across 14 crops** from a single leaf photo, and shows a **Grad-CAM heatmap** of where it looked. Includes a Streamlit app: upload a photo, get the diagnosis.

Built with PyTorch (transfer learning on EfficientNet-B0) and the [PlantVillage dataset](https://huggingface.co/datasets/mohanty/PlantVillage) (Mohanty et al., 2016), ~54k images.

<!-- After training, add: ![Grad-CAM examples](assets/gradcam.png) -->

## Why it matters

Crop diseases can wipe out a big share of a farmer's harvest, and expert diagnosis isn't always available. A phone photo + a model like this could give a first opinion in seconds.

## Approach

| Step | What I did | Why |
|---|---|---|
| **Data split** | Used the dataset's official 80/20 split, which keeps all photos of the same leaf on one side | Random splits put near-identical photos in train *and* test, inflating the score |
| **Validation** | 10% of train, stratified by class | Pick the best epoch without touching the test set |
| **Augmentation** | Random crops, flips, rotation, colour jitter | Helps the model cope with different angles and lighting |
| **Transfer learning** | EfficientNet-B0 pre-trained on ImageNet, new 38-class head | Strong results with little training time |
| **Two-phase training** | 2 epochs head only (backbone frozen), then 4 epochs full fine-tuning at 10× lower LR | Avoids wrecking the pre-trained features early on |
| **Tricks** | AdamW, cosine LR schedule, label smoothing, mixed precision (AMP) | Standard, stable recipe |
| **Explainability** | Grad-CAM on the last convolutional block | Check the model looks at the lesions, not the background |
| **Metrics** | Accuracy **and macro F1** + confusion matrix | Classes are imbalanced (some 5k images, some ~300) |

## Results

Trained on an RTX 3050 laptop GPU in about 15 minutes (2 epochs head-only + 4 epochs fine-tuning, batch 32). All numbers are on the official **test split: 10,709 images the model never saw**, including no other photo of the same leaf (`models/metrics.json`).

| Model | Test accuracy | Macro F1 |
|---|---|---|
| EfficientNet-B0 | **99.42%** | **0.9919** |

![Training curves](assets/training_curves.png)

**Where it is weakest** (lowest per-class F1):

| Class | F1 |
|---|---|
| Corn (maize) - Cercospora leaf spot / Gray leaf spot | 0.939 |
| Tomato - Early blight | 0.952 |
| Corn (maize) - Northern Leaf Blight | 0.966 |
| Potato - healthy | 0.968 |
| Tomato - Target Spot | 0.969 |

**Most-confused pairs** (true → predicted, count): Tomato early blight → target spot (10), Tomato early blight → late blight (8), Corn gray leaf spot → northern leaf blight (7) and the reverse (6). These are diseases whose leaf spots genuinely look alike, so the errors are the understandable ones.

![Confusion matrix](assets/confusion_matrix.png)

**Read this number with care.** PlantVillage photos are taken one leaf at a time on a plain background in a lab. A model that scores 99% here will do noticeably worse on a phone photo taken in a field, with soil, shadows and several leaves in frame. Testing on field images (for example PlantDoc) is the obvious next step, and the Grad-CAM view in the app is there to check whether the model looks at the leaf or at the background.

## Train it (Google Colab, free GPU)

1. Open [`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb) in Colab: on the file page, click **Open in Colab**, or upload it at colab.research.google.com.
2. `Runtime` → `Change runtime type` → **T4 GPU**.
3. Run all cells. Full training takes about 30–45 minutes.
4. The last cell downloads `plant_disease_model.pt`.

Or from a terminal with a GPU:
```bash
python -m src.train                    # EfficientNet-B0
python -m src.train --arch resnet18    # compare another network
python -m src.train --subset 3000 --epochs-head 1 --epochs-finetune 1   # quick test
```

## Run the app

```bash
git clone https://github.com/SUBHAM09713/plant-disease-detector.git
cd plant-disease-detector
python -m pip install -r requirements.txt
# put plant_disease_model.pt (from Colab) into models/
streamlit run app.py
```

Predict from the command line: `python -m src.predict leaf.jpg`

## Project structure

```
├── app.py                          # Streamlit app with Grad-CAM
├── notebooks/train_on_colab.ipynb  # data exploration + training + results on Colab
├── src/
│   ├── data.py      # load PlantVillage, transforms, DataLoaders
│   ├── model.py     # EfficientNet / MobileNet / ResNet with a new head
│   ├── train.py     # two-phase training, evaluation, plots
│   ├── gradcam.py   # Grad-CAM heatmaps
│   └── predict.py   # load model, top-3 predictions
└── tests/           # pytest checks on tiny fake data (no GPU needed)
```

## Limitations

- **Lab photos:** PlantVillage images show one leaf on a plain background. Real field photos (several leaves, soil, shadows) are much harder, and accuracy will drop there. Datasets like PlantDoc or PlantWild test this.
- Only the 14 crops and 38 conditions in the dataset. Anything else gets forced into one of them.
- A first opinion, not a replacement for an agriculture expert.

## Next steps

- [ ] Test on field photos (PlantDoc) to measure the lab-to-field gap
- [ ] Compare EfficientNet-B0 vs ResNet18 vs MobileNetV3 (accuracy vs size vs speed)
- [ ] Export to ONNX / TFLite for a phone app
- [ ] Deploy on Hugging Face Spaces

## Author

**Subham**, B.Tech CSE (AI & ML), KL University, Vijayawada · [GitHub](https://github.com/SUBHAM09713)
