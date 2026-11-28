# Solar Filament Segmentation

Deep learning pipelines for detecting and segmenting **solar filaments** in H-alpha full-disk images, built on the [MAGFiLO](https://doi.org/10.1038/s41597-024-03876-y) dataset. Filaments are long, thin, dark structures of cool plasma suspended in the solar atmosphere, which makes them a hard target for standard detectors: they are elongated, often curved, vary a lot in size, and are labelled differently by different annotators.

This repository contains the code for a two-stage approach (detect, then segment) along with alternative baselines, developed for the Kaggle *filament-segmentation-2026* competition. <!-- TODO: add the competition link -->

---

## Dataset

[MAGFiLO](https://doi.org/10.7910/DVN/J6JNVK) (Manually Annotated GONG Filaments in H-alpha Observations) contains 10,244 annotated filaments across 1,593 observations from the Global Oscillation Network Group (GONG), spanning 2011 to 2022. Each annotation includes the filament's segmentation mask, minimum bounding box, spine and magnetic field chirality. Annotations went through a double-blind review process.

Download the data from Harvard Dataverse or the competition page and place it under `data/` (see [Setup](#setup)). <!-- TODO: confirm the expected directory layout -->

## Approach

<!-- TODO: trim this section to what is actually implemented in src/ -->

**Two-stage pipeline (main approach)**

1. **Detection:** a YOLO model proposes bounding boxes around candidate filaments on the full-disk image.
2. **Segmentation:** a UNet-style model (`CropUNet`) segments the filament inside each cropped box. Training uses a crop dataset with asymmetric bounding-box jitter and elastic deformation, so the segmenter is robust to imperfect detector boxes.

**Baselines and variants**

- **Mask R-CNN** (`maskrcnn_resnet50_fpn_v2`) with full-image, bounding-box, resized-box and patch-based dataset variants.
- **YOLO variants**, trained after converting COCO-format annotations to YOLO format.

**Known challenge:** axis-aligned boxes fit thin, diagonal filaments poorly, which depresses box-level mAP. Oriented bounding boxes (YOLO OBB) are a candidate fix.

**Evaluation**

- Instance-level metrics using Hungarian matching between predicted and ground-truth masks
- COCO-style mAP
- Utilities for blending masks from multiple annotators, making masks disjoint, and merging duplicate predictions

## Repository Structure

```
Solar-Filament-Segmentation/
├── src/          # Datasets, models, training and evaluation code
├── LICENSE       # MIT
└── README.md
```

<!-- TODO: expand with the real contents of src/, e.g. datasets/, models/, train.py, evaluate.py -->

## Setup

```bash
git clone https://github.com/Raghav2608/Solar-Filament-Segmentation.git
cd Solar-Filament-Segmentation
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

<!-- TODO: add requirements.txt (likely torch, torchvision, ultralytics, numpy, opencv-python, matplotlib, pycocotools) and confirm the Python version -->

## Usage

<!-- TODO: replace with the real commands -->

```bash
# Train the detector
python src/train_yolo.py --data data/ --epochs 100

# Train the crop segmentation model
python src/train_cropunet.py --data data/ --epochs 100

# Evaluate the full pipeline
python src/evaluate.py --weights path/to/weights
```

## Results

<!-- TODO: fill in once final numbers are available -->

| Method                   | mAP50 | Instance Dice / IoU |
| ------------------------ | ----- | ------------------- |
| Mask R-CNN               |       |                     |
| YOLO + CropUNet          |       |                     |
| YOLO OBB + CropUNet      |       |                     |

## Citation

If you use the dataset, please cite:

> Ahmadzadeh, A., Adhyapak, R., Chaurasiya, K., et al. (2024). *A dataset of manually annotated filaments from H-alpha observations.* Scientific Data, 11, 1–15. https://doi.org/10.1038/s41597-024-03876-y

## License

Released under the [MIT License](LICENSE).
