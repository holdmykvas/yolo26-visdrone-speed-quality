# Speed vs. quality of YOLO26 object detection on drone images (VisDrone)

Project for the *Deep Learning with Python* course (PJATK, AI specialization).

**Goal:** analyse the trade-off between detection quality and inference time, and choose
one configuration suitable for a real-time system and one that gives the highest quality.

## Setup

| | |
|---|---|
| Detector | pretrained **YOLO26** (Ultralytics, COCO weights), no fine-tuning |
| Dataset | **VisDrone2019-DET** validation split: 548 drone images, ~37k annotated objects |
| Hardware | Google Colab, **NVIDIA Tesla T4** |
| Settings tested | model variant (`n`, `s`, `m`) × input size (640, 1280) × confidence threshold (0.05, 0.1, 0.25, 0.5) |

## Method

1. **Ground truth:** VisDrone boxes converted from `x, y, w, h` to `x1, y1, x2, y2`;
   VisDrone classes mapped to COCO (pedestrian/people → person, van → car, motor → motorcycle, …).
   Ignored regions and classes without a COCO equivalent (tricycles, "others") are excluded.
2. **Inference:** each model/size runs once on all images at a low confidence floor (0.05);
   higher thresholds are applied afterwards. Latency is measured **end-to-end** per image
   (read, preprocess, forward pass, postprocess) after warm-up runs. FPS = 1 / mean latency.
3. **Matching:** greedy matching in confidence order — a detection is a true positive if the
   class matches, **IoU ≥ 0.5**, and the object was not already matched.
4. **Metrics:** precision, recall and F1, summed over all images (micro-averaged).
5. **Error analysis:** TP / FP / FN visualised on images; recall split by object size
   (COCO buckets: small < 32 px, medium 32–96 px, large > 96 px).

## Results

| Pick | Configuration | Conf. | Precision | Recall | F1 | FPS |
|---|---|---|---|---|---|---|
| **Real-time** (≥ 30 FPS) | [model @ size] | [X] | [X] | [X] | [X] | [X] |
| **Highest quality** | [model @ size] | [X] | [X] | [X] | [X] | [X] |

![Quality vs speed](results/tradeoff.png)

Full table: [`results/results.csv`](results/results.csv)

## Key findings

- **Input resolution is the strongest lever for quality**: 1280 px clearly beats 640 px,
  mainly through higher recall on small objects — at a cost in speed.
- **Bigger models help, with diminishing returns.** On a T4 GPU the smallest models are
  limited by fixed overhead, so `n` is barely faster than `s`.
- **The confidence threshold only trades precision for recall**; it cannot recover objects
  the model never detects.
- **Most missed objects are small**: recall rises steeply from small to large objects.
- **Many false positives are not real mistakes**: class-definition mismatches between COCO and
  VisDrone (e.g. e-scooters labelled "motor" but predicted as bicycle, vans predicted as truck)
  and objects that are not annotated.

## Limitations

- Zero-shot transfer from COCO; no fine-tuning on VisDrone.
- Detections inside VisDrone's ignored regions count as false positives, so precision is a lower bound.
- Timings come from one GPU and vary by about ±1–2 ms between runs.
- The threshold and configurations are chosen on the same data the results are reported on.

## How to run

Open `visdrone_yolo26_tradeoff.ipynb` in Google Colab, select a **T4 GPU** runtime and run all cells.
The notebook downloads the dataset and model weights itself (the dataset is not stored in this repo).

## Repository structure

```
├── README.md
├── visdrone_yolo26_tradeoff.ipynb   # the full experiment
└── results/
    ├── results.csv                   # all 24 configurations
    └── tradeoff.png                  # quality vs speed plot
```

## Credits

- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- [VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset) (AISKYEYE team, Tianjin University)
