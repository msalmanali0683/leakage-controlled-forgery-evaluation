# Datasets

All data is read from public Kaggle datasets. Nothing is redistributed here.
Add the datasets to a kernel through `dataset_sources` in its
`kernel-metadata.json` (already filled in for every step). Each script finds
its folders by walking `/kaggle/input`, so the exact mount path does not matter.

| Role | Kaggle dataset | Folder used | Used in |
|---|---|---|---|
| Authentic and spliced images | [`divg07/casia-20-image-tampering-detection-dataset`](https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-detection-dataset) (official CASIA v2.0) | `CASIA2/Au`, `CASIA2/Tp` (only `Tp_D*`) | 00, 01, 03, 05, 06, 07, 08 |
| AI-generated images | [`tristanzhang32/ai-generated-images-vs-real-images`](https://www.kaggle.com/datasets/tristanzhang32/ai-generated-images-vs-real-images) | `train/fake` | 01, 03, 05, 06, 07, 08 |
| Second forgery dataset | [`saikotahmed/imd2020`](https://www.kaggle.com/datasets/saikotahmed/imd2020) (IMD2020) | `IMD2020/Authentic` (414 originals), `IMD2020/img` (manipulated) | 04, 05, 06, 07, 08 |
| Derived CASIA archive (audit only) | kernel output [`harishsinghbhadauria/casia`](https://www.kaggle.com/code/harishsinghbhadauria/casia) | `CASIA2/Au`, `CASIA2/Tp` | 00 |

## Why only `Tp_D` splices

CASIA v2.0 `Tp` contains `Tp_D_*` (splicing between two different images) and
`Tp_S_*` (copy-move inside one image). The benchmark uses the splicing class
only. Each `Tp_D` file name carries the IDs of the host and donor images (for
example `ani00057`), which step 01 uses to remove authentic images that also
appear inside a splice.

## What the benchmark contains (step 01 output)

| split | authentic | AI-generated | spliced |
|---|---|---|---|
| train | 4,450 | 4,450 | 1,293 |
| val | 954 | 954 | 278 |
| test | 954 | 954 | 278 |

The classes differ in file format and size, which is exactly what steps 02
and 06 measure:

| class (test split) | formats | median size |
|---|---|---|
| authentic | 951 JPEG, 3 BMP | 384 x 256 |
| spliced | 170 JPEG, 108 TIFF | 384 x 256 |
| AI-generated | 637 JPEG, 317 PNG | 1024 x 1024 |

## IMD2020 sample (step 04 output)

All 414 authentic images and one manipulated image for each of 414 randomly
chosen image IDs (seed 42). Images within pHash Hamming distance 10 of any
benchmark image are dropped (4 in our run), which leaves 412 + 412. Later steps
reuse this exact list (`imd2020_sample.csv`).

## Licences

Check each dataset page for its terms before use. CASIA v2.0 and IMD2020 are
released for research use. This repository contains code only.
