# Benchmark split list

`benchmark_splits.csv` is the exact image-level split used for every experiment in
the paper. It is the output of `01_clean_benchmark/build_benchmark.py` and has
14,565 rows, one per image (column meanings in
[`docs/OUTPUT_FORMATS.md`](../docs/OUTPUT_FORMATS.md)).

| class | train | val | test |
|---|---|---|---|
| authentic | 4,450 | 954 | 954 |
| AI-generated | 4,450 | 954 | 954 |
| spliced | 1,293 | 278 | 278 |

13,572 lineage groups (`group_id`); every group lies in one split only.

## DEFACTO-vs-COCO split

`defacto_coco_splits.csv` is the split of the external audit in
[`10_defacto_audit`](../10_defacto_audit): 9,000 images (4,500 per class), with the
COCO ids linked to each image, its group and its split.

## Checksums

```
MD5     35f847c34f4da3d417c1f10fd866c9b4  benchmark_splits.csv
SHA-256 see SHA256SUMS.txt
```

Check your copy, or the file your own step 01 run writes, with

```bash
md5sum -c MD5SUMS.txt
```

The `md5` column holds the MD5 of each image file, so you can also confirm that
your copy of the source datasets is byte-identical to ours.

`path` is the location of the image inside the Kaggle input folder
(`/kaggle/input/...`); `rel_path` is the path inside the source dataset.
