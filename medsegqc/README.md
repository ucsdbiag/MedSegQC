# MedSegQC

`MedSegQCNet` is a MONAI 3D ResNet-18 over two channels, the z-scored image and the mask, followed by a Dice head (sigmoid) and a 12-way organ head. Inputs are the box around the mask with an 8-voxel margin, resized to 160³ (trilinear for the image, nearest for the mask). The loss is MSE on Dice plus 0.1 × cross-entropy on the organ.

## Two-stage training

Set `zoo_csv` and `out_dir` in the configs, then run both stages:

```bash
python -m medsegqc.train --config medsegqc/configs/ct_stage1.yaml
python -m medsegqc.train --config medsegqc/configs/ct_stage2.yaml
```

| | stage 1 | stage 2 |
|---|---|---|
| data | `index/synthetic.csv` | `index/error_zoo.csv` |
| initialisation | random | stage-1 `best.pth` |
| optimiser | Adam, wd 1e-5 | AdamW, wd 1e-4 |
| schedule | cosine, 100 epochs | 3 warm-up epochs + cosine, 50 epochs |
| early stopping | patience 15 | patience 12 |
| GPUs × batch | 1 × 8 | 8 × 8 |

Both stages use lr 1e-4, mixed precision and gradient clipping at 1.0, train on split `train`, and keep the checkpoint with the best validation Spearman. Training adds N(0, 0.05) noise to the image channel. Each run writes Lightning checkpoints, TensorBoard and CSV logs, and `best.pth` to `out_dir`. Use `mri_stage{1,2}.yaml` for MRI.

## Evaluation

```bash
python -m medsegqc.evaluate --zoo_csv /path/to/zoo_ct/index/error_zoo.csv \
    --weights checkpoints/medsegqc_ct.pth --out_dir eval_ct
```

This scores every test mask and writes `predictions.csv` and `metrics.json`: Pearson, Spearman, MAE, MSE, RMSE and AUROC at Dice 0.7, 0.8 and 0.9, overall and per organ, plus organ accuracy. Targets are the `dice_true` values in the index.

## Inference

```bash
python -m medsegqc.infer --image mri.nii.gz --mask labels.nii.gz --modality mri
```

Each label in the mask is scored as its own organ; `--label 1 3` restricts this to some labels.

`--weights` overrides the default `checkpoints/medsegqc_<modality>.pth`.
