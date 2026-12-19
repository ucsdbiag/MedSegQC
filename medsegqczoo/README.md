# MedSegQCZoo

The training corpus of MedSegQC: organ masks of known Dice, each stored as a 160³ crop. It has two parts, built from TotalSegmentator CT (v2.0.1) and TotalSegmentator MRI (v2.0.0):

- **synthetic**: ground-truth masks corrupted by erosion, dilation, shifts, holes, islands, cuts and boundary noise, at 12 strengths. Used for stage 1.
- **harvested**: predictions of real segmenters saved at many points during their training. Used for stage 2.

## Data layout

Download the datasets from Zenodo and keep their layout:

```text
Totalsegmentator_dataset_v201/meta.csv
Totalsegmentator_dataset_v201/s0000/ct.nii.gz
Totalsegmentator_dataset_v201/s0000/segmentations/liver.nii.gz
TotalsegmentatorMRI_dataset_v200/s0000/mri.nii.gz
```

Splits come from `meta.csv`. The MRI release has no validation split, so 15% of its training subjects (seed 42) are used for validation. The first run writes `organ_presence.json` into the dataset folder.

## Output format

Both parts write the same format, which `medsegqc` reads:

```text
<out_dir>/h5/<source>/<split>/.../shard_00000.h5   pred_160: (N, 160, 160, 160) uint8
<out_dir>/index/synthetic.csv                       one row per synthetic mask
<out_dir>/index/error_zoo.csv                       one row per harvested mask
```

Each CSV row holds `split, subject_id, organ, organ_idx, source_architecture, checkpoint_epoch, dice_true` and the paths of the mask (`pred_h5_path`, `pred_h5_index`), the image and the ground truth.

## 1. Synthetic masks

```bash
python -m medsegqczoo.synthetic --modality ct \
    --dataset_root /path/to/Totalsegmentator_dataset_v201 \
    --out_dir /path/to/zoo_ct --num_masks 10000 --workers 16
```

`--num_masks` sets the number of training masks. Fewer than the number of (subject, organ) pairs gives a random subset; more gives extra corruptions of the same pairs with new seeds. Validation gets one mask per pair. Each mask is seeded from its position in the list, so the output is deterministic.

The paper's stage-1 data (5,844 CT and 1,430 MRI masks) is regenerated exactly with

```bash
python -m medsegqczoo.synthetic --modality ct --dataset_root ... --out_dir /path/to/zoo_ct \
    --rows medsegqczoo/manifests/ct_synthetic.csv
```

## 2. Train the segmenters

Edit the paths in `configs/{ct,mri}/*.yaml`, then train each segmenter:

```bash
python -m medsegqczoo.segmenters.train --config medsegqczoo/configs/ct/swinunetr.yaml
python -m medsegqczoo.segmenters.train --config medsegqczoo/configs/ct/resnet_unet.yaml
python -m medsegqczoo.segmenters.train --config medsegqczoo/configs/ct/nnunet.yaml
```

MRI also has `configs/mri/unet.yaml`. Each MONAI model saves `checkpoint_epochNNNN.ckpt` at the epochs in `training.checkpoint_epochs`, plus `best_model.ckpt`. For nnU-Net the same command converts the dataset, plans, preprocesses and trains with `nnUNetTrainerFreqSave`, which keeps `checkpoint_epochNNNN.pth` at the epochs in `MEDSEGQC_NNUNET_CKPT_EPOCHS` (default `10,20,50,80,100,120,160,200`).

## 3. Harvest their predictions

```bash
python -m medsegqczoo.harvest --config medsegqczoo/configs/ct/harvest.yaml
```

Every checkpoint segments every subject of the train, val and test splits. Each organ with a non-empty ground truth is cropped to 160³ and its Dice against the ground truth is stored. The work runs in `world_size` processes over `num_gpus` GPUs. An interrupted run resumes when restarted with the same `world_size`. `--architectures`, `--subjects` and `--max_subjects_per_split` restrict a run.
