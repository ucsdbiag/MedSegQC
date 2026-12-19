<div align="center">

# MedSegQC: A Data-driven Approach for Quality Control of 3D Medical Image Segmentation

### **Under Review at MIDL 2027**

[Soumitri Chattopadhyay](https://soumitri2001.github.io) · [Basar Demir](https://basardemir.com) · [Yinzhu Jin](https://yinzhu-jin.github.io/) · [Marc Niethammer](https://scholar.google.com/citations?hl=en&user=KqtBi6MAAAAJ&view_op=list_works&sortby=pubdate)

[UCSD Biomedical Image Analysis Group](https://cseweb.ucsd.edu/~mniethammer/)

</div>

**TL;DR:** Reference-free quality control for 3D abdominal and pelvic segmentations: a lightweight 3D network, trained on a diverse corpus of segmenter-harnessed masks, predicts Dice score for an image and mask pair.

![Qualitative results](assets/qualitative.png)

## Repository Structure

```text
MedSegQC/
├── medsegqczoo/   build the training corpus (synthetic and model-driven masks)
├── medsegqc/      MedSegQCNet: two-stage training, evaluation, inference
├── checkpoints/   CT and MRI weights
├── demo/          quickstart notebook, two BTCV CT and two CHAOS MRI scans
└── tests/
```

## Installation

```bash
git clone https://github.com/ucsdbiag/MedSegQC.git && cd MedSegQC
conda create -n medsegqc python=3.10 -y && conda activate medsegqc
pip install -r requirements.txt    # install PyTorch for your CUDA version first
for m in ct mri; do                 # QC weights from the v1.0.0 release
  curl -L -o checkpoints/medsegqc_$m.pth https://github.com/ucsdbiag/MedSegQC/releases/download/v1.0.0/medsegqc_$m.pth
done
```

Run every command from the repository root.

## Score a segmentation

```bash
python -m medsegqc.infer --image ct.nii.gz --mask labels.nii.gz --modality ct
```

Each organ is scored separately: a label map gives one predicted Dice per label (`--label` picks some).

```python
from medsegqc.infer import load_model, load_pair, predict

net = load_model("ct", device="cuda")
image, mask = load_pair("ct.nii.gz", "labels.nii.gz", "ct")
predict(net, image, mask == 1)    # one organ at a time
```

See `demo/quickstart.ipynb` for a worked example.

## Build MedSegQCZoo

The corpus is not distributed; these commands rebuild it from TotalSegmentator CT and MRI. Details in [`medsegqczoo/README.md`](medsegqczoo/README.md).

```bash
python -m medsegqczoo.synthetic --modality ct --dataset_root /path/to/Totalsegmentator_dataset_v201 \
    --out_dir /path/to/zoo_ct --num_masks 10000
python -m medsegqczoo.segmenters.train --config medsegqczoo/configs/ct/swinunetr.yaml   # and the other segmenters
python -m medsegqczoo.harvest --config medsegqczoo/configs/ct/harvest.yaml
```

![MedSegQCZoo Dice distribution](assets/zoo_histogram.png)

## Train and evaluate MedSegQC

Details in [`medsegqc/README.md`](medsegqc/README.md).

```bash
python -m medsegqc.train --config medsegqc/configs/ct_stage1.yaml    # synthetic masks
python -m medsegqc.train --config medsegqc/configs/ct_stage2.yaml    # model-driven masks
python -m medsegqc.evaluate --zoo_csv /path/to/zoo_ct/index/error_zoo.csv \
    --weights checkpoints/medsegqc_ct.pth --out_dir eval_ct
```


## Citation

```bibtex
@misc{chattopadhyay2026medsegqc,
  title         = {MedSegQC: A Data-driven Approach for Quality Control in 3D Medical Image Segmentation},
  author        = {Chattopadhyay, Soumitri and Demir, Ba{\c{s}}ar and Jin, Yinzhu and Niethammer, Marc},
  year          = {2026},
  howpublished  = {\url{https://github.com/ucsdbiag/MedSegQC}}
}
```
