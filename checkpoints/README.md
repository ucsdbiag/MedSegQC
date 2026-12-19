# Checkpoints

`medsegqc_ct.pth` and `medsegqc_mri.pth` are plain `MedSegQCNet` state dicts trained on MedSegQCZoo-CT and MedSegQCZoo-MRI. Download them from the [v1.0.0 release](https://github.com/ucsdbiag/MedSegQC/releases/tag/v1.0.0) into this folder:

```bash
for m in ct mri; do
  curl -L -o checkpoints/medsegqc_$m.pth https://github.com/ucsdbiag/MedSegQC/releases/download/v1.0.0/medsegqc_$m.pth
done
```

```python
from medsegqc import MedSegQCNet, load_weights

net = MedSegQCNet()
load_weights(net, "checkpoints/medsegqc_ct.pth")
```
