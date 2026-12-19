"""nnU-Net v2 trainer that also keeps the weights of selected epochs.

nnU-Net only finds trainers inside its own package, so ``medsegqczoo.segmenters.nnunet``
copies this file into ``nnunetv2/training/nnUNetTrainer/variants/`` before training
or predicting. Keep it free of medsegqc imports.

``MEDSEGQC_NNUNET_CKPT_EPOCHS`` (comma-separated, 1-based) selects the epochs written as
``checkpoint_epochNNNN.pth``; nnU-Net still writes its own latest / best / final checkpoints.
"""
import os

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerFreqSave(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, unpack_dataset=True, device=None):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.save_every = 10
        raw = os.environ.get("MEDSEGQC_NNUNET_CKPT_EPOCHS", "10,20,50,80,100,120,160,200")
        self.keep_epochs = {int(x) for x in raw.split(",") if x.strip().isdigit()}

    def on_epoch_end(self):
        epoch = self.current_epoch + 1
        if epoch in self.keep_epochs:
            self.save_checkpoint(os.path.join(self.output_folder, f"checkpoint_epoch{epoch:04d}.pth"))
        super().on_epoch_end()
