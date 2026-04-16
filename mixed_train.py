import argparse
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import pytorch_lightning as L
import torch
import torch.distributed as dist
import yaml
from mixed_dataset import MultiTranslationDataModule
from mixed_model import MBartTranslationModule
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger


class GradientNormLogger(L.Callback):
    def on_before_optimizer_step(self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: torch.optim.Optimizer) -> None:
        """
        Called before the optimizer takes a step (i.e., after the gradients are computed).
        """
        if pl_module.global_step % trainer.log_every_n_steps == 0:
            # 1. Calculate the L2 Norm (without clipping)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                pl_module.parameters(), 
                max_norm=float('inf') 
            )

            # 2. Log the value using the Lightning logger
            # Use self.log() to record the metric across all loggers (TensorBoard, etc.)
            pl_module.log(
                "gradient_norm/global_norm", 
                grad_norm, 
                on_step=True, 
                on_epoch=False
            )

class LearningRateLogger(L.Callback):
    def on_before_optimizer_step(self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: torch.optim.Optimizer) -> None:
        """
        Called before the optimizer takes a step (i.e., after the gradients are computed).
        """
        if pl_module.global_step % trainer.log_every_n_steps == 0:
            # 1. Get the learning rate from the optimizer
            lr = optimizer.param_groups[0]['lr']

            # 2. Log the value using the Lightning logger
            # Use self.log() to record the metric across all loggers (TensorBoard, etc.)
            pl_module.log(
                "learning_rate/lr", 
                lr, 
                on_step=True, 
                on_epoch=False
            )

class EarlyStoppingWithWarmup(EarlyStopping):
    def __init__(self, start_from_epoch=4, **kwargs):
        super().__init__(**kwargs)
        self.start_from_epoch = start_from_epoch

    def on_validation_end(self, trainer, pl_module):
        # Only run the early stopping check if we have reached the start epoch
        if trainer.current_epoch < self.start_from_epoch:
            return
        
        # Otherwise, run the standard early stopping logic
        super().on_validation_end(trainer, pl_module)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MBart model for translation.")
    parser.add_argument("--config_file", type=str, required=True, help="Path to the dataset. Contain train + val splits.")
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config_file, 'r'))
    model_config = config['model']; data_config = config['data']
    trainer_config = config["trainer"]

    model = MBartTranslationModule(
        model_name=model_config['pretrained'],
        learning_rate=model_config['lr'],
        max_length=data_config["max_length"],
    )

    dataset = MultiTranslationDataModule(
        data_path=data_config['data_path'],
        lang_pairs=data_config['lang_pairs'],
        lang_pairs_probs=data_config.get('lang_pairs_probs', None),
        tokenizer=model.tokenizer,
        model=model.model,
        max_length=data_config["max_length"],
        truncation=data_config["truncation"],
        train_ratio=data_config["train_ratio"],
        val_ratio=data_config["val_ratio"],
        capitalize_prob=data_config["capitalize_prob"],
        batch_size=data_config["batch_size"],
        seed=data_config["seed"],
    )
    model.val_loader2name = dataset.val_loader2name

    log_dir = config.get('log_dir', './logs')
    logging_callback = TensorBoardLogger(
        save_dir=os.path.join(log_dir, "tensorboard"),
        name="",
    )
    root_checkpoint_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(root_checkpoint_dir, exist_ok=True)
    model_checkpoint_callback = ModelCheckpoint(
        monitor="val_sacrebleu",
        dirpath=os.path.join(root_checkpoint_dir, f"version_{len(os.listdir(root_checkpoint_dir))}"),
        filename="mbart-translation-{epoch:02d}-{val_sacrebleu:.2f}",
        save_top_k=2,
        save_last=True,
        mode="max",
    )

    early_stop_callback = EarlyStoppingWithWarmup(
        monitor="val_sacrebleu", 
        patience=3, 
        mode="max", 
        start_from_epoch=4
    )

    trainer = Trainer(
        **trainer_config,
        logger=logging_callback,
        callbacks=[model_checkpoint_callback, LearningRateLogger(), GradientNormLogger(), early_stop_callback],
    )
    trainer.validate(model, datamodule=dataset)
    ckpt_path = model_config.get('ckpt_path', None)
    if ckpt_path is not None:
        print(f"Resuming training from checkpoint: {ckpt_path}")
    trainer.fit(model, datamodule=dataset, ckpt_path=ckpt_path)

    if dist.is_initialized():
        dist.destroy_process_group()