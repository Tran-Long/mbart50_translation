from pathlib import Path
from typing import Optional
import numpy as np
from transformers import MBart50TokenizerFast, MBartForConditionalGeneration
import pytorch_lightning as pl
from transformers import get_cosine_schedule_with_warmup
from torchmetrics.text import SacreBLEUScore, BLEUScore, TranslationEditRate, CHRFScore
import torch
from utils import Language


def load_mbart_model_and_tokenizer(model_name: str, device="auto") -> tuple[MBartForConditionalGeneration, MBart50TokenizerFast]:
    tokenizer = MBart50TokenizerFast.from_pretrained(
        model_name
    )
    model = MBartForConditionalGeneration.from_pretrained(model_name).train()
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer

def init_metrics(lang: str, device: torch.device = torch.device("cpu")):
    if lang == Language.ENGLISH:
        return {
            "sacrebleu": SacreBLEUScore(tokenize="13a").to(device),
            "bleu": BLEUScore().to(device),
            "ter": TranslationEditRate().to(device),
            "chrf": CHRFScore().to(device),
        }
    elif lang == Language.JAPANESE:
        return {
            "sacrebleu": SacreBLEUScore(tokenize="ja-mecab").to(device),
        }
    elif lang == Language.KOREAN:
        return {
            "sacrebleu": SacreBLEUScore(tokenize="ko-mecab").to(device),
        }
    elif lang == Language.CHINESE:
        return {
            "sacrebleu": SacreBLEUScore(tokenize="zh").to(device),
        }
    elif lang in [Language.SPANISH, Language.FRENCH, Language.RUSSIAN]:
        return {
            "sacrebleu": SacreBLEUScore(tokenize="intl").to(device),
            "bleu": BLEUScore().to(device),
            "ter": TranslationEditRate().to(device),
            "chrf": CHRFScore().to(device),
        }
    else:
        raise ValueError(f"Unsupported language for metrics initialization: {lang}")


class MBartTranslationModule(pl.LightningModule):
    def __init__(self, model_name: str, learning_rate: float = 5e-5, max_length: int = 256, **kwargs):
        super().__init__()
        self.model, self.tokenizer = load_mbart_model_and_tokenizer(model_name, device=kwargs.get("map_location", "auto"))
        self.learning_rate = learning_rate
        self.max_length = max_length
        self.val_loader2name = {}
        self.metrics_via_dataloader = {}

    def training_step(self, batch, batch_idx):
        outputs = self.model(**batch)
        loss = outputs.loss
        self.log('train_loss', loss)
        return loss

    def configure_optimizers(self):
        optim =  torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
        warm_up = int(0.1 * self.trainer.estimated_stepping_batches)
        sched = get_cosine_schedule_with_warmup(
            optim,
            num_warmup_steps=warm_up,
            num_training_steps=self.trainer.estimated_stepping_batches
        )
        return {'optimizer': optim, 'lr_scheduler': {'scheduler': sched, 'interval': 'step'}}

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        batch, _, tgt_lang = batch
        generated_tokens = self.model.generate(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            max_length=self.max_length,
            forced_bos_token_id=self.tokenizer.lang_code_to_id[tgt_lang],
        )
        preds = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        targets = batch["labels"].masked_fill(batch["labels"] == -100, self.tokenizer.pad_token_id)
        refs = self.tokenizer.batch_decode(targets, skip_special_tokens=True)
        refs = [[r] for r in refs]
        if dataloader_idx not in self.metrics_via_dataloader:
            self.metrics_via_dataloader[dataloader_idx] = init_metrics(tgt_lang, device=self.device)
        for name, metric in self.metrics_via_dataloader[dataloader_idx].items():
            metric.update(preds, refs)

    def on_validation_epoch_end(self):
        all_metrics = {}
        for dataloader_idx, metrics in self.metrics_via_dataloader.items():
            for name, metric in metrics.items():
                metric.to(self.device)
                metric_value = metric.compute()
                all_metrics[name] = all_metrics.get(name, []) + [metric_value]
                self.log(f'val_{name}/{self.val_loader2name.get(dataloader_idx, dataloader_idx)}', metric_value, sync_dist=True)
                metric.reset()
        for name, value in all_metrics.items():
            mean_value = torch.stack(value).mean()
            self.log(f'val_{name}', mean_value, sync_dist=True)