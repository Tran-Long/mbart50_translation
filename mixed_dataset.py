import copy
import os
import random
from functools import partial

import pytorch_lightning as pl
import torch
import torch.distributed as dist
from datasets import Dataset as dsDataset
from datasets import DatasetDict as dsDatasetDict
from datasets import load_from_disk
from torch.utils.data import DataLoader, Dataset, DistributedSampler, RandomSampler
from transformers import DataCollatorForSeq2Seq, MBart50TokenizerFast
from utils import Language

MBART_LANG_CODES = {
    Language.VIETNAMESE: "sentence_vie",
    Language.SPANISH: "sentence_spa",
    Language.ENGLISH: "sentence_eng",
    Language.FRENCH: "sentence_fra",
    Language.JAPANESE: "sentence_jpn",
    Language.KOREAN: "sentence_kor",
    Language.RUSSIAN: "sentence_rus",
    Language.CHINESE: "sentence_zho_Hans",
}


class MultiTranslationDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_path: str,
        lang_pairs: list[tuple[Language, Language]],
        tokenizer,
        model,  # Transformer model, with special data collator if needed
        max_length,
        lang_pairs_probs: list[float] = None,
        truncation=True,
        train_ratio=1.0,
        val_ratio=1.0,
        capitalize_prob=0.2,
        batch_size=32,
        seed: int = 42,
    ):
        super().__init__()
        dataset = load_from_disk(data_path)
        assert isinstance(
            dataset, dsDatasetDict
        ), f"Loaded dataset is not of type DatasetDict. Got {type(dataset)} instead."
        assert (
            "train" in dataset.keys() and "val" in dataset.keys()
        ), f"DatasetDict must contain 'train' and 'val' splits. Got {dataset.keys()} instead."
        self.lang_pairs = lang_pairs
        self.lang_pairs_probs = lang_pairs_probs
        if lang_pairs_probs is not None:
            assert len(lang_pairs_probs) == len(lang_pairs), "Length of lang_pairs_probs must match length of lang_pairs"
        else:
            self.lang_pairs_probs = [1.0 / len(lang_pairs)] * len(lang_pairs)
        self.all_langs = list(set(lang for pair in lang_pairs for lang in pair))
        self.all_langs_map = [MBART_LANG_CODES[lang] for lang in self.all_langs]
        
        dataset.pop("test") if "test" in dataset.keys() else None
        self.dataset = dataset.filter(
            lambda example: all(
                example[lang_map] is not None and len(example[lang_map]) > 0 for lang_map in self.all_langs_map
            ),
            num_proc=os.cpu_count() // 2 
        )
        self.dataset = self.dataset.remove_columns(
            [
                col
                for col in self.dataset["train"].column_names
                if col not in self.all_langs_map
            ]
        )
        self.max_length = max_length
        self.truncation = truncation
        self.tokenizer = tokenizer
        self.tokenizer.src_lang = self.lang_pairs[0][0]
        self.tokenizer.tgt_lang = self.lang_pairs[0][1]

        self.model = model
        self.seq2seq_data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=model
        )
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.capitalize_prob = capitalize_prob
        self.seed = seed
        self.batch_size = batch_size
        self._train_dataset = None
        self._val_dataset = None
        self.val_loader2name = {}

    @property
    def train_dataset(self):
        if self._train_dataset is None:
            self._train_dataset = MultiRandomCapitalizeDataset(
                dataset=self.dataset["train"],
                lang_pairs=self.lang_pairs,
                lang_pairs_probs=self.lang_pairs_probs,
                capitalize_prob=self.capitalize_prob,
            )
            if (dist.is_initialized() and dist.get_rank() == 0) or not dist.is_initialized():
                print(
                    f"Train dataset: {len(self._train_dataset)} samples"
                )
        return self._train_dataset

    def train_dataloader(self):
        # if dist.is_available() and dist.is_initialized():
        #     sampler = DistributedSampler(self.train_dataset)
        #     print(f"Using DistributedSampler (Rank {dist.get_rank()})")
        # else:
        #     sampler = RandomSampler(self.train_dataset)
        #     print("Using standard RandomSampler")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            collate_fn=partial(
                tokenize_collate_fn,
                self.seq2seq_data_collator,
                self.tokenizer,
                self.max_length,
                self.truncation,
            ),
            # sampler=sampler,
            num_workers=16,
        )

    @property
    def val_dataset(self):
        if self._val_dataset is None:
            self._val_dataset = []
            cnt = 0
            for src_lang, tgt_lang in self.lang_pairs:
                for b in [False, True]:
                    name = f"{src_lang}-{tgt_lang}" + (" (C)" if b else "")
                    self.val_loader2name[cnt] = name
                    self._val_dataset.append(
                        PairTranslationDataset(
                            dataset=self.dataset["val"],
                            src_lang=src_lang,
                            tgt_lang=tgt_lang,
                            tokenizer=copy.deepcopy(self.tokenizer),
                            max_length=self.max_length,
                            truncation=self.truncation,
                            capitalize=b,
                            ratio=self.val_ratio if not b else self.capitalize_prob * self.val_ratio,
                            seed=self.seed + cnt,
                        )
                    )
                    cnt += 1
            if (dist.is_initialized() and dist.get_rank() == 0) or not dist.is_initialized():
                for val_dataset in self._val_dataset:
                    print(
                        f"Validation dataset for {val_dataset.src_lang}-{val_dataset.tgt_lang} (Capitalize={val_dataset.capitalize}): {len(val_dataset)} samples"
                    )
        return self._val_dataset

    def val_dataloader(self):
        # if dist.is_available() and dist.is_initialized():
        #     sampler = DistributedSampler(self.val_dataset, shuffle=False)
        # else:
        #     sampler = None
        return [
            DataLoader(
                val_dataset,
                batch_size=self.batch_size * 6,
                # sampler=sampler,
                shuffle=False,
                collate_fn=partial(lang_collate_fn, self.seq2seq_data_collator),
                num_workers=16,
            )
            for val_dataset in self.val_dataset
        ]


class MultiRandomCapitalizeDataset(Dataset):
    def __init__(
        self,
        dataset: dsDataset,
        lang_pairs: list[tuple[Language, Language]],
        lang_pairs_probs: list[float] = None,
        capitalize_prob: float = 0.2,
    ):
        super(MultiRandomCapitalizeDataset, self).__init__()
        self.dataset = dataset
        self.lang_pairs = lang_pairs
        if lang_pairs_probs is None:
            self.lang_pairs_probs = [1.0 / len(lang_pairs)] * len(lang_pairs)
        else:
            assert len(lang_pairs_probs) == len(lang_pairs), "Length of lang_pairs_probs must match length of lang_pairs"
            total_prob = sum(lang_pairs_probs)
            self.lang_pairs_probs = [p / total_prob for p in lang_pairs_probs]
        self.capitalize_prob = capitalize_prob

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        src_lang, tgt_lang = random.choices(self.lang_pairs, weights=self.lang_pairs_probs, k=1)[0]
        src_map = MBART_LANG_CODES[src_lang]
        tgt_map = MBART_LANG_CODES[tgt_lang]
        src_sentence = self.dataset[idx][src_map]
        tgt_sentence = self.dataset[idx][tgt_map]
        if random.random() < self.capitalize_prob:
            src_sentence = src_sentence.upper()
            tgt_sentence = tgt_sentence.upper()
        return src_lang, tgt_lang, src_sentence, tgt_sentence


def tokenize_collate_fn(
    data_collator, tokenizer, max_length, truncation, batch
):
    src_langs = [example[0] for example in batch]
    src_langs_codes = tokenizer.convert_tokens_to_ids(src_langs)
    tgt_langs = [example[1] for example in batch]
    tgt_langs_codes = tokenizer.convert_tokens_to_ids(tgt_langs)
    src_sentences = [example[2] for example in batch]
    tgt_sentences = [example[3] for example in batch]
    tokenized_batch = tokenizer(
        src_sentences,
        text_target=tgt_sentences,
        max_length=max_length,
        truncation=truncation,
        padding="longest",
        return_tensors="pt",
    )
    tokenized_batch["input_ids"][:, 0] = torch.tensor(src_langs_codes)
    tokenized_batch["labels"][:, 0] = torch.tensor(tgt_langs_codes)
    keys = list(tokenized_batch.keys())
    splited_batch = [
        {key: tokenized_batch[key][i].tolist() for key in keys}
        for i in range(len(tokenized_batch[keys[0]]))
    ]
    model_inputs = data_collator(splited_batch)
    return model_inputs

def lang_collate_fn(
        data_collator, batch
):
    inputs = [example[0] for example in batch]
    src_langs = [example[1] for example in batch]
    tgt_langs = [example[2] for example in batch]
    model_inputs = data_collator(inputs)
    return model_inputs, src_langs[0], tgt_langs[0]

def preprocess_function(
    example, tokenizer: MBart50TokenizerFast, max_length, truncation, src_map, tgt_map
):
    inp = example[src_map]
    tgt = example[tgt_map]
    model_inputs = tokenizer(
        inp, text_target=tgt, max_length=max_length, truncation=truncation
    )
    return model_inputs


class PairTranslationDataset(Dataset):
    def __init__(
        self,
        dataset: dsDataset,
        src_lang,
        tgt_lang,
        tokenizer,
        max_length,
        truncation=True,
        capitalize=False,
        ratio=1.0,
        seed=42,
    ):
        super(PairTranslationDataset, self).__init__()
        assert isinstance(
            dataset, dsDataset
        ), f"Loaded dataset is not of type Dataset. Got {type(dataset)} instead."
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        src_map = MBART_LANG_CODES[src_lang]
        tgt_map = MBART_LANG_CODES[tgt_lang]
        self.dataset = dataset.remove_columns(
            [col for col in dataset.column_names if col not in [src_map, tgt_map]]
        )
        if ratio < 1.0:
            new_size = int(len(self.dataset) * ratio)
            self.dataset = self.dataset.shuffle(seed=seed)
            self.dataset = self.dataset.select(range(new_size))
        self.capitalize = capitalize
        if capitalize:
            self.dataset = self.dataset.map(
                lambda example: {
                    src_map: example[src_map].upper(),
                    tgt_map: example[tgt_map].upper(),
                }
            )
        tokenizer.src_lang = src_lang
        tokenizer.tgt_lang = tgt_lang
        self.dataset = self.dataset.map(
            partial(
                preprocess_function,
                tokenizer=tokenizer,
                max_length=max_length,
                truncation=truncation,
                src_map=src_map,
                tgt_map=tgt_map,
            ),
            batched=True,
            remove_columns=[col for col in self.dataset.column_names],
        )
        self.max_length = max_length
        self.truncation = truncation
        self.tokenizer = tokenizer
        self.src_map = src_map
        self.tgt_map = tgt_map

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx], self.src_lang, self.tgt_lang


# if __name__ == "__main__":
#     data_path = "/home/ubuntu3/projects_lth/translation/__data__/__saved__/temp_100k"
#     tokenizer = MBart50TokenizerFast.from_pretrained(
#         "facebook/mbart-large-50-one-to-many-mmt", src_lang="vi_VN", tgt_lang="ja_XX"
#     )
#     dataset = PairTranslationDataset(
#         data_path=data_path,
#         src_lang="vi_VN",
#         tgt_lang="ja_XX",
#         tokenizer=tokenizer,
#         max_length=128,
#         truncation=True,
#     )
#     print(dataset[1])#         truncation=True,
#     )
#     print(dataset[1])
