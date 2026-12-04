"""
train_detector.py
====================
TRAINING ONLY: fine-tune RoBERTa as a human (0) vs AI (1) classifier on one RAID
ratio dataset, then score its validation split.
(Metrics are computed in evaluate.py / compare_runs.py.)

Run on a machine with an NVIDIA GPU (your own machine via VS Code). CPU works but is very slow (lighter: --model_name distilbert/distilroberta-base --max_length 128 --max_train_samples 20000).

Balancing strategies (--balance):
  none          train on the file as is                  (e.g. run A: ratio 1:1)
  class_weight  weight the loss so both classes count equally   (e.g. run B: ratio 1:3)
  oversample    duplicate human rows in the train split to match AI   (e.g. run C: ratio 1:3)

Outputs:
  models/<run_name>/                               fine-tuned model + tokenizer + run_config.json
  outputs/predictions/<run_name>__raid_val.parquet  validation scores (id, label, score = log-odds, prob, model, ...)

Usage (examples):
  python scripts/detector/train_detector.py --ratio 1 --balance none         --run_name A_ratio1
  python scripts/detector/train_detector.py --ratio 3 --balance class_weight --run_name B_ratio3_weighted
  python scripts/detector/train_detector.py --ratio 3 --balance oversample   --run_name C_ratio3_oversample
  # quick smoke test on a small subset:
  python scripts/detector/train_detector.py --ratio 1 --run_name smoke --max_train_samples 2000 --epochs 1
"""

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C                              # noqa: E402
from src.inference import score_texts, to_prob  # noqa: E402

PRED_COLUMNS = ["id", "source_id", "label", "score", "prob", "model", "domain", "n_words"]


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune a RoBERTa detector on RAID.")
    p.add_argument("--ratio", type=int, required=True, help="which dataset: raid_ratio1to{ratio}.parquet")
    p.add_argument("--data", default=None, help="explicit dataset path (overrides --ratio)")
    p.add_argument("--run_name", required=True)
    p.add_argument("--balance", choices=["none", "class_weight", "oversample"], default="none")
    p.add_argument("--model_name", default=C.BASE_MODEL, help="HF model id or local folder")
    p.add_argument("--max_length", type=int, default=C.MAX_LENGTH)
    p.add_argument("--epochs", type=float, default=C.EPOCHS)
    p.add_argument("--batch_size", type=int, default=C.TRAIN_BATCH_SIZE)
    p.add_argument("--eval_batch_size", type=int, default=C.EVAL_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=C.LEARNING_RATE)
    p.add_argument("--max_train_samples", type=int, default=None, help="subsample the train split, keeping the human:AI ratio (quick tests / CPU)")
    p.add_argument("--seed", type=int, default=C.SEED)
    return p.parse_args()


class TextDataset(Dataset):
    """Pre-tokenized texts + labels for the Trainer."""

    def __init__(self, texts, labels, tokenizer, max_length):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        return item


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy (used when --balance class_weight)."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(outputs.logits.float(), labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def prepare_train_split(df: pd.DataFrame, balance: str, max_samples, seed: int) -> pd.DataFrame:
    train = df[df["split"] == "train"]
    if max_samples and len(train) > max_samples:
        # stratified subsample that KEEPS the human:AI ratio of the file (1:1 or 1:3),
        # so runs B/C still see an imbalanced train set (DataFrameGroupBy.sample keeps all columns)
        train = train.groupby("label").sample(frac=max_samples / len(train), random_state=seed)
    if balance == "oversample":
        human, ai = train[train["label"] == 0], train[train["label"] == 1]
        if len(human) < len(ai):
            extra = human.sample(n=len(ai) - len(human), replace=True, random_state=seed)
            train = pd.concat([train, extra])
    return train.sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    args = parse_args()
    set_seed(args.seed)
    data_path = Path(args.data) if args.data else C.raid_ratio_path(args.ratio)
    df = pd.read_parquet(data_path)
    train_df = prepare_train_split(df, args.balance, args.max_train_samples, args.seed)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    print(f"Data: {data_path}")
    print(f"Train: {len(train_df):,} rows  (human {int((train_df.label == 0).sum()):,} / AI {int((train_df.label == 1).sum()):,})")
    print(f"Val  : {len(val_df):,} rows")

    class_weights = None
    if args.balance == "class_weight":
        counts = np.bincount(train_df["label"], minlength=2)
        class_weights = torch.tensor(len(train_df) / (2.0 * counts), dtype=torch.float)
        print(f"Class weights (human, AI): {class_weights.tolist()}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, id2label={0: "human", 1: "ai"}, label2id={"human": 0, "ai": 1})

    model_dir = C.MODELS_DIR / args.run_name
    ta_kwargs = dict(
        output_dir=str(model_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=C.WEIGHT_DECAY,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        fp16=torch.cuda.is_available(),
        seed=args.seed,
    )
    # transformers 4.x uses `warmup_ratio`; 5.x removed it and accepts a float ratio in `warmup_steps`
    if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters:
        ta_kwargs["warmup_ratio"] = C.WARMUP_RATIO
    else:
        ta_kwargs["warmup_steps"] = C.WARMUP_RATIO
    training_args = TrainingArguments(**ta_kwargs)
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=TextDataset(train_df["text"], train_df["label"], tokenizer, args.max_length),
        data_collator=DataCollatorWithPadding(tokenizer),
        class_weights=class_weights,
    )
    trainer.train()

    # save model + tokenizer + the settings of this run
    model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    (model_dir / "run_config.json").write_text(json.dumps({
        **vars(args), "data_path": str(data_path),
        "n_train": len(train_df), "n_val": len(val_df),
    }, indent=2, default=str), encoding="utf-8")
    print(f"Model saved: {model_dir}")

    # score the validation split (metrics are computed by evaluate.py)
    device = next(trainer.model.parameters()).device
    trainer.model.eval()
    val_df["score"] = score_texts(val_df["text"].tolist(), tokenizer, trainer.model, device,
                                  batch_size=args.eval_batch_size, max_length=args.max_length)
    val_df["prob"] = to_prob(val_df["score"])
    C.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = C.PREDICTIONS_DIR / f"{args.run_name}__raid_val.parquet"
    val_df[PRED_COLUMNS].to_parquet(pred_path, index=False)
    print(f"Validation predictions: {pred_path}")
    print(f"Next: python scripts/detector/evaluate.py --pred {pred_path}")


if __name__ == "__main__":
    main()