import math
from collections import Counter

import numpy as np
import torch
from datasets import concatenate_datasets
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2
from transformers import (
    AutoConfig,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from ABSA_Model import PhoBertAbsaCRF, build_tag_decomposition
from ABSA_Utils import comment_level_prf, parse_label, relaxed_prf, strip_sentiment
from DataLoader import train_dataset
from Train_PhoBERT import (
    id2label,
    label2id,
    label_list,
    model_checkpoint,
    tokenized_dev,
    tokenized_test,
    tokenized_train,
    tokenizer,
)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 15
BACKBONE_LR = 3e-5
HEAD_CRF_LR = 3e-4
WARMUP_RATIO = 0.1

# Cân bằng lớp: giữ nguyên trọng số O = 1.0 (tránh tăng FP), tăng mức phạt cho nhãn hiếm
CLASS_WEIGHT_CAP = 6.0
SENT_WEIGHT_CAP = 3.0
TARGET_MIN_SPAN_COUNT = 550
MAX_OVERSAMPLE = 5
WORD_MASK_PROB = 0.05

set_seed(SEED)


# 1. Oversampling có kiểm soát theo lớp (khía cạnh, cảm xúc) hiếm trên tập train
def build_oversampled_train(raw_ds, tok_ds):
    span_counts = Counter()
    row_pairs = []
    for tags in raw_ds["ner_tags"]:
        pairs = set()
        for t in tags:
            bi, asp, sent = parse_label(t)
            if bi == "B":
                pair = (asp, sent)
                span_counts[pair] += 1
                pairs.add(pair)
        row_pairs.append(pairs)

    extra_indices = []
    for idx, pairs in enumerate(row_pairs):
        if not pairs:
            continue
        rarest = min(span_counts[p] for p in pairs)
        rep = min(MAX_OVERSAMPLE, max(1, round((TARGET_MIN_SPAN_COUNT / rarest) ** 0.5)))
        if rep > 1:
            extra_indices.extend([idx] * (rep - 1))

    if not extra_indices:
        return tok_ds
    oversampled = concatenate_datasets([tok_ds, tok_ds.select(extra_indices)]).shuffle(seed=SEED)
    print(
        f"Oversampling tập train: {len(tok_ds)} -> {len(oversampled)} mẫu "
        f"(+{len(extra_indices)} mẫu chứa nhãn hiếm)"
    )
    return oversampled


# 2. Trọng số lớp cho đầu Joint (Focal) và đầu Sentiment
def build_class_weights():
    counts = Counter(t for tags in train_dataset["ner_tags"] for t in tags)
    ent_counts = [counts[l] for l in label_list if l != "O" and counts[l] > 0]
    ref = float(np.median(ent_counts))
    joint_w = []
    for l in label_list:
        if l == "O" or counts[l] == 0:
            joint_w.append(1.0)
        else:
            joint_w.append(min(max((ref / counts[l]) ** 0.5, 1.0), CLASS_WEIGHT_CAP))

    decomp = build_tag_decomposition(label_list)
    sent_counts = Counter()
    for tags in train_dataset["ner_tags"]:
        for t in tags:
            _, _, sent = parse_label(t)
            if sent:
                sent_counts[sent] += 1
    max_s = max(sent_counts.values()) if sent_counts else 1
    sent_w = []
    for s in decomp["sentiment_list"]:
        if s == "O" or sent_counts[s] == 0:
            sent_w.append(1.0)
        else:
            sent_w.append(min(max((max_s / sent_counts[s]) ** 0.4, 1.0), SENT_WEIGHT_CAP))
    return joint_w, sent_w


joint_weights, sent_weights = build_class_weights()

config = AutoConfig.from_pretrained(
    model_checkpoint,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id,
)
config.absa_label_list = label_list
config.joint_class_weights = joint_weights
config.sent_class_weights = sent_weights
config.focal_gamma = 1.5
config.crf_loss_weight = 1.0
config.focal_loss_weight = 0.5
config.aux_loss_weight = 0.4

model = PhoBertAbsaCRF.from_pretrained(model_checkpoint, config=config)


class TokenDropoutCollator(DataCollatorForTokenClassification):
    """Che ngẫu nhiên một tỉ lệ nhỏ token thường khi train để giảm overfit khi oversampling."""

    def __init__(self, tokenizer, mask_prob=0.05):
        super().__init__(tokenizer=tokenizer)
        self.mask_prob = mask_prob
        self.special_ids = {
            tokenizer.cls_token_id,
            tokenizer.sep_token_id,
            tokenizer.pad_token_id,
        }
        self.training_mode = True

    def torch_call(self, features):
        batch = super().torch_call(features)
        if self.training_mode and self.mask_prob > 0 and self.tokenizer.mask_token_id is not None:
            ids = batch["input_ids"]
            labels = batch["labels"]
            # Chỉ che token có nhãn O (không che từ khóa khía cạnh hay subword phụ)
            o_id = label2id["O"]
            is_o = labels == o_id
            not_special = ~torch.isin(ids, torch.tensor(list(self.special_ids), device=ids.device))
            rand_mask = (torch.rand_like(ids.float()) < self.mask_prob) & is_o & not_special
            batch["input_ids"] = torch.where(rand_mask, self.tokenizer.mask_token_id, ids)
        return batch


data_collator = TokenDropoutCollator(tokenizer=tokenizer, mask_prob=WORD_MASK_PROB)


def decode_true_tags(label_ids):
    return [
        [id2label[int(l)] for l in l_seq[l_seq != -100]]
        for l_seq in label_ids
    ]


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    y_true = decode_true_tags(labels)
    y_pred = model.decode_from_subword_logits(logits, labels)

    p = precision_score(y_true, y_pred, mode="strict", scheme=IOB2)
    r = recall_score(y_true, y_pred, mode="strict", scheme=IOB2)
    f1_micro = f1_score(y_true, y_pred, mode="strict", scheme=IOB2)

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, zero_division=0
    )
    f1_macro = float(report.get("macro avg", {}).get("f1-score", 0.0))
    f1_combined = 0.65 * f1_micro + 0.35 * f1_macro

    return {
        "precision": p,
        "recall": r,
        "f1": f1_micro,
        "f1_macro": f1_macro,
        "f1_combined": f1_combined,
    }


class ABSA_CRFTrainer(Trainer):
    """Trainer dùng learning rate phân biệt cho backbone PhoBERT và đầu CRF/Factored."""

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        backbone_decay, backbone_nodecay = [], []
        head_decay, head_nodecay = [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            is_backbone = n.startswith("roberta.")
            use_decay = ("bias" not in n) and ("LayerNorm" not in n) and ("layer_norm" not in n)
            if is_backbone:
                (backbone_decay if use_decay else backbone_nodecay).append(p)
            else:
                (head_decay if use_decay else head_nodecay).append(p)

        groups = [
            {"params": backbone_decay, "lr": BACKBONE_LR, "weight_decay": self.args.weight_decay},
            {"params": backbone_nodecay, "lr": BACKBONE_LR, "weight_decay": 0.0},
            {"params": head_decay, "lr": HEAD_CRF_LR, "weight_decay": self.args.weight_decay},
            {"params": head_nodecay, "lr": HEAD_CRF_LR, "weight_decay": 0.0},
        ]
        groups = [g for g in groups if g["params"]]
        self.optimizer = torch.optim.AdamW(groups)
        return self.optimizer

    def evaluate(self, *args, **kwargs):
        data_collator.training_mode = False
        try:
            return super().evaluate(*args, **kwargs)
        finally:
            data_collator.training_mode = True

    def predict(self, *args, **kwargs):
        data_collator.training_mode = False
        try:
            return super().predict(*args, **kwargs)
        finally:
            data_collator.training_mode = True


train_ds = build_oversampled_train(train_dataset, tokenized_train)
steps_per_epoch = math.ceil(len(train_ds) / BATCH_SIZE)
warmup_steps = int(WARMUP_RATIO * steps_per_epoch * EPOCHS)

training_args = TrainingArguments(
    seed=SEED,
    output_dir="./phobert-absa-best",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=BACKBONE_LR,
    lr_scheduler_type="cosine",
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=32,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    warmup_steps=warmup_steps,
    max_grad_norm=1.0,
    load_best_model_at_end=True,
    metric_for_best_model="f1_combined",
    greater_is_better=True,
    save_total_limit=2,
    logging_steps=50,
    logging_strategy="epoch",
    disable_tqdm=True,
    report_to="none",
    fp16=torch.cuda.is_available(),
)

trainer = ABSA_CRFTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=tokenized_dev,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=4)],
)


def show(title, m):
    print(f"{title:<46} P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}")


def report_dataset(name, dataset):
    """Đánh giá một tập bằng giải mã CRF Viterbi và strict IOB2."""
    output = trainer.predict(dataset)
    y_true = decode_true_tags(output.label_ids)
    y_pred = model.decode_from_subword_logits(output.predictions, output.label_ids)

    print(f"\n===== KẾT QUẢ TRÊN TẬP {name.upper()} =====")
    print("[Khớp chính xác ranh giới - strict IOB2 (CRF Viterbi)]")
    show("  Khía cạnh + cảm xúc", {
        "precision": precision_score(y_true, y_pred, mode="strict", scheme=IOB2),
        "recall": recall_score(y_true, y_pred, mode="strict", scheme=IOB2),
        "f1": f1_score(y_true, y_pred, mode="strict", scheme=IOB2),
    })
    true_aspect = strip_sentiment(y_true)
    pred_aspect = strip_sentiment(y_pred)
    print(
        "  Chỉ khía cạnh                           "
        f"F1={f1_score(true_aspect, pred_aspect, mode='strict', scheme=IOB2):.4f}"
    )

    print("\n[Cho phép lệch ranh giới, IoU>=0.5]")
    show("  Khía cạnh + cảm xúc", relaxed_prf(y_true, y_pred, use_sentiment=True))
    show("  Chỉ khía cạnh", relaxed_prf(y_true, y_pred, use_sentiment=False))

    print("\n[Mức bình luận]")
    show("  Khía cạnh + cảm xúc", comment_level_prf(y_true, y_pred, use_sentiment=True))
    show("  Chỉ khía cạnh", comment_level_prf(y_true, y_pred, use_sentiment=False))

    print("\nBáo cáo chi tiết theo nhãn:")
    print(classification_report(
        y_true,
        y_pred,
        mode="strict",
        scheme=IOB2,
        digits=4,
        zero_division=0,
    ))


if __name__ == "__main__":
    trainer.train()

    report_dataset("dev", tokenized_dev)
    report_dataset("test", tokenized_test)

    trainer.save_model("./phobert-absa-best")
    tokenizer.save_pretrained("./phobert-absa-best")
    print("Đã lưu ./phobert-absa-best")
