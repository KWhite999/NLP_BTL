from datasets import disable_progress_bar
disable_progress_bar()
from transformers import AutoTokenizer

from ABSA_Utils import encode_words
from DataLoader import dev_dataset, test_dataset, train_dataset

# 1. Tokenizer PhoBERT. Dùng bản chậm (PhobertTokenizer) và tự căn nhãn theo subword,
#    nên không phụ thuộc vào việc có tokenizer nhanh hay không.
model_checkpoint = "vinai/phobert-base-v2"
MAX_LEN = 256
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=False)

# 2. Chỉ xây dựng tập nhãn từ train. Dev và test không tham gia cấu hình mô hình.
all_tags = {t for tags in train_dataset["ner_tags"] for t in tags}
label_list = ["O"] + sorted(all_tags - {"O"})
label2id = {l: i for i, l in enumerate(label_list)}
id2label = {i: l for i, l in enumerate(label_list)}
print(f"Đã tìm thấy {len(label_list)} nhãn phân loại.")


def validate_labels(dataset, dataset_name):
    """Báo lỗi rõ ràng nếu tập đánh giá chứa nhãn chưa xuất hiện trong train."""
    unknown = sorted({tag for tags in dataset["ner_tags"] for tag in tags} - set(label_list))
    if unknown:
        raise ValueError(f"{dataset_name} có nhãn không xuất hiện trong train: {unknown}")


validate_labels(dev_dataset, "Dev")
validate_labels(test_dataset, "Test")


# 3. Mã hoá + căn nhãn (nhãn chỉ ở subword đầu của từ, còn lại -100)
def encode_example(example):
    out = encode_words(
        tokenizer,
        example["tokens"],
        [label2id[t] for t in example["ner_tags"]],
        MAX_LEN,
    )
    return {k: out[k] for k in ("input_ids", "attention_mask", "labels")}


def _encode(ds):
    return ds.map(encode_example, remove_columns=ds.column_names)


tokenized_train = _encode(train_dataset)
tokenized_dev = _encode(dev_dataset)
tokenized_test = _encode(test_dataset)

if __name__ == "__main__":
    # Kiểm tra nhanh: tokenizer có tách đúng không, tỉ lệ <unk> bao nhiêu
    ex = train_dataset[0]
    print("Từ     :", ex["tokens"])
    print("Subword:", [p for w in ex["tokens"] for p in tokenizer.tokenize(w)])
    n_tok = n_unk = 0
    for toks in train_dataset["tokens"]:
        for w in toks:
            pieces = tokenizer.tokenize(w)
            n_tok += len(pieces)
            n_unk += sum(p == tokenizer.unk_token for p in pieces)
    print(f"Tỉ lệ <unk>: {n_unk / max(n_tok, 1):.2%}")
    lens = [len(x) for x in tokenized_train["input_ids"]]
    print(f"Độ dài subword: trung bình {sum(lens)/len(lens):.1f}, tối đa {max(lens)} (giới hạn {MAX_LEN})")
