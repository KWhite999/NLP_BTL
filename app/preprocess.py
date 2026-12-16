import re
import unicodedata

TEENCODE = {
    "ko": "không", "k": "không", "đc": "được", "sp": "sản phẩm",
    "sz": "size", "mn": "mọi người", "mng": "mọi người",
    "vs": "với", "nt": "này", "bh": "bảo hành", "nv": "nhân viên",
    "sdt": "số điện thoại", "ib": "inbox", "ok": "ổn", "oke": "ổn",
    "cht": "chất", "giao hang": "giao hàng", "chat luong": "chất lượng",
}


def preprocess(text: str) -> str:
    """Phải giống hệt preprocess() lúc train.
    Sai 1 bước (vd thiếu NFC) -> feature lệch -> accuracy giảm mạnh.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"(\w)\1{2,}", r"\1", text)          # đẹppp -> đẹp
    text = re.sub(r"([!?.])\1{1,}", r"\1", text)       # !!!! -> !
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [TEENCODE.get(t, t) for t in text.split()]
    return " ".join(tokens)