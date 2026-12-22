from transformers import AutoTokenizer


TOKENIZER_NAME = "BAAI/bge-base-en-v1.5"

_TOKENIZER = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
        _TOKENIZER.model_max_length = 10**9
    return _TOKENIZER


def count_tokens(text):
    if not text:
        return 0
    tokenizer = get_tokenizer()
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
        )
    )
