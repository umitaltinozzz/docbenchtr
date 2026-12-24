"""E5 adapter for already prefixed texts, no network or GPU by default."""

from ..protocol import (
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    E5_MAX_TOKENS,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
)
from .e5 import QueryTooLongError


class LocalE5:
    def __init__(self, batch_size=4, device="cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if batch_size < 1:
            raise ValueError("batch_size")
        self.device = device
        self.batch_size = batch_size
        self.torch = torch
        options = dict(revision=EMBEDDING_REVISION, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL, **options)
        self.model = (
            AutoModel.from_pretrained(EMBEDDING_MODEL, **options).to(device).eval()
        )

    def __call__(self, texts):
        if any(not text.startswith((QUERY_PREFIX, PASSAGE_PREFIX)) for text in texts):
            raise ValueError("Explicit E5 prefix required")
        torch = self.torch
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                x = self.tokenizer(
                    batch, padding=True, truncation=False, return_tensors="pt"
                )
                if x.input_ids.shape[1] > E5_MAX_TOKENS:
                    raise QueryTooLongError(
                        "E5 input exceeds token budget. Split passages before indexing."
                    )
                x = x.to(self.device)
                tokens = self.model(**x).last_hidden_state
                mask = x.attention_mask[..., None]
                pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                vectors.extend(
                    torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().tolist()
                )
        return vectors
