"""Load the local CPU models once and score batches of premise/claim pairs."""

from pathlib import Path


MODEL_DIR = Path(__file__).resolve().with_name(".models")
EMBEDDING_REPO = "sentence-transformers/all-MiniLM-L6-v2"
NLI_REPO = "cross-encoder/nli-deberta-v3-small"
LABELS = ("contradiction", "entailment", "neutral")


class ModelSetupError(RuntimeError):
    """The optional semantic models could not be initialized."""


def local_model_path(repo: str) -> Path:
    return MODEL_DIR / repo.rsplit("/", 1)[-1]


class CpuModels:
    def __init__(self):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            torch.set_num_threads(2)
            embedding_path = local_model_path(EMBEDDING_REPO)
            nli_path = local_model_path(NLI_REPO)
            self.encoder = SentenceTransformer(
                str(embedding_path), device="cpu", local_files_only=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(nli_path, local_files_only=True)
            self.nli = AutoModelForSequenceClassification.from_pretrained(
                nli_path, local_files_only=True, use_safetensors=True
            ).eval()
            labels = self.nli.config.id2label
            self.labels = tuple(labels[i].lower() for i in range(len(labels)))
            if self.labels != LABELS:
                raise ValueError(f"Unexpected NLI label order: {self.labels}")
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise ModelSetupError("Install the semantic dependencies and run setup_models.py.") from error
        self.torch = torch

    def similarities(self, passages: list[str], claims: list[str]):
        embeddings = self.encoder.encode(
            passages + claims, batch_size=16, normalize_embeddings=True,
            show_progress_bar=False,
        )
        return (embeddings[len(passages):] @ embeddings[:len(passages)].T).tolist()

    def infer(self, pairs: list[tuple[str, str]]) -> list[dict[str, float] | None]:
        results = []
        for start in range(0, len(pairs), 8):
            batch = pairs[start:start + 8]
            encoded = self.tokenizer(
                [p for p, _ in batch], [c for _, c in batch],
                truncation=False, verbose=False,
            )
            valid = [
                index for index, ids in enumerate(encoded["input_ids"])
                if len(ids) <= self.nli.config.max_position_embeddings
            ]
            scores = [None] * len(batch)
            if valid:
                inputs = self.tokenizer.pad(
                    {key: [values[i] for i in valid] for key, values in encoded.items()},
                    return_tensors="pt",
                )
                with self.torch.inference_mode():
                    probabilities = self.nli(**inputs).logits.softmax(dim=1).tolist()
                for index, values in zip(valid, probabilities, strict=True):
                    scores[index] = dict(zip(self.labels, values, strict=True))
            results.extend(scores)
        return results
