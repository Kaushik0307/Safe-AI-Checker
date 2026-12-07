"""Compact CPU inference for the hosted review service."""

import json
import shutil
import urllib.request
from pathlib import Path

from model_runtime import ModelSetupError


MODEL_DIR = Path(__file__).with_name(".models") / "hosted"
MODELS = {
    "embedding": ("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9"),
    "nli": ("Xenova/nli-deberta-v3-xsmall", "cb1431274b5fccbbbc3bb19811413610d56dca28"),
}
FILES = ("config.json", "tokenizer.json", "onnx/model_quantized.onnx")


def download():
    for name, (repo, revision) in MODELS.items():
        for relative in FILES:
            path = MODEL_DIR / name / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".partial")
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{relative}"
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            temporary.replace(path)


class _Encoder:
    def __init__(self, name, limit):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = MODEL_DIR / name
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.limit = limit
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(
            str(path / "onnx/model_quantized.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = [item.name for item in self.session.get_inputs()]

    def run(self, encodings):
        import numpy as np

        width = max(len(item.ids) for item in encodings)
        mask = np.array([[1] * len(item.ids) + [0] * (width - len(item.ids)) for item in encodings], dtype="int64")
        fields = {"attention_mask": mask}
        for key, attribute in (("input_ids", "ids"), ("token_type_ids", "type_ids")):
            fields[key] = np.array([
                getattr(item, attribute) + [0] * (width - len(item.ids)) for item in encodings
            ], dtype="int64")
        result = self.session.run(None, {key: fields[key] for key in self.inputs})[0]
        return result, mask


class HostedModels:
    def __init__(self):
        try:
            self.embedding = _Encoder("embedding", 128)
            self.embedding.tokenizer.enable_truncation(self.embedding.limit)
            self.nli = _Encoder("nli", 192)
            config = json.loads((MODEL_DIR / "nli/config.json").read_text(encoding="utf-8"))
            self.labels = tuple(config["id2label"][str(index)].lower() for index in range(3))
            if set(self.labels) != {"contradiction", "entailment", "neutral"}:
                raise ValueError("Invalid NLI labels")
        except Exception as error:
            raise ModelSetupError("Hosted model files could not be loaded.") from error

    def similarities(self, passages, claims):
        import numpy as np

        texts = passages + claims
        encoded = self.embedding.tokenizer.encode_batch(texts)
        ordered = sorted(range(len(encoded)), key=lambda index: len(encoded[index].ids))
        vectors = [None] * len(encoded)
        for start in range(0, len(ordered), 8):
            indexes = ordered[start:start + 8]
            hidden, mask = self.embedding.run([encoded[index] for index in indexes])
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            normalized = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            for index, vector in zip(indexes, normalized, strict=True):
                vectors[index] = vector
        embeddings = np.asarray(vectors)
        return (embeddings[len(passages):] @ embeddings[:len(passages)].T).tolist()

    def infer(self, pairs):
        import numpy as np

        encodings = self.nli.tokenizer.encode_batch(pairs)
        results = [None] * len(encodings)
        valid = [i for i, item in enumerate(encodings) if len(item.ids) <= self.nli.limit]
        valid.sort(key=lambda index: len(encodings[index].ids))
        for start in range(0, len(valid), 2):
            indexes = valid[start:start + 2]
            logits, _ = self.nli.run([encodings[index] for index in indexes])
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            for index, row in zip(indexes, weights / weights.sum(axis=1, keepdims=True)):
                results[index] = dict(zip(self.labels, map(float, row)))
        return results


if __name__ == "__main__":
    download()
