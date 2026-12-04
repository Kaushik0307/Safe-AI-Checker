"""Download model files before starting the offline inference server."""

from huggingface_hub import snapshot_download

from model_runtime import EMBEDDING_REPO, NLI_REPO, local_model_path


if __name__ == "__main__":
    for repo in (EMBEDDING_REPO, NLI_REPO):
        path = snapshot_download(
            repo_id=repo,
            local_dir=local_model_path(repo),
            allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors"],
            ignore_patterns=["onnx/*", "openvino/*"],
        )
        print(f"{repo} is ready at {path}")
