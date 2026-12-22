"""Download the three models used by the application into the Hugging Face cache.

Used when building the Docker image, so the models are part of the image: the
deployed app starts without downloading anything. Can also be run locally, to
download everything before the first question:

    python scripts/download_models.py

Only the files needed to run each model on CPU with PyTorch are downloaded
(weights in safetensors format, configuration and tokenizer files), not the
ONNX, OpenVINO or duplicate weight files that some repositories also contain.
"""

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

# Make the agentic_rag package importable when the script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentic_rag.config import settings  # noqa: E402

# Weights (*.safetensors), configuration (*.json) and tokenizer files
# (vocab.txt, merges.txt, *.model). Folders matter for sentence-transformers,
# which keeps its pooling settings in 1_Pooling/config.json.
ALLOWED_FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "1_Pooling/*"]


def main() -> None:
    for model in (settings.llm_model, settings.embedding_model, settings.moderation_model):
        print(f"Downloading {model}...", flush=True)
        snapshot_download(model, allow_patterns=ALLOWED_FILES)
    print("All models downloaded.", flush=True)


if __name__ == "__main__":
    main()
