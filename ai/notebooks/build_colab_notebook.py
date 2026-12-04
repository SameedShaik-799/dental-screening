"""Generate a clean, Google Colab T4-ready notebook at ai/notebooks/colab_training.ipynb."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build_notebook(out_path: Path = Path("ai/notebooks/colab_training.ipynb")) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# AI-Based Dental Screening: Leakage-Aware Evaluation & Stable ConvNeXt-Tiny\n\n"
            "Google Colab (Tesla T4) end-to-end notebook covering:\n"
            "- **Phase 1:** Dataset audit (MD5 exact duplicates, cross-class conflicts, 64-bit pHash near-duplicates, resolution shortcut check, 256×256 caching)\n"
            "- **Phase 2:** 5-view DINOv2 ViT-S/14 embedding similarity, cross-class conflict removal, agglomerative clustering, `StratifiedGroupKFold(k=7, seed=42)`, leak scores & leak bins\n"
            "- **Phase 3:** Baselines (`ResNet50`, `EfficientNet-B2`, plain `ConvNeXt-Tiny`), proposed `ConvNeXt-Tiny` recipe (`EMA 0.998 + CutMix 50% + stochastic depth 0.1`), and matched-schedule ablations (seeds `0, 1, 2`)\n"
            "- **Phase 4:** Leak-bin evaluation, calibration (ECE + validation-fit temperature scaling), group-resampled 95% bootstrap CIs, plots, and deployment artifact export.\n\n"
            "> **Note:** This system is a screening decision-support tool only, not a diagnostic device."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "# 1. Verify GPU and install dependencies\n"
            "!nvidia-smi\n"
            "!pip -q install torch torchvision timm scikit-learn pandas numpy scipy ImageHash matplotlib seaborn tqdm kagglehub"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "# 2. Clone/mount repository or set working directory to dental-screening/\n"
            "import os\n"
            "from pathlib import Path\n\n"
            "# Example if using Google Drive:\n"
            "# from google.colab import drive\n"
            "# drive.mount('/content/drive')\n"
            "# %cd /content/drive/MyDrive/dental-screening\n\n"
            "print('Working directory:', Path('.').resolve())"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "# 3. Download Kaggle Oral Diseases dataset (salmansajid05/oral-diseases)\n"
            "!python -m ai.dataset.download_dataset --target-dir ai/dataset/raw\n"
            "!python -m ai.audit.inspect_dataset --dataset-dir ai/dataset/raw --output ai/evaluation/raw_inspection.json"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "# 4. Phase 1: MD5 & pHash audit, resolution shortcut check, 256x256 cache, and verification\n"
            "!python -m ai.audit.run_audit --dataset-dir ai/dataset/raw --folder-mapping ai/dataset/folder_mapping.json --eval-dir ai/evaluation --manifest-out ai/dataset/clean_md5_manifest.csv\n"
            "!python -m ai.audit.resolution_shortcut_check --manifest-csv ai/dataset/clean_md5_manifest.csv --group-col phash_group_id --output-json ai/evaluation/resolution_shortcut.json\n"
            "!python -m ai.audit.cache_images --manifest-csv ai/dataset/clean_md5_manifest.csv --cache-dir ai/dataset/cache_256 --size 256 --workers 8\n"
            "!python -m ai.audit.verify_phase1"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "# 5. Phase 2: 5-view DINOv2 ViT-S/14 embeddings, conflict filtering, group-aware split, and verification\n"
            "!python -m ai.embeddings.extract_dinov2 --manifest-csv ai/dataset/clean_md5_manifest.csv --embeddings-out ai/dataset/embeddings.npy --index-out ai/dataset/embeddings_index.csv --batch-size 64 --num-workers 4\n"
            "!python -m ai.splits.build_splits --embeddings ai/dataset/embeddings.npy --index-csv ai/dataset/embeddings_index.csv --splits-dir ai/splits --eval-dir ai/evaluation\n"
            "!python -m ai.splits.verify_phase2\n"
            "!python -m ai.audit.resolution_shortcut_check --manifest-csv ai/splits/all_cleaned_grouped.csv --group-col group_id --output-json ai/evaluation/resolution_shortcut_dinov2_groups.json"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "# 6. Phase 3: Train all baselines, ConvNeXt-Tiny recipe, and matched-schedule ablations\n"
            "# On Tesla T4 (16 GB VRAM), micro-batch-size=64 fits cleanly without gradient accumulation.\n"
            "!python -m ai.training.run_all_experiments --micro-batch-size 64 --effective-batch-size 64 --num-workers 4"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "# 7. Phase 4: Evaluate all models, compute ECE & temperature scaling, generate plots & deployment artifacts\n"
            "!python -m ai.evaluation.evaluate_all --splits-dir ai/splits --checkpoints-dir ai/checkpoints --eval-dir ai/evaluation --deploy-dir ai/checkpoints/deployed\n"
            "!python -m ai.evaluation.verify_phase4"
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated Colab notebook at {out_path}")


if __name__ == "__main__":
    build_notebook()
