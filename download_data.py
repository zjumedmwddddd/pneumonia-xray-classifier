from pathlib import Path
import shutil
import sys

import kagglehub


DATASET_ID = "paultimothymooney/chest-xray-pneumonia"


def download_and_prepare_dataset() -> Path:
    """
    Download the Chest X-Ray Images (Pneumonia) dataset using kagglehub
    and move it into the local `data` directory under the project root.

    Returns
    -------
    Path
        Final path to the dataset inside the `data` directory.
    """
    print(f"Downloading Kaggle dataset: {DATASET_ID}")
    download_path_str = kagglehub.dataset_download(DATASET_ID)
    download_path = Path(download_path_str)
    print(f"Dataset downloaded to cache path: {download_path}")

    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    data_dir.mkdir(exist_ok=True)

    target_path = data_dir / download_path.name

    if target_path.exists():
        print(f"Target path already exists: {target_path}")
        print("Assuming dataset is already prepared in `data` directory.")
    else:
        print(f"Moving dataset from cache to project data directory: {target_path}")
        shutil.move(str(download_path), str(target_path))

    # Basic sanity check: ensure the target directory is not empty
    if target_path.is_dir():
        has_files = any(target_path.rglob("*"))
        if not has_files:
            raise RuntimeError(f"Downloaded dataset directory is empty: {target_path}")
    else:
        # If it's a single file (e.g. zip), just ensure it exists and is non-empty
        if not target_path.exists() or target_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded dataset file is missing or empty: {target_path}")

    print(f"Dataset is ready under: {target_path}")
    return target_path


def main() -> None:
    try:
        final_path = download_and_prepare_dataset()
        print(f"Download and preparation completed successfully.\nFinal dataset path: {final_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"Error while downloading or preparing dataset: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

