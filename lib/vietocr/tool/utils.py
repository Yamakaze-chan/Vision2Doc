import os
from pathlib import Path

import numpy as np
import requests
import yaml
from tqdm import tqdm


def _model_cache_dir() -> Path:
    """Cache VietOCR ổn định; không dùng Windows Temp.

    runtime_paths.configure_runtime_environment() sẽ set
    IMG2WORD_VIETOCR_CACHE. Fallback vẫn là LOCALAPPDATA/Home để module có thể
    dùng độc lập ngoài desktop app.
    """
    custom = os.environ.get("IMG2WORD_VIETOCR_CACHE")
    if custom:
        path = Path(custom).expanduser()
    elif os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        path = Path(os.environ["LOCALAPPDATA"]) / "ImageToWord" / "models" / "vietocr"
    else:
        path = Path.home() / ".imagetoWord" / "models" / "vietocr"
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_weights(uri, cached=None, md5=None, quiet=False):
    if uri.startswith("http"):
        return download(url=uri, quiet=quiet)
    return uri


def download(url, quiet=False):
    cache_dir = _model_cache_dir()
    filename = url.split("/")[-1]
    full_path = cache_dir / filename

    if full_path.exists() and full_path.stat().st_size > 0:
        print(f"Model weight {full_path} exists. Ignore download!")
        return str(full_path)

    partial_path = full_path.with_suffix(full_path.suffix + ".part")
    if partial_path.exists():
        try:
            partial_path.unlink()
        except OSError:
            pass

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0) or 0)
        with open(partial_path, "wb") as f:
            iterator = r.iter_content(chunk_size=8192)
            if not quiet:
                iterator = tqdm(iterator, total=(total // 8192) if total else None)
            for chunk in iterator:
                if chunk:
                    f.write(chunk)

    partial_path.replace(full_path)
    return str(full_path)


def download_config(id):
    """Đọc config theo vị trí package thay vì current working directory."""
    config_path = Path(__file__).resolve().parent.parent / "config" / id
    if config_path.exists():
        with open(config_path, "r", encoding="utf8") as stream:
            return yaml.load(stream, Loader=yaml.SafeLoader)

    # Giữ fallback tương thích VietOCR cũ khi package thiếu file config.
    url = "https://vocr.vn/data/vietocr/config/{}".format(id)
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return yaml.safe_load(r.text)


def compute_accuracy(ground_truth, predictions, mode="full_sequence"):
    """
    Computes accuracy
    :param ground_truth: ground truth labels
    :param predictions: predicted labels
    :param mode: 'per_char' or 'full_sequence'
    """
    if mode == "per_char":
        accuracy = []
        for index, label in enumerate(ground_truth):
            prediction = predictions[index]
            correct_count = 0
            try:
                for i, tmp in enumerate(label):
                    if tmp == prediction[i]:
                        correct_count += 1
            except IndexError:
                continue
            finally:
                try:
                    accuracy.append(correct_count / len(label))
                except ZeroDivisionError:
                    accuracy.append(1 if len(prediction) == 0 else 0)
        avg_accuracy = np.mean(np.array(accuracy).astype(np.float32), axis=0)
    elif mode == "full_sequence":
        try:
            correct_count = 0
            for index, label in enumerate(ground_truth):
                if label == predictions[index]:
                    correct_count += 1
            avg_accuracy = correct_count / len(ground_truth)
        except ZeroDivisionError:
            avg_accuracy = 1 if not predictions else 0
    else:
        raise NotImplementedError("Other accuracy compute mode has not been implemented")
    return avg_accuracy
