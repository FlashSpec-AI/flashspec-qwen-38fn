"""Content and artifact gate; fragments avoid embedding prohibited markers here."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}
BLOCKED = [
    "/Users/" + "tianyu", "spec" + "-rsi", "spec" + "_rsi",
    "tasks." + "vllm_av", "tasks/" + "vllm_av",
    "colab" + "20x", "colab" + "5x", "r" + "clone", "specrsi" + "-gdrive",
    "watch" + "dog", "llm.flashspec" + ".de", "cloud" + "flared", "w" + "af",
    "主控" + "接力", "reserved pending" + " review",
    "sse_keepalive" + "_proxy", "san" + "kuai", "long" + "cat", "seal" + "ed",
]
WEIGHTS = {".safetensors", ".pt", ".pth", ".ckpt", ".gguf", ".bin"}


def violations(path):
    found = []
    # Binary image bytes may contain non-UTF-8 data; still inspect embedded text metadata.
    errors = "ignore" if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} else "strict"
    text = path.read_bytes().decode("utf-8", errors=errors).lower()
    for marker in BLOCKED:
        if marker.lower() in text:
            found.append(marker)
    if path.suffix.lower() in WEIGHTS:
        found.append("weight artifact")
    if re.search(r"hf_[a-zA-Z0-9]{20,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----", text, re.I):
        found.append("credential")
    return found


def test_release_tree():
    errors = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in SKIP or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_symlink():
            errors.append((str(relative), "symlink"))
        elif path.is_file() and path.suffix != ".pyc":
            errors.extend((str(relative), issue) for issue in violations(path))
    assert not errors, errors


def test_scanner_rejects_private_paths_and_weights(tmp_path):
    path = tmp_path / "fixture.txt"
    path.write_text(BLOCKED[0])
    assert violations(path)
    path = tmp_path / "weights.safetensors"
    path.write_text("dummy")
    assert violations(path)


def test_no_maintainer_handoff_documents():
    for name in ["HAND" + "OFF.md", "VALI" + "DATION.md"]:
        assert not (ROOT / name).exists()


def test_image_metadata_is_scanned_despite_non_utf8_bytes(tmp_path):
    path = tmp_path / "figure.png"
    path.write_bytes(b"\x89PNG\xff\xfe" + BLOCKED[0].encode() + b"\x00")
    assert BLOCKED[0] in violations(path)
    path.write_bytes(b"\x89PNG\xff\xfe public image metadata\x00")
    assert not violations(path)


def test_svg_requires_valid_utf8(tmp_path):
    import pytest
    path = tmp_path / "figure.svg"
    path.write_bytes(b"<svg>\xff</svg>")
    with pytest.raises(UnicodeDecodeError):
        violations(path)


def test_readme_figure_assets_exist():
    import xml.etree.ElementTree as ET
    assert (ROOT / "assets/throughput_comparison.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert ET.fromstring((ROOT / "assets/throughput_comparison.svg").read_text()).tag.endswith("svg")
    readme = (ROOT / "README.md").read_text()
    assert "![FlashSpec Qwen3.8-Flash-Next Throughput & Pareto](assets/throughput_comparison.png)" in readme
