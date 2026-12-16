"""Keep decoder replay disabled for V4.1 stacks without compressed KV sources."""

from importlib.util import find_spec
from pathlib import Path


OLD = "cut = max(config.kv_source_layer_ids)"
NEW = "cut = max(config.kv_source_layer_ids, default=self.end_layer)"


def patch_path(path: Path) -> None:
    if not path.is_file():
        return
    source = path.read_text()
    count = source.count(OLD)
    if count > 1:
        raise ValueError(f"Expected at most one V4.1 decoder replay anchor in {path}, found {count}")
    if count:
        path.write_text(source.replace(OLD, NEW))
        print(f"[patch-v41] handled empty compressed KV sources in {path}")


def main() -> None:
    spec = find_spec("vllm")
    if spec is None or spec.origin is None:
        return
    model = Path(spec.origin).parent / "models/deepseek_v41"
    for platform in ("nvidia", "amd"):
        patch_path(model / platform / "model.py")


if __name__ == "__main__":
    main()
