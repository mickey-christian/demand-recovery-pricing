"""共享代码完整性自检。

目的：如果有人改了 `pricing_sim/` 里的任何东西（哪怕"顺手优化"一行），
他跑出来的数就和别人不可比。启动时自检，被改过直接拒绝运行。

    python scripts/build_integrity.py     # 发布前生成/更新清单
    python -c "from pricing_sim.integrity import require_intact; require_intact()"
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

#: 受保护的共享文件（相对仓库根）。组员自己的方法不在此列。
SHARED_PATTERNS = (
    "pricing_sim/*.py",
    "pricing_sim/methods/*.py",
    "data_loader.py",
    "run_scenario.py",
    "config/paper.yaml",
    "requirements.lock",
)

MANIFEST_NAME = "integrity.json"


def repo_root(start: Path | None = None) -> Path:
    p = (start or Path(__file__)).resolve()
    for parent in [p, *p.parents]:
        if (parent / "run_e0.py").is_file() or (parent / "config").is_dir():
            return parent
    return p.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_shared(root: Path | None = None) -> dict[str, str]:
    root = root or repo_root()
    out = {}
    for pattern in SHARED_PATTERNS:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                out[path.relative_to(root).as_posix()] = _sha256(path)
    return out


def build(root: Path | None = None) -> dict:
    root = root or repo_root()
    manifest = {"version": 1, "files": hash_shared(root)}
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()
    (root / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def check(root: Path | None = None) -> list[str]:
    """返回问题列表；空列表表示共享代码未被修改。"""
    root = root or repo_root()
    path = root / MANIFEST_NAME
    if not path.is_file():
        return [f"缺少 {MANIFEST_NAME}（发布包应当包含它）"]
    expected = json.loads(path.read_text(encoding="utf-8"))["files"]
    actual = hash_shared(root)
    problems = []
    for name, digest in expected.items():
        if name not in actual:
            problems.append(f"缺失：{name}")
        elif actual[name] != digest:
            problems.append(f"被修改：{name}")
    for name in actual:
        if name not in expected:
            problems.append(f"新增（未登记）：{name}")
    return problems


def require_intact(root: Path | None = None, strict: bool = True) -> None:
    problems = check(root)
    if not problems:
        return
    message = "共享代码自检未通过：\n  " + "\n  ".join(problems) + (
        "\n\n如果你没有修改共享代码，说明包不完整，请联系 E0 负责人。\n"
        "如果你改过，请恢复原文件——改过的结果与其他人不可比。")
    if strict:
        raise RuntimeError(message)
    print("[!] " + message)


if __name__ == "__main__":
    for problem in check():
        print(problem)
    print("OK" if not check() else "FAILED")
