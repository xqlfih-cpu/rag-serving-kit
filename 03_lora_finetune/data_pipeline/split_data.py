from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def split_anti_leakage(
    records: list[dict[str, Any]],
    train_size: int = 800,
    val_size: int = 100,
    test_size: int = 100,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Stratified anti-leakage splitter:
    1. Enforces ZERO exact/normalized content_hash overlap across train/val/test.
    2. Stratifies by category so val and test match the 8-category distribution.
    3. Reports group/template coverage and guarantees hard assertions before saving.
    """
    total_needed = train_size + val_size + test_size
    if len(records) < total_needed:
        raise ValueError(f"Need at least {total_needed} unique records, got {len(records)}")

    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cat[str(rec["category"])].append(rec)

    categories = sorted(by_cat.keys())
    for cat in categories:
        rng.shuffle(by_cat[cat])

    # Compute per-category quotas for val and test proportionally
    total_avail = len(records)
    val_out: list[dict[str, Any]] = []
    test_out: list[dict[str, Any]] = []
    remainder: list[dict[str, Any]] = []

    val_quotas: dict[str, int] = {}
    test_quotas: dict[str, int] = {}
    for cat in categories:
        frac = len(by_cat[cat]) / total_avail
        val_quotas[cat] = max(1, round(val_size * frac))
        test_quotas[cat] = max(1, round(test_size * frac))

    def _adjust_quotas(quotas: dict[str, int], target: int) -> None:
        while sum(quotas.values()) > target:
            c = max(quotas, key=lambda k: quotas[k])
            if quotas[c] > 1:
                quotas[c] -= 1
            else:
                break
        while sum(quotas.values()) < target:
            c = max(categories, key=lambda k: len(by_cat[k]) - quotas[k])
            quotas[c] += 1

    _adjust_quotas(val_quotas, val_size)
    _adjust_quotas(test_quotas, test_size)

    for cat in categories:
        bucket = by_cat[cat]
        vq = min(val_quotas[cat], len(bucket))
        tq = min(test_quotas[cat], max(0, len(bucket) - vq))
        val_out.extend(bucket[:vq])
        test_out.extend(bucket[vq : vq + tq])
        remainder.extend(bucket[vq + tq :])

    rng.shuffle(remainder)
    train_out = remainder[:train_size]
    rng.shuffle(train_out)
    rng.shuffle(val_out)
    rng.shuffle(test_out)

    # Hard anti-leakage assertions
    h_train = {r["content_hash"] for r in train_out}
    h_val = {r["content_hash"] for r in val_out}
    h_test = {r["content_hash"] for r in test_out}

    overlap_tv = h_train & h_val
    overlap_tt = h_train & h_test
    overlap_vt = h_val & h_test
    if overlap_tv or overlap_tt or overlap_vt:
        raise AssertionError(
            f"Data leakage detected! train∩val={len(overlap_tv)}, "
            f"train∩test={len(overlap_tt)}, val∩test={len(overlap_vt)}"
        )

    audit = {
        "seed": seed,
        "counts": {"train": len(train_out), "val": len(val_out), "test": len(test_out)},
        "hash_overlap": {
            "train_val": len(overlap_tv),
            "train_test": len(overlap_tt),
            "val_test": len(overlap_vt),
        },
        "category_distribution": {
            "train": dict(Counter(r["category"] for r in train_out)),
            "val": dict(Counter(r["category"] for r in val_out)),
            "test": dict(Counter(r["category"] for r in test_out)),
        },
        "compliant_ratio": {
            "train": round(sum(1 for r in train_out if r["is_compliant"]) / max(1, len(train_out)), 3),
            "val": round(sum(1 for r in val_out if r["is_compliant"]) / max(1, len(val_out)), 3),
            "test": round(sum(1 for r in test_out if r["is_compliant"]) / max(1, len(test_out)), 3),
        },
    }
    return train_out, val_out, test_out, audit


def _to_alpaca_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "instruction": rec["instruction"],
        "input": rec["input"],
        "output": rec["output"],
        "system": rec["system"],
    }


def write_splits(
    data_dir: Path,
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    test: list[dict[str, Any]],
    audit: dict[str, Any],
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    # Full metadata JSONL (for evaluation & traceability)
    for name, rows in (("train.jsonl", train), ("val.jsonl", val), ("test.jsonl", test)):
        with (data_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # LLaMA-Factory standard Alpaca JSON files
    for name, rows in (("labor_clause_train.json", train), ("labor_clause_val.json", val)):
        (data_dir / name).write_text(
            json.dumps([_to_alpaca_record(r) for r in rows], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    dataset_info = {
        "labor_clause_train": {
            "file_name": "labor_clause_train.json",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
            },
        },
        "labor_clause_val": {
            "file_name": "labor_clause_val.json",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
            },
        },
    }
    (data_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (data_dir / "split_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Anti-leakage 800/100/100 split & LLaMA-Factory export.")
    default_data_dir = Path(__file__).resolve().parent.parent / "data"
    parser.add_argument("--input", type=Path, default=default_data_dir / "all_validated.jsonl")
    parser.add_argument("--out-dir", type=Path, default=default_data_dir)
    parser.add_argument("--train-size", type=int, default=800)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train, val, test, audit = split_anti_leakage(
        records,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    write_splits(args.out_dir, train, val, test, audit)
    print(f"[OK] Split complete: train={len(train)}, val={len(val)}, test={len(test)}")
    print(f"     hash_overlap={audit['hash_overlap']} (ZERO LEAKAGE VERIFIED)")
    print(f"     LLaMA-Factory dataset_info.json -> {args.out_dir / 'dataset_info.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
