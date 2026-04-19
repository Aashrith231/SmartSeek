"""
CLI: index a folder of .txt files into a FAISS index, or search with natural language.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_NAME = "vectors.faiss"
META_NAME = "metadata.json"


def _normalize(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (v / norms).astype(np.float32)


def collect_txt_files(root: Path) -> list[Path]:
    files = sorted(root.rglob("*.txt"))
    return [p for p in files if p.is_file()]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def cmd_index(args: argparse.Namespace) -> int:
    root = Path(args.folder).resolve()
    if not root.is_dir():
        print(f"Not a directory: {root}", file=sys.stderr)
        return 1

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = collect_txt_files(root)
    if not paths:
        print(f"No .txt files under {root}", file=sys.stderr)
        return 1

    texts = []
    kept_paths: list[str] = []
    for p in paths:
        t = read_text(p)
        if not t:
            continue
        texts.append(t)
        kept_paths.append(str(p))

    if not texts:
        print("All text files were empty; nothing to index.", file=sys.stderr)
        return 1

    print(f"Loading model {args.model!r} ...")
    model = SentenceTransformer(args.model, device=args.device)

    print(f"Encoding {len(texts)} document(s) ...")
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    embeddings = _normalize(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path = out_dir / INDEX_NAME
    meta_path = out_dir / META_NAME

    faiss.write_index(index, str(index_path))
    payload = {
        "model": args.model,
        "paths": kept_paths,
        "dim": dim,
        "count": len(kept_paths),
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Wrote FAISS index: {index_path}")
    print(f"Wrote metadata:   {meta_path}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    index_dir = Path(args.index_dir).resolve()
    index_path = index_dir / INDEX_NAME
    meta_path = index_dir / META_NAME

    if not index_path.is_file() or not meta_path.is_file():
        print(
            f"Missing index. Run: python main.py index <folder> --out {index_dir}",
            file=sys.stderr,
        )
        return 1

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_name = meta.get("model", DEFAULT_MODEL)
    paths: list[str] = meta["paths"]

    print(f"Loading model {model_name!r} ...")
    model = SentenceTransformer(model_name, device=args.device)

    index = faiss.read_index(str(index_path))
    q = model.encode(
        [args.query],
        convert_to_numpy=True,
    )
    q = np.asarray(q, dtype=np.float32)
    q = _normalize(q)

    k = min(args.top_k, len(paths))
    scores, indices = index.search(q, k)

    print()
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        if idx < 0:
            continue
        path = paths[idx]
        print(f"{rank}. score={score:.4f}  {path}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Index text files with local embeddings and search with FAISS.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Embed all .txt files under a folder")
    p_index.add_argument("folder", help="Root folder to scan for *.txt")
    p_index.add_argument(
        "--out",
        default=".smartseek_index",
        help="Directory to store FAISS index and metadata (default: .smartseek_index)",
    )
    p_index.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model id")
    p_index.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Encoding batch size",
    )
    p_index.add_argument(
        "--device",
        default=None,
        help="torch device, e.g. cuda or cpu (default: auto)",
    )
    p_index.set_defaults(func=cmd_index)

    p_search = sub.add_parser("search", help="Query the index")
    p_search.add_argument("query", help="Natural language search query")
    p_search.add_argument(
        "--index-dir",
        default=".smartseek_index",
        help="Directory with index from `index` (default: .smartseek_index)",
    )
    p_search.add_argument("--top-k", type=int, default=5, help="Number of results")
    p_search.add_argument(
        "--device",
        default=None,
        help="torch device, e.g. cuda or cpu (default: auto)",
    )
    p_search.set_defaults(func=cmd_search)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
