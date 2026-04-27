import argparse
import json
import re
from typing import Any, Dict, List

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from chunker import build_chunks


def _slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-") or "unknown"


def _load_standards(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Parsed standards JSON must be a list")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed and ingest BIS chunks into ChromaDB")
    parser.add_argument("--input", default="data/standards_parsed.json", help="Parsed standards JSON")
    parser.add_argument("--chroma-path", default="./chroma_db", help="Chroma persistent path")
    parser.add_argument("--collection", default="bis_standards", help="Chroma collection name")
    parser.add_argument("--model", default="BAAI/bge-large-en-v1.5", help="SentenceTransformer model")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument("--reset", action="store_true", help="Delete and recreate collection")
    args = parser.parse_args()

    standards = _load_standards(args.input)
    chunks = build_chunks(standards)
    if not chunks:
        raise RuntimeError("No chunks produced. Check parser output.")

    print(f"Loaded {len(standards)} standards")
    print(f"Prepared {len(chunks)} chunks")

    model = SentenceTransformer(args.model)

    documents = [c["text"] for c in chunks]
    metadatas = [{k: v for k, v in c.items() if k != "text"} for c in chunks]

    ids: List[str] = []
    for idx, meta in enumerate(metadatas):
        sid = _slugify(str(meta.get("standard_id", "std")))
        chunk_type = _slugify(str(meta.get("chunk_type", "chunk")))
        cidx = int(meta.get("chunk_index", 0))
        ids.append(f"{sid}-{chunk_type}-{cidx}-{idx}")

    print("Embedding chunks...")
    embeddings = model.encode(
        documents,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    client = chromadb.PersistentClient(path=args.chroma_path)
    if args.reset:
        try:
            client.delete_collection(name=args.collection)
            print(f"Deleted existing collection: {args.collection}")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=args.collection,
        metadata={"hnsw:space": "cosine"},
    )

    write_batch = 512
    for start in tqdm(range(0, len(documents), write_batch), desc="Writing to Chroma"):
        end = start + write_batch
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end].tolist(),
            metadatas=metadatas[start:end],
        )

    print("Ingestion complete")


if __name__ == "__main__":
    main()
