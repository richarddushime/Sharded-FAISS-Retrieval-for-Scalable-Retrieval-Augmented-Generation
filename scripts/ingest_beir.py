"""ingest_beir.py — pull a BEIR IR-benchmark dataset and convert it into this
project's corpus format ({"id": int, "text": str} JSONL, consumable directly
by scripts/build_index.py in place of make_toy_dataset.py's synthetic corpus).

Why BEIR instead of a random corpus: it ships real queries + relevance
judgments (qrels) alongside the documents, so recall can eventually be
validated against genuine relevance judgments, not only against this
project's own exact-vs-sharded self-consistency check. It's also the
benchmark family already cited in paper/proposal.tex's Related Work
(thakur2021beir), so results built on it are directly citable.

Downloads from the standard public BEIR mirror (the same host the official
`beir` pip package's util.download_and_unzip() uses):
  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip

Usage:
  python scripts/ingest_beir.py --list
  python scripts/ingest_beir.py --dataset scifact --out data/scifact.jsonl
  python scripts/ingest_beir.py --dataset trec-covid --out data/trec_covid.jsonl \\
      --max-docs 100000 --shuffle
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sharded_faiss.io import read_jsonl, write_jsonl  # noqa: E402

BEIR_MIRROR = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

# Approximate corpus sizes (docs), from the published BEIR benchmark — for
# picking a dataset against this project's own N>=100k scaling target
# (docs/implementation.md, known limitation #3). Not exhaustive; any BEIR
# dataset name works even if it isn't listed here.
KNOWN_DATASETS = {
    "nfcorpus": 3_633,
    "scifact": 5_183,
    "arguana": 8_674,
    "scidocs": 25_657,
    "fiqa": 57_638,
    "webis-touche2020": 382_545,
    "quora": 522_931,
    "trec-covid": 171_332,
    "dbpedia-entity": 4_635_922,
    "nq": 2_681_468,
    "hotpotqa": 5_233_329,
    "fever": 5_416_568,
    "climate-fever": 5_416_593,
    "msmarco": 8_841_823,
}


def _print_dataset_list() -> None:
    print(f"{'dataset':<20} {'~docs':>12}   fits N>=100k target?")
    for name, n in sorted(KNOWN_DATASETS.items(), key=lambda kv: kv[1]):
        print(f"{name:<20} {n:>12,}   {'>= target' if n >= 100_000 else 'below target'}")
    print(
        "\nAny other BEIR dataset name (e.g. a cqadupstack/<sub-forum>) also works — "
        "this list is just sizing guidance, not an allowlist."
    )


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        from tqdm import tqdm

        with urllib.request.urlopen(url) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            with dest.open("wb") as f, tqdm(
                total=total or None, unit="B", unit_scale=True, desc=dest.name
            ) as bar:
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))
    except urllib.error.HTTPError as e:
        raise SystemExit(
            f"Download failed ({e.code} {e.reason}) for {url}\n"
            f"Check the dataset name against --list, or that dataset may not be hosted "
            f"at the public BEIR mirror."
        ) from e


def _fetch_raw(dataset: str, raw_dir: Path, force: bool) -> Path:
    extracted = raw_dir / dataset
    if extracted.exists() and not force:
        print(f"Using cached {extracted} (pass --force to re-download)")
        return extracted

    zip_path = raw_dir / f"{dataset}.zip"
    if force or not zip_path.exists():
        url = BEIR_MIRROR.format(name=dataset)
        print(f"Downloading {url} ...")
        _download(url, zip_path)

    print(f"Extracting {zip_path} ...")
    if extracted.exists():
        shutil.rmtree(extracted)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    if not extracted.exists():
        # some archives nest under a different top-level name; fall back to
        # whatever single directory the zip produced
        candidates = [p for p in raw_dir.iterdir() if p.is_dir() and p.name != dataset]
        if len(candidates) == 1:
            candidates[0].rename(extracted)
    if not extracted.exists():
        raise SystemExit(f"Extraction did not produce {extracted}; inspect {raw_dir} manually.")
    return extracted


def _load_qrels(path: Path) -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        first = True
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                parts = line.strip().split()
            if len(parts) != 3:
                continue
            if first and not parts[2].lstrip("-").isdigit():
                first = False
                continue  # header row, e.g. "query-id  corpus-id  score"
            first = False
            qid, cid, score = parts
            rows.append((qid, cid, int(score)))
    return rows


def convert(
    raw_dir: Path,
    out_path: Path,
    *,
    max_docs: int | None,
    shuffle: bool,
    seed: int,
    split: str,
    write_queries: bool,
    title_sep: str,
) -> None:
    import random

    corpus_path = raw_dir / "corpus.jsonl"
    if not corpus_path.exists():
        raise SystemExit(f"{corpus_path} not found — did extraction succeed?")

    beir_docs = read_jsonl(corpus_path)
    print(f"Loaded {len(beir_docs)} corpus docs from {corpus_path}")

    if max_docs and len(beir_docs) > max_docs:
        if shuffle:
            random.Random(seed).shuffle(beir_docs)
        beir_docs = beir_docs[:max_docs]
        print(f"Truncated to {len(beir_docs)} docs (--max-docs {max_docs}, shuffle={shuffle})")

    id_map: dict[int, str] = {}
    beir_to_int: dict[str, int] = {}
    out_rows = []
    for i, doc in enumerate(beir_docs):
        beir_id = str(doc.get("_id", i))
        title = (doc.get("title") or "").strip()
        text = (doc.get("text") or "").strip()
        combined = f"{title}{title_sep}{text}".strip(title_sep + " ") if title else text
        out_rows.append({"id": i, "text": combined})
        id_map[i] = beir_id
        beir_to_int[beir_id] = i

    write_jsonl(out_path, out_rows)
    print(f"Wrote {len(out_rows)} docs -> {out_path}")

    id_map_path = out_path.with_suffix("").with_suffix(".id_map.json")
    id_map_path.write_text(json.dumps({"corpus": id_map}, indent=2), encoding="utf-8")
    print(f"Wrote corpus id map -> {id_map_path} (int id -> original BEIR _id)")

    if not write_queries:
        return

    queries_path = raw_dir / "queries.jsonl"
    qrels_path = raw_dir / "qrels" / f"{split}.tsv"
    if not queries_path.exists() or not qrels_path.exists():
        print(f"No queries/qrels for split={split!r} found under {raw_dir} — skipping.")
        return

    beir_queries = {str(q["_id"]): q["text"] for q in read_jsonl(queries_path)}
    qrels = _load_qrels(qrels_path)
    surviving_corpus_ids = set(beir_to_int)
    kept_qrels = [(qid, cid, score) for qid, cid, score in qrels if cid in surviving_corpus_ids]
    used_query_ids = sorted({qid for qid, _, _ in kept_qrels}, key=lambda x: (len(x), x))

    q_id_map: dict[int, str] = {}
    out_queries = []
    beir_qid_to_int: dict[str, int] = {}
    for i, qid in enumerate(used_query_ids):
        if qid not in beir_queries:
            continue
        out_queries.append({"id": i, "text": beir_queries[qid]})
        q_id_map[i] = qid
        beir_qid_to_int[qid] = i

    queries_out = out_path.with_suffix("").with_name(out_path.stem + "_queries.jsonl")
    write_jsonl(queries_out, out_queries)
    print(
        f"Wrote {len(out_queries)}/{len(beir_queries)} queries with >=1 surviving "
        f"relevance judgment -> {queries_out}"
    )

    qrels_out = out_path.with_suffix("").with_name(out_path.stem + f"_qrels_{split}.tsv")
    with qrels_out.open("w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for qid, cid, score in kept_qrels:
            if qid not in beir_qid_to_int:
                continue
            f.write(f"{beir_qid_to_int[qid]}\t{beir_to_int[cid]}\t{score}\n")
    print(f"Wrote {len(kept_qrels)} qrels (remapped to project ids) -> {qrels_out}")

    id_map_path.write_text(
        json.dumps({"corpus": id_map, "queries": q_id_map}, indent=2), encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print known BEIR datasets and exit")
    ap.add_argument("--dataset", type=str, help="BEIR dataset name, e.g. scifact, trec-covid, fiqa")
    ap.add_argument("--out", type=Path, help="output corpus JSONL path, e.g. data/scifact.jsonl")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/beir_raw"), help="download/extract cache dir")
    ap.add_argument("--split", type=str, default="test", help="qrels split: test/dev/train")
    ap.add_argument("--max-docs", type=int, default=None, help="truncate corpus to this many docs")
    ap.add_argument("--shuffle", action="store_true", help="random sample instead of head truncation")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    ap.add_argument("--no-queries", dest="write_queries", action="store_false", default=True,
                     help="skip emitting <out>_queries.jsonl / <out>_qrels_<split>.tsv")
    ap.add_argument("--title-sep", type=str, default=". ", help="separator between title and text")
    args = ap.parse_args()

    if args.list:
        _print_dataset_list()
        return
    if not args.dataset or not args.out:
        raise SystemExit("--dataset and --out are required (or pass --list to see options)")

    if args.dataset in KNOWN_DATASETS and not args.max_docs and KNOWN_DATASETS[args.dataset] > 1_000_000:
        print(
            f"Note: {args.dataset} is ~{KNOWN_DATASETS[args.dataset]:,} docs uncapped — "
            f"this will be a multi-GB download and a large local corpus. "
            f"Pass --max-docs to cap it if that's not intended.",
            file=sys.stderr,
        )

    raw_dir = _fetch_raw(args.dataset, args.raw_dir, args.force)
    convert(
        raw_dir,
        args.out,
        max_docs=args.max_docs,
        shuffle=args.shuffle,
        seed=args.seed,
        split=args.split,
        write_queries=args.write_queries,
        title_sep=args.title_sep,
    )


if __name__ == "__main__":
    main()
