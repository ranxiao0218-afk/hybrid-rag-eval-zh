"""Small Chinese retrieval set. Relevance labels are never passed to the encoder."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "7999e1d3359715c523056ef9478215996d62a620"
MODEL = "BAAI/bge-small-zh-v1.5"
PREFIX = "为这个句子生成表示以用于检索相关文章："


def rows(name):
    for line in (ROOT / "data" / name).read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield line.split("\t")


def load():
    docs, queries = {}, {}
    for key, text in rows("passages.tsv"):
        if key in docs or not text.strip():
            raise ValueError("invalid passage")
        docs[key] = text
    for key, group, text, labels in rows("queries.tsv"):
        gold = {}
        for pair in labels.split():
            doc, grade = pair.split(":")
            if doc not in docs or doc in gold or grade not in ("1", "2"):
                raise ValueError(f"invalid judgment in {key}")
            gold[doc] = int(grade)
        if not gold or key in queries or not text.strip():
            raise ValueError("invalid query")
        queries[key] = {"text": text, "group": group, "gold": gold}
    return docs, queries


def inputs(docs, queries):
    return {
        "model": MODEL,
        "revision": REVISION,
        "prefix": PREFIX,
        "passages": docs,
        "queries": {k: v["text"] for k, v in queries.items()},
    }
