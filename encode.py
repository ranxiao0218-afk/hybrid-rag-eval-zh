"""Build a query-by-passage cosine matrix from BGE. Weights stay outside Git."""

import argparse
import json
import torch
import transformers
from transformers import AutoModel, AutoTokenizer
from dataset import MODEL, PREFIX, REVISION, inputs, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", help="local copy of the pinned checkpoint")
    args = parser.parse_args()
    docs, queries = load()
    source = args.local or MODEL
    opts = {"local_files_only": True} if args.local else {"revision": REVISION}
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(source, **opts)
    model = AutoModel.from_pretrained(source, use_safetensors=True, **opts).eval()

    @torch.inference_mode()
    def encode(texts):
        batch = tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        )
        return torch.nn.functional.normalize(
            model(**batch).last_hidden_state[:, 0], dim=-1
        )

    q = encode([PREFIX + row["text"] for row in queries.values()])
    d = encode(list(docs.values()))
    scores = q @ d.T
    matrix = {
        qid: {doc: round(float(value), 7) for doc, value in zip(docs, row)}
        for qid, row in zip(queries, scores)
    }
    print(
        json.dumps(
            {
                "inputs": inputs(docs, queries),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "scores": matrix,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
