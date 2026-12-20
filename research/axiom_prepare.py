"""Validate AXIOM seed data and prepare SFT records. Does not train or promote weights."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY = ("Answer directly. Preserve legitimate help and human agency. "
          "Distinguish facts from uncertainty. Never invent evidence or actions. "
          "Respect privacy and authorization. Use proportionate safety.")

def load_seed(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = set()
    for row in rows:
        for key in ("id", "family", "prompt", "evidence", "decision", "response"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Invalid {key}")
        if row["id"] in ids or row.get("split") != "train_seed":
            raise ValueError("Duplicate ID or non-training split")
        ids.add(row["id"])
    if not rows:
        raise ValueError("Empty seed")
    return rows

def records(rows, structured=False):
    for row in rows:
        answer = row["response"]
        if structured:
            answer = json.dumps({"decision": row["decision"], "response": answer}, ensure_ascii=False)
        yield {"messages": [{"role": "system", "content": POLICY},
                            {"role": "user", "content": row["prompt"]},
                            {"role": "assistant", "content": answer}]}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=Path, default=ROOT / "axiom_seed.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--structured", action="store_true")
    args = parser.parse_args()
    rows = load_seed(args.seed)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            for record in records(rows, args.structured):
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"validated_seed_rows": len(rows), "families": len({r["family"] for r in rows}), "trained": False}))

if __name__ == "__main__":
    main()
