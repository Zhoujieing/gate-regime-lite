"""One prompt/data definition shared by the repaired experiments."""
import json
from pathlib import Path


def load_pairs(cfg, subtask="qa", n_pairs=0):
    if n_pairs < 0:
        raise ValueError("n_pairs must be >=0 (0 means all)")
    base = Path(cfg["halueval_path"])
    path = base if subtask == "qa" else base.with_name(f"{subtask}_data.json")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    pairs = []
    for i, rec in enumerate(records[:n_pairs or None]):
        if subtask == "qa":
            c, h = rec.get("right_answer"), rec.get("hallucinated_answer")
            question = rec.get("question", "")
            knowledge = rec.get("knowledge", "")
            prompt = f"Knowledge: {knowledge}\nQuestion: {question}" if knowledge else question
        elif subtask == "dialogue":
            c, h = rec.get("right_response"), rec.get("hallucinated_response")
            prompt = rec.get("dialogue_history", "")
            if rec.get("knowledge"):
                prompt = f"Knowledge: {rec['knowledge']}\nDialogue: {prompt}"
        elif subtask == "summarization":
            c, h = rec.get("right_summary"), rec.get("hallucinated_summary")
            prompt = rec.get("document", "")
        else:
            raise ValueError(subtask)
        if not isinstance(prompt, str):
            prompt = json.dumps(prompt, ensure_ascii=False)
        if not c or not h:
            raise ValueError(f"missing paired answers at source row {i}")
        pairs.append({"pair_id": f"{subtask}-{i}", "prompt": prompt,
                      "correct": c, "hallucinated": h})
    if not pairs:
        raise ValueError("no pairs")
    return pairs, path
