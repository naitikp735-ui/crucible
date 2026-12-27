"""Dataset parsing, validation, splitting and token planning (pure functions)."""
import csv
import io
import json
import random

PROMPT_KEYS = ("prompt", "question", "instruction", "input")
COMPLETION_KEYS = ("completion", "answer", "output", "response")
SYSTEM_KEYS = ("system", "system_prompt")


def _clean(v):
    return str(v if v is not None else "").strip()


def _valid_message(m):
    return (
        isinstance(m, dict)
        and m.get("role") in ("system", "user", "assistant")
        and _clean(m.get("content")) != ""
    )


def _normalize_obj(obj):
    """Return (messages, state) where state is 'ok' | 'empty' | 'invalid'."""
    if not isinstance(obj, dict):
        return None, "invalid"
    msgs = obj.get("messages")
    if isinstance(msgs, list):
        if not msgs:
            return None, "empty"
        cleaned, empty = [], False
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
                return None, "invalid"
            content = _clean(m.get("content"))
            if not content:
                empty = True
            cleaned.append({"role": m["role"], "content": content})
        if empty:
            return None, "empty"
        roles = {m["role"] for m in cleaned}
        if "user" not in roles or "assistant" not in roles:
            return None, "invalid"
        return cleaned, "ok"
    # prompt/completion style pairs (skip prompt/completion overlapping output/answer keys)
    for pk in PROMPT_KEYS:
        if pk not in obj:
            continue
        for ck in COMPLETION_KEYS:
            if ck == pk or ck not in obj:
                continue
            p, c = _clean(obj.get(pk)), _clean(obj.get(ck))
            if not p or not c:
                return None, "empty"
            system = next((_clean(obj.get(k)) for k in SYSTEM_KEYS if _clean(obj.get(k))), "")
            head = [{"role": "system", "content": system}] if system else []
            if pk == "instruction" and _clean(obj.get("input")):
                extra = [{"role": "user", "content": f"{p}\n{_clean(obj.get('input'))}"}]
            else:
                extra = [{"role": "user", "content": p}]
            return head + extra + [{"role": "assistant", "content": c}], "ok"
    return None, "invalid"


def _canonical(messages):
    return json.dumps(messages, ensure_ascii=False, sort_keys=True)


def parse_dataset_text(text, filename="", prompt_col=None, completion_col=None, system_col=None):
    """Parse JSONL or CSV text into normalized chat examples + a validation report."""
    is_csv = filename.lower().endswith(".csv") or (
        prompt_col and completion_col and not filename.lower().endswith(".jsonl")
    )
    examples, seen = [], set()
    report = {"total": 0, "valid": 0, "with_system": 0, "dropped_empty": 0,
              "dropped_invalid": 0, "dropped_duplicates": 0}

    def add(obj):
        report["total"] += 1
        messages, state = _normalize_obj(obj)
        if state == "empty":
            report["dropped_empty"] += 1
            return
        if state != "ok":
            report["dropped_invalid"] += 1
            return
        key = _canonical(messages)
        if key in seen:
            report["dropped_duplicates"] += 1
            return
        seen.add(key)
        examples.append({"messages": messages})
        report["valid"] += 1
        if any(m["role"] == "system" for m in messages):
            report["with_system"] += 1

    if is_csv:
        reader = csv.DictReader(io.StringIO(text))
        cols = reader.fieldnames or []
        pcol, ccol = prompt_col, completion_col
        if not (pcol and ccol):
            for pk in PROMPT_KEYS:
                for ck in COMPLETION_KEYS:
                    if pk in cols and ck in cols and pk != ck:
                        pcol, ccol = pk, ck
                        break
                if pcol:
                    break
        if not (pcol and ccol):
            raise ValueError("CSV needs a prompt/question column and a completion/answer column")
        scol = system_col
        if scol:
            if scol not in cols:
                raise ValueError(f"CSV system column '{scol}' not found")
        else:
            scol = next((k for k in SYSTEM_KEYS if k in cols), None)
        for row in reader:
            obj = {pcol: row.get(pcol), ccol: row.get(ccol)}
            if scol:
                obj["system"] = row.get(scol)
            add(obj)
    else:
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                report["total"] += 1
                report["dropped_invalid"] += 1
                continue
            add(obj)
    return examples, report


def split_examples(examples, valid_ratio=0.1, seed=0):
    if len(examples) < 2:
        return list(examples), []
    n_valid = max(1, int(round(len(examples) * valid_ratio)))
    n_valid = min(n_valid, len(examples) - 1)
    rng = random.Random(seed)
    valid_idx = set(rng.sample(range(len(examples)), n_valid))
    train = [e for i, e in enumerate(examples) if i not in valid_idx]
    valid = [e for i, e in enumerate(examples) if i in valid_idx]
    return train, valid


def count_tokens(messages, tokenizer):
    if tokenizer is None:
        text = " ".join(m["content"] for m in messages)
        return len(text.split())
    try:
        toks = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False)
    except TypeError:
        toks = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False).split()
    return len(toks)


def _sample_preview(example):
    masked = "\n".join(f"{m['role']}: {m['content']}" for m in example["messages"]
                       if m["role"] != "assistant")
    trained = "\n".join(f"{m['role']}: {m['content']}" for m in example["messages"]
                        if m["role"] == "assistant")
    system = next((m["content"] for m in example["messages"] if m["role"] == "system"), "")
    return {"masked": masked, "trained": trained, "system": system}


def plan_dataset(examples, tokenizer, max_seq_length, valid_ratio=0.1, seed=0, max_samples=3):
    """Filter oversized rows, split, and build stats + sample previews."""
    used, oversized = [], 0
    for e in examples:
        if count_tokens(e["messages"], tokenizer) > max_seq_length:
            oversized += 1
        else:
            used.append(e)
    train, valid = split_examples(used, valid_ratio=valid_ratio, seed=seed)
    samples = [_sample_preview(e) for e in used[:max_samples]]
    stats = {
        "rows_in": len(examples),
        "used": len(used),
        "oversized": oversized,
        "train_rows": len(train),
        "valid_rows": len(valid),
        "with_system": sum(1 for e in used
                           if any(m["role"] == "system" for m in e["messages"])),
    }
    return {"train": train, "valid": valid, "samples": samples, "stats": stats}
