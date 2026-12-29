"""Dataset parsing, validation, splitting and token planning (pure functions)."""
import csv
import io
import json
import random
import re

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


def _check_roles(messages):
    """Validate chat turn order: optional leading system, then user/assistant alternating, ending assistant."""
    seen_system = False
    started = False
    expect = "user"
    for m in messages:
        role = m["role"]
        if role == "system":
            if seen_system or started:
                return False
            seen_system = True
            continue
        if not started:
            if role != "user":
                return False
            started = True
            expect = "assistant"
            continue
        if role != expect:
            return False
        expect = "user" if role == "assistant" else "assistant"
    return started and expect == "user"


def _normalize_obj(obj):
    """Return (example, state) where state is 'ok' | 'empty' | 'invalid'."""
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
        if not _check_roles(cleaned):
            return None, "invalid"
        return {"messages": cleaned}, "ok"
    # Preference pair (used by ORPO / DPO): prompt + chosen + rejected.
    prompt = _clean(obj.get("prompt") if obj.get("prompt") is not None else obj.get("question"))
    chosen, rejected = _clean(obj.get("chosen")), _clean(obj.get("rejected"))
    if chosen or rejected:
        if not prompt or not chosen or not rejected:
            return None, "empty"
        system = next((_clean(obj.get(k)) for k in SYSTEM_KEYS if _clean(obj.get(k))), "")
        head = [{"role": "system", "content": system}] if system else []
        example = {"messages": head + [{"role": "user", "content": prompt},
                                       {"role": "assistant", "content": chosen}],
                   "rejected": rejected, "preference": True}
        return example, "ok"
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
            return {"messages": head + extra + [{"role": "assistant", "content": c}]}, "ok"
    return None, "invalid"


def _canonical(example):
    return json.dumps(example, ensure_ascii=False, sort_keys=True)


def parse_dataset_text(text, filename="", prompt_col=None, completion_col=None, system_col=None):
    """Parse JSONL or CSV text into normalized chat examples + a validation report."""
    is_csv = filename.lower().endswith(".csv") or (
        prompt_col and completion_col and not filename.lower().endswith(".jsonl")
    )
    examples, seen = [], set()
    report = {"total": 0, "valid": 0, "with_system": 0, "multi_turn": 0,
              "preference_rows": 0, "turns_total": 0, "max_turns": 0,
              "dropped_empty": 0, "dropped_invalid": 0, "dropped_duplicates": 0}

    def add(obj):
        report["total"] += 1
        example, state = _normalize_obj(obj)
        if state == "empty":
            report["dropped_empty"] += 1
            return
        if state != "ok":
            report["dropped_invalid"] += 1
            return
        key = _canonical(example)
        if key in seen:
            report["dropped_duplicates"] += 1
            return
        seen.add(key)
        examples.append(example)
        report["valid"] += 1
        msgs = example["messages"]
        user_turns = sum(1 for m in msgs if m["role"] == "user")
        assistant_turns = sum(1 for m in msgs if m["role"] == "assistant")
        report["turns_total"] += user_turns + assistant_turns
        report["max_turns"] = max(report["max_turns"], user_turns + assistant_turns)
        if any(m["role"] == "system" for m in msgs):
            report["with_system"] += 1
        if user_turns > 1 and assistant_turns > 1:
            report["multi_turn"] += 1
        if example.get("rejected"):
            report["preference_rows"] += 1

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
        rej_col = None
        if not (pcol and ccol) and {"prompt", "chosen", "rejected"} <= set(cols):
            pcol, ccol, rej_col = "prompt", "chosen", "rejected"
        if not (pcol and ccol):
            raise ValueError("CSV needs a prompt/question column and a completion/answer column")
        scol = system_col
        if scol:
            if scol not in cols:
                raise ValueError(f"CSV system column '{scol}' not found")
        else:
            scol = next((k for k in SYSTEM_KEYS if k in cols), None)
        if rej_col is None and {"prompt", "chosen", "rejected"} <= set(cols) and pcol == "prompt":
            ccol, rej_col = "chosen", "rejected"
        for row in reader:
            obj = {pcol: row.get(pcol), ccol: row.get(ccol)}
            if scol:
                obj["system"] = row.get(scol)
            if rej_col:
                obj["rejected"] = row.get(rej_col)
            add(obj)
    else:
        # Accept a pasted JSON array of conversations as well as JSONL.
        stripped = text.strip()
        if stripped.startswith("["):
            try:
                arr = json.loads(stripped)
                if isinstance(arr, list):
                    for obj in arr:
                        add(obj)
                    return examples, report
            except json.JSONDecodeError:
                pass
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
    """Truthful preview of what the installed mlx-lm ChatDataset trains and masks.

    With mask_prompt=True (which Crucible always uses), ChatDataset masks every
    turn before the final assistant message. For multi-turn rows that means
    earlier assistant replies are masked too, not trained.
    """
    msgs = example["messages"]
    assistant_idxs = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    trained_idx = assistant_idxs[-1] if assistant_idxs else -1
    segments = [{"role": m["role"], "content": m["content"],
                 "trained": i == trained_idx, "masked": i != trained_idx}
                for i, m in enumerate(msgs)]
    # Only the final assistant message is trained; everything before it is masked.
    masked = "\n".join(f"{m['role']}: {m['content']}" for i, m in enumerate(msgs)
                       if i < trained_idx)
    trained = "\n".join(f"{m['role']}: {m['content']}" for i, m in enumerate(msgs) if i == trained_idx)
    system = next((m["content"] for m in msgs if m["role"] == "system"), "")
    user_turns = sum(1 for m in msgs if m["role"] == "user")
    multi = user_turns > 1 and len(assistant_idxs) > 1
    out = {
        "masked": masked, "trained": trained, "system": system,
        "messages": segments, "turns": len([m for m in msgs if m["role"] != "system"]),
        "multi_turn": multi, "preference": bool(example.get("rejected")),
    }
    if example.get("rejected"):
        out["rejected"] = example["rejected"]
        out["note"] = "Preference row: chosen answer is trained, rejected answer is used as the negative by ORPO/DPO."
    elif multi:
        out["note"] = ("Multi-turn row: the installed mlx-lm trainer masks all turns except the final "
                       "assistant reply. Earlier questions and answers give context but are not trained.")
    else:
        out["note"] = "Prompt tokens are masked; only the final assistant answer is trained."
    return out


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
    user_turns = [sum(1 for m in e["messages"] if m["role"] == "user") for e in used]
    stats = {
        "rows_in": len(examples),
        "used": len(used),
        "oversized": oversized,
        "train_rows": len(train),
        "valid_rows": len(valid),
        "with_system": sum(1 for e in used
                           if any(m["role"] == "system" for m in e["messages"])),
        "multi_turn": sum(1 for i, e in enumerate(used)
                          if user_turns[i] > 1 and
                          sum(1 for m in e["messages"] if m["role"] == "assistant") > 1),
        "preference_rows": sum(1 for e in used if e.get("rejected")),
        "max_turns": max(user_turns, default=0) * 2,
    }
    return {"train": train, "valid": valid, "samples": samples, "stats": stats}


def preference_row(example):
    """Convert a stored example to the prompt/chosen/rejected shape ORPO/DPO expect."""
    msgs = example.get("messages") or []
    user_content = next((m["content"] for m in msgs if m["role"] == "user"), "")
    system = next((m["content"] for m in msgs if m["role"] == "system"), "")
    chosen = example.get("rejected") and next(
        (m["content"] for m in msgs if m["role"] == "assistant"), "")
    chosen = chosen or ""
    rejected = str(example.get("rejected") or "")
    if not rejected or not chosen or not user_content:
        return None
    prompt = f"System: {system}\n\n{user_content}" if system else user_content
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def preference_rows(examples):
    rows = []
    for e in examples:
        row = preference_row(e)
        if row:
            rows.append(row)
    return rows


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_generated_conversations(text):
    """Parse Data Maker output (JSONL, a JSON array, or fenced JSONL) into validated chat examples."""
    raw = str(text or "").strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    examples, report = parse_dataset_text(raw, "generated.jsonl")
    return examples, report


def parse_conversation_count(raw, default=24):
    """Validate a Data Maker conversation count: any positive whole number."""
    if raw is None or raw == "":
        raw = default
    if isinstance(raw, bool) or (isinstance(raw, float) and not raw.is_integer()):
        raise ValueError("count must be a positive whole number")
    try:
        count = int(raw)
    except (TypeError, ValueError):
        raise ValueError("count must be a positive whole number")
    if count < 1:
        raise ValueError("count must be a positive whole number")
    return count


def data_maker_prompt(documents, examples_text, count=24):
    """Build the copy-paste prompt for turning documents + example chats into varied conversations."""
    return f"""You are helping build a training dataset for a small local assistant.

Read the source documents below and the example conversations. Write {count} NEW conversations
that sound like real users talking to that assistant, using ONLY facts from the documents.

Mix the kinds of conversations roughly like this:
- about 60% direct questions and answers grounded in the documents
- about 20% follow-up questions in the same conversation (multi-turn: user, assistant, user, assistant)
- about 10% questions whose facts are missing from the documents: the assistant must say it does not know
  or that the documents do not say, without inventing facts
- about 10% off-topic requests outside the documents' subject: the assistant politely refuses and steers back
- include a short system prompt in some conversations if the examples do.

Quality rules:
- One new fact or scenario per conversation. Cover different sections of the documents; do not make
  several conversations about the same sentence.
- Paraphrase naturally. Do not copy sentences from the documents or repeat the same answer template.
  No filler like "According to the document..." or "As an AI...".
- Include harder question types too, not just "What is X?": conditions ("what if I cancel?"),
  comparisons, how-to steps, exceptions, and numbers or limits that appear in the documents.
- No near-duplicate conversations: never ask the same thing twice in different words.
- Vary length and wording. Match the tone, language and language mix of the example conversations.
- NEVER invent prices, policies, names, numbers or facts that are not in the documents.

Before answering, check silently: every answer is supported by the documents, every conversation is
distinct, and there are exactly {count} complete conversations. Do not stop early or leave one unfinished.

Output ONLY JSON Lines: one JSON object per line, each with a "messages" array:
  {{"messages":[{{"role":"system","content":"..."}},{{"role":"user","content":"..."}},{{"role":"assistant","content":"..."}}]}}
  Multi-turn rows simply add more user/assistant messages in order. No markdown fences, no commentary.

SOURCE DOCUMENTS:
---
{documents.strip()}
---

EXAMPLE CONVERSATIONS:
---
{examples_text.strip()}
---
"""


def test_question_prompt(dataset_name, examples, count=10, max_rows=30, max_chars=14000):
    """Build a copy-paste prompt asking a chat model for NEW test questions from a saved dataset."""
    lines = []
    used = 0
    for e in examples or []:
        if len(lines) >= max_rows:
            break
        line = json.dumps(e, ensure_ascii=False)
        if used + len(line) + 1 > max_chars:
            if not lines:
                line = line[:max_chars]
            else:
                break
        lines.append(line)
        used += len(line) + 1
    shown = len(lines)
    total = len(examples or [])
    sample = "\n".join(lines) or "(no conversations could be read)"
    return f"""You are writing a held-out test set for a small local assistant that was trained on the conversations below.

Write about {count} NEW test questions a real user would ask this assistant, each with a short expected answer.

Rules:
- Same subject and facts as the training conversations, but NEW questions: do NOT copy or lightly reword any training question, and never repeat a question in different words.
- Spread the questions across different facts and topics from the dataset, not all from one row.
- Mix question types: direct questions, follow-ups, "what if..." conditions, comparisons, how-to steps, and exceptions.
- Match the language mix and tone of the training conversations (keep the same language or mixed style).
- Include 1-2 questions whose answer is NOT covered by the dataset; for those the expected answer says the assistant does not know or cannot find that in its information.
- Keep expected answers short (1-3 sentences), grounded in the training conversations, and never invented.
- Do not ask about the dataset itself or general knowledge unrelated to the subject.

Output ONLY JSON Lines: one JSON object per line, with "prompt" and "expected":
{{"prompt":"...","expected":"..."}}
No markdown fences, no commentary, no numbering.

TRAINING CONVERSATIONS — dataset: {dataset_name} ({shown} of {total} rows shown; do not copy their questions):
---
{sample}
---
"""


def summarize_training_limits():
    return {
        "multi_turn": "Installed mlx-lm masks every turn before the final assistant message on multi-turn rows.",
        "preference": "ORPO and DPO use prompt/chosen/rejected rows via the mlx-lm-lora plug-in; system text is folded into the prompt.",
    }
