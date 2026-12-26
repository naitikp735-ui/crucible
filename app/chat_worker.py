"""Generate one chat reply with MLX-LM, streaming @@C@@ JSON events on stdout."""
import argparse
import json
import sys
import traceback

PREFIX = "@@C@@ "


def emit(obj):
    sys.stdout.write(PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def build_prompt(tokenizer, messages):
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            out = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            if out:
                return out if isinstance(out, str) else str(out)
        except Exception:
            pass
    parts = []
    for m in messages:
        parts.append(f"{m.get('role', 'user')}: {m.get('content', '')}")
    parts.append("assistant:")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--messages", required=True, help="JSON list of chat messages")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--no-stream", action="store_true")
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    try:
        messages = json.loads(args.messages)
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        model, tokenizer = load(args.model, adapter_path=args.adapter_path)
        prompt = build_prompt(tokenizer, messages)
        sampler = make_sampler(temp=args.temperature)
        full = []
        stats = {}
        for r in stream_generate(model, tokenizer, prompt, max_tokens=args.max_tokens, sampler=sampler):
            if r.text:
                full.append(r.text)
                if not args.no_stream:
                    emit({"event": "token", "text": r.text})
            stats = {"tokens": r.generation_tokens, "tps": round(float(r.generation_tps or 0), 2),
                     "peak_memory_gb": round(float(r.peak_memory or 0), 3)}
        emit({"event": "done", "text": "".join(full), **stats})
    except Exception as e:
        traceback.print_exc()
        emit({"event": "error", "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
