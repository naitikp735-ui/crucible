"""Evaluate base vs base+adapter on prompts (loads each model once)."""
import argparse
import json
import sys
import traceback

PREFIX = "@@C@@ "


def emit(obj):
    sys.stdout.write(PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def build_eval_messages(item):
    """Accept a plain prompt string or {prompt, system}, keeping the system message."""
    if isinstance(item, dict):
        prompt = str(item.get("prompt") or "")
        system = str(item.get("system") or "").strip()
    else:
        prompt, system = str(item or ""), ""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def render_eval_prompt(tokenizer, messages):
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--prompts", required=True,
                    help="JSON list of prompt strings or {prompt, system} objects")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    def run_all(items, model_path, adapter_path):
        model, tokenizer = load(model_path, adapter_path=adapter_path)
        sampler = make_sampler(temp=args.temperature)
        replies = []
        for item in items:
            prompt = render_eval_prompt(tokenizer, build_eval_messages(item))
            text = "".join(
                r.text for r in stream_generate(
                    model, tokenizer, prompt, max_tokens=args.max_tokens, sampler=sampler)
                if r.text)
            replies.append(text.strip())
        return replies

    try:
        items = json.loads(args.prompts)
        if not isinstance(items, list) or not items:
            raise ValueError("prompts must be a non-empty list")
        emit({"event": "stage", "stage": "base"})
        base = run_all(items, args.model, None)
        emit({"event": "stage", "stage": "adapter"})
        adapter = run_all(items, args.model, args.adapter_path)
        emit({"event": "done", "base": base, "adapter": adapter})
    except Exception as e:
        traceback.print_exc()
        emit({"event": "error", "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
