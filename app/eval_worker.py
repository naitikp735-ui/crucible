"""Generate model answers for comparison (one model load per mode).

Legacy mode: base vs base+adapter (answer item system prompts).
Triple mode (Test screen): base vs base+system prompt vs trained adapter.
"""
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


def _item_prompt(item):
    if isinstance(item, dict):
        return str(item.get("prompt") or item.get("question") or "")
    return str(item or "")


def _item_system(item):
    return str(item.get("system") or "").strip() if isinstance(item, dict) else ""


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
    ap.add_argument("--triple", action="store_true",
                    help="Compare base, base+system prompt, and trained adapter")
    ap.add_argument("--system", default="", help="System prompt for the prompted/trained columns")
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    def generate(model, tokenizer, messages):
        prompt = render_eval_prompt(tokenizer, messages)
        return "".join(
            r.text for r in stream_generate(
                model, tokenizer, prompt, max_tokens=args.max_tokens, sampler=sampler)
            if r.text).strip()

    try:
        items = json.loads(args.prompts)
        if not isinstance(items, list) or not items:
            raise ValueError("prompts must be a non-empty list")
        sampler = make_sampler(temp=args.temperature)
        emit({"event": "stage", "stage": "base"})
        base_model, base_tokenizer = load(args.model)
        if args.triple:
            default_system = str(args.system or "").strip()
            base_answers, prompted_answers = [], []
            for item in items:
                base_answers.append(generate(base_model, base_tokenizer,
                                             [{"role": "user", "content": _item_prompt(item)}]))
                system = _item_system(item) or default_system
                msgs = []
                if system:
                    msgs.append({"role": "system", "content": system})
                msgs.append({"role": "user", "content": _item_prompt(item)})
                prompted_answers.append(generate(base_model, base_tokenizer, msgs))
            del base_model
            emit({"event": "stage", "stage": "trained"})
            trained_model, trained_tokenizer = load(args.model, adapter_path=args.adapter_path)
            trained_answers = []
            for item in items:
                system = _item_system(item) or default_system
                msgs = []
                if system:
                    msgs.append({"role": "system", "content": system})
                msgs.append({"role": "user", "content": _item_prompt(item)})
                trained_answers.append(generate(trained_model, trained_tokenizer, msgs))
            emit({"event": "done", "base": base_answers, "prompted": prompted_answers,
                  "trained": trained_answers})
            return
        base = []
        for item in items:
            base.append(generate(base_model, base_tokenizer, build_eval_messages(item)))
        del base_model
        emit({"event": "stage", "stage": "adapter"})
        adapter_model, adapter_tokenizer = load(args.model, adapter_path=args.adapter_path)
        adapter = []
        for item in items:
            adapter.append(generate(adapter_model, adapter_tokenizer, build_eval_messages(item)))
        emit({"event": "done", "base": base, "adapter": adapter})
    except Exception as e:
        traceback.print_exc()
        emit({"event": "error", "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
