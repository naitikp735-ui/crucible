"""Evaluate base vs base+adapter on prompts (loads each model once)."""
import argparse
import json
import sys
import traceback

PREFIX = "@@C@@ "


def emit(obj):
    sys.stdout.write(PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--prompts", required=True, help="JSON list of prompt strings")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    def run_all(prompts, model_path, adapter_path):
        model, tokenizer = load(model_path, adapter_path=adapter_path)
        sampler = make_sampler(temp=args.temperature)
        replies = []
        for p in prompts:
            messages = [{"role": "user", "content": p}]
            if hasattr(tokenizer, "apply_chat_template"):
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt = f"user: {p}\nassistant:"
            text = "".join(
                r.text for r in stream_generate(
                    model, tokenizer, prompt, max_tokens=args.max_tokens, sampler=sampler)
                if r.text)
            replies.append(text.strip())
        return replies

    try:
        prompts = json.loads(args.prompts)
        if not isinstance(prompts, list) or not prompts:
            raise ValueError("prompts must be a non-empty list")
        emit({"event": "stage", "stage": "base"})
        base = run_all(prompts, args.model, None)
        emit({"event": "stage", "stage": "adapter"})
        adapter = run_all(prompts, args.model, args.adapter_path)
        emit({"event": "done", "base": base, "adapter": adapter})
    except Exception as e:
        traceback.print_exc()
        emit({"event": "error", "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
