"""Compute real next-token top-5 probabilities for one fixed prompt (base or adapter)."""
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
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--system", default="")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load

    try:
        model, tokenizer = load(args.model, adapter_path=args.adapter_path)
        messages = []
        if args.system.strip():
            messages.append({"role": "system", "content": args.system.strip()})
        messages.append({"role": "user", "content": args.prompt})
        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        else:
            parts = [f"{m['role']}: {m['content']}" for m in messages]
            text = "\n".join(parts + ["assistant:"])
        encode = getattr(tokenizer, "encode", None)
        if encode is None:
            encode = tokenizer.tokenizer.encode
        ids = encode(text)
        if not isinstance(ids, list):
            ids = list(ids)
        x = mx.array([ids], dtype=mx.int32)
        logits = model(x)
        mx.eval(logits)
        last = logits[0, -1, :].astype(mx.float32)
        probs = mx.softmax(last, axis=-1)
        idxs = mx.argsort(probs, axis=-1)[-args.top_k:][::-1]
        mx.eval(probs, idxs)
        out = []
        for idx in idxs.tolist():
            prob = float(probs[int(idx)].item())
            tok = tokenizer.decode([int(idx)]) if hasattr(tokenizer, "decode") else tokenizer.tokenizer.decode([int(idx)])
            out.append({"token": tok, "prob": round(prob, 6)})
        emit({"event": "done", "probs": out, "prompt_tokens": len(ids)})
    except Exception as e:
        traceback.print_exc()
        emit({"event": "error", "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
