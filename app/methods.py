"""Training method plug-ins. All methods run through one trainer entry point."""
import importlib.util
import shutil

# Locked methods are shown in the UI but cannot run locally.
METHODS = [
    {
        "id": "sft",
        "label": "LoRA (SFT)",
        "kind": "supervised",
        "available": True,
        "locked": False,
        "recommended": True,
        "needs_preference": False,
        "memory_factor": 1.0,
        "summary": "Learn example answers with LoRA. Works with chat, CSV and multi-turn rows.",
    },
    {
        "id": "orpo",
        "label": "ORPO",
        "kind": "preference",
        "available": True,
        "locked": False,
        "recommended": False,
        "needs_preference": True,
        "memory_factor": 1.1,
        "summary": "Preference tuning on prompt/chosen/rejected rows. Lighter than DPO (no reference model).",
    },
    {
        "id": "dpo",
        "label": "DPO",
        "kind": "preference",
        "available": True,
        "locked": False,
        "recommended": False,
        "needs_preference": True,
        "memory_factor": 1.6,
        "summary": "Preference tuning with a reference model copy. Uses noticeably more memory than ORPO.",
    },
    {
        "id": "ppo",
        "label": "PPO (RL)",
        "kind": "rl",
        "available": False,
        "locked": True,
        "needs_preference": False,
        "summary": "Reinforcement learning from a reward model.",
    },
    {
        "id": "kto",
        "label": "KTO",
        "kind": "preference",
        "available": False,
        "locked": True,
        "needs_preference": False,
        "summary": "Preference tuning from thumbs-up/down signals.",
    },
    {
        "id": "full",
        "label": "Full fine-tuning",
        "kind": "full",
        "available": False,
        "locked": True,
        "needs_preference": False,
        "summary": "Update every model weight instead of small LoRA adapters.",
    },
]
LOCKED_REASON = "Needs a rented GPU"


def plugin_installed():
    return importlib.util.find_spec("mlx_lm_lora") is not None


def available_methods():
    plug = plugin_installed()
    out = []
    for m in METHODS:
        item = dict(m)
        if item["id"] in ("orpo", "dpo"):
            item["available"] = bool(plug)
            item["locked"] = not plug
            item["locked_reason"] = None if plug else "Install mlx-lm-lora (run: pip install -r requirements.txt)"
            item["reason"] = item["locked_reason"]
        elif item["locked"]:
            item["locked_reason"] = LOCKED_REASON
            item["reason"] = LOCKED_REASON
        out.append(item)
    return out


def get_method(method_id):
    for m in available_methods():
        if m["id"] == method_id:
            return m
    return None
