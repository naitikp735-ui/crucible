# Build prompt for Crucible

## Read first
Crucible is a local LLM trainer for Apple Silicon Macs, built on MLX, for any field and any Mac. It should be easy for a beginner. Read README.md and the code before changing anything.

## Working rules
- Do ONE task at a time, in order. Stop after each and tell me how to test it.
- Keep what already works. Run the existing tests and smoke test after each task.
- Check what the installed mlx-lm really supports. Never show a setting or button that does nothing, and never fake a number.
- If something is impossible or risky, say so and ask.
- Keep the code simple. Save progress in git after each task.

## Phase 1: better models from better data
1. **System prompt everywhere.** Keep the system message in datasets (CSV and JSONL) through training, testing and serving. Each API key has its own saved system prompt, added by the server.
2. **Multi-turn data.** Support chat conversations with several turns. Add validation and a preview.
3. **Data maker.** Input: documents plus about 10 example conversations. Output: many natural, varied conversations, including follow-ups, missing facts and off-topic refusals. Two ways: (a) the user's own API key, never written to logs, with a cost warning; (b) "Copy prompt" for any chat tool, then paste the result back. The user reviews, edits and deletes before saving. Warn before documents are sent to a cloud model.
4. **Test screen.** The user writes or uploads test questions, separate from training data. Compare base, base + system prompt, and trained. Allow pass/fail marking and show the score.
Done when: I can go from my documents to a trained model and see if it beats the prompted base model.

## Phase 2: easy to use
5. **Model picker.** Qwen 2.5 Instruct sizes from 0.5B to 7B, plus any Hugging Face MLX repo. Read the Mac's memory and label: Fits easily / Tight / Too big. Show download size and licence. Allow delete.
6. **Dataset search.** Live Hugging Face search. Show size, licence, columns and first rows. One click to import and map columns.
7. **Train page.** Basics visible. Under Advanced: LoRA rank, dropout, LR schedule, gradient accumulation, warmup, save steps. Add epochs, dataset preview, command preview, a "Recommended" button, time left and a smoothed loss line.
8. **Help dots.** A "?" beside every setting in plain words: what it does, safe value, when to change.

## Phase 3: more training and serving
9. **Feedback loop.** Turn thumbs up and edited answers into a new training file.
10. **DPO and ORPO.** First test whether this works on the Mac (for example with mlx-lm-lora). Report to me before building. Design training methods as plug-ins.
11. **Serving.** Several API keys, usage limits, request logs, and a list of questions the model could not answer.

## Phase 4: finish
12. **UI.** Follow APP-DESIGN.md. Change looks only.
13. **Install.** One-line install that also sets up uv and Python. A `crucible` command starts the app and opens the browser. Keep data and models in `~/.crucible` (location can be changed). Show disk use. Move existing data safely. No Docker.
14. **README.** Screenshots, demo steps, honest limits. Say: "LLaMA-Factory targets NVIDIA GPUs. Mac support is limited and community-reported. Crucible is built for Apple Silicon first, using MLX."
15. **Landing page.** Follow LANDING-DESIGN.md, on GitHub Pages.

## Later, do NOT build now
Rented GPU engine (user's own provider key) and heavy methods (PPO, KTO, full fine-tuning). Only keep training behind one interface so it can be added. Show these as locked: "Needs a rented GPU".
