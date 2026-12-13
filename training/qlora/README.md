# TitanAI private assistant — QLoRA fine-tune (Qwen3-8B-Base)

This turns **Qwen3-8B-Base** (Apache 2.0, no built-in refusals) into TitanAI by
fine-tuning it on the cleaned TitanAI dataset. Everything here runs on one
rented 24GB GPU; the base model's weights become yours to run on your own
server with no per-message fees.

## What's here
- `qwen3_8b_qlora.yaml` — all settings (model, data, LoRA, cost cap). Edit the
  `default_system` block to set Titan's identity.
- `train_qlora.py` — the fine-tune. Saves a LoRA adapter **and** a merged fp16
  model for serving.
- `evaluate.py` — private test harness: measures refusal rate (want ~0),
  short-answer rate, length, and dumps 25 examples to read yourself.
- `requirements.txt` — the Python packages.

## The data
Built from the TitanAI datasets by `scripts/build_clean_dataset.py`, which reads
only coherent, non-duplicate examples and skips malware/working-exploit build
instructions. It never changes the original files. To rebuild:
```
python3 scripts/build_clean_dataset.py . /path/to/audit.csv data/clean
```
Current size: ~85k train / ~2k validation / ~3k test.

## Run it on a rented GPU (cost-capped)
1. Rent a single **RTX 4090 (24GB)** by the hour (the project's COST_PLAN.md
   uses Vast.ai at ~$0.40/hr).
2. On the box:
   ```
   pip install -r training/qlora/requirements.txt
   python training/qlora/train_qlora.py --config training/qlora/qwen3_8b_qlora.yaml
   ```
3. Expect roughly **4–5 hours for 2 epochs (~$2–4)**. The config's `max_hours: 8`
   is a hard stop so an unattended run can't overspend.
4. Test before trusting it:
   ```
   python training/qlora/evaluate.py \
     --model checkpoints/titan_qwen3_8b_qlora_merged --n 300 --out eval_report.json
   ```
5. Copy `checkpoints/titan_qwen3_8b_qlora_merged/` back to the Hetzner server
   (and a backup). That folder is your private model.

## Serving later (not part of training)
The merged model runs under vLLM on a GPU server. A 4-bit quantised copy fits
the ~€232/month 20GB Hetzner box; full fp16 wants the larger GPU server. Wire it
into VIBA as an extra model option next to OpenRouter, send it easy jobs first,
and move more across as it proves itself.

## Honest expectations
An 8B fine-tune is a capable private assistant that knows your business and does
not refuse lawful requests. It will **not** match frontier OpenRouter models on
the hardest reasoning/coding. Treat it as a cost-saver for routine work that you
grow into, not a drop-in replacement on day one.
