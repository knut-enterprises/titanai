#!/usr/bin/env python3
"""QLoRA fine-tune of Qwen3-8B-Base into TitanAI, from a YAML config.

Runs on a single 24GB GPU. Reads chat-format JSONL ({"messages":[...]}),
applies the Qwen chat template, trains a LoRA adapter on 4-bit base weights,
and saves the adapter plus a merged fp16 model for serving.

    python train_qlora.py --config qwen3_8b_qlora.yaml

Deps: see requirements.txt. A wall-clock cap (config max_hours) stops the run
so an unattended job can't overspend.
"""
import argparse, time, yaml
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          TrainerCallback)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer


class TimeCap(TrainerCallback):
    def __init__(self, hours):
        self.limit = hours * 3600
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **kw):
        if time.time() - self.t0 > self.limit:
            print(f"\n[time cap] {self.limit/3600:.1f}h reached — stopping and saving.")
            control.should_training_stop = True
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(ap.parse_args().config))

    tok = AutoTokenizer.from_pretrained(cfg["base_model"], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    q = cfg["quantization"]
    bnb = BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"],
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], quantization_config=bnb, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True)
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg["train"]["gradient_checkpointing"])
    model.config.use_cache = False

    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
        target_modules=lc["target_modules"], bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    default_system = cfg.get("default_system", "").strip()

    def render(ex):
        msgs = ex["messages"]
        if default_system and not any(m["role"] == "system" for m in msgs):
            msgs = [{"role": "system", "content": default_system}] + msgs
        return {"text": tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}

    data = load_dataset("json", data_files={
        "train": cfg["data"]["train"], "validation": cfg["data"]["validation"]})
    data = data.map(render, remove_columns=data["train"].column_names)

    t = cfg["train"]
    out = cfg["output_dir"]
    args = SFTConfig(
        output_dir=out,
        num_train_epochs=t["epochs"],
        per_device_train_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        learning_rate=float(t["learning_rate"]),
        lr_scheduler_type=t["lr_scheduler"],
        warmup_ratio=t["warmup_ratio"],
        weight_decay=t["weight_decay"],
        bf16=t["bf16"],
        gradient_checkpointing=t["gradient_checkpointing"],
        optim=t["optim"],
        logging_steps=t["logging_steps"],
        eval_strategy="steps", eval_steps=t["eval_steps"],
        save_steps=t["save_steps"], save_total_limit=t["save_total_limit"],
        seed=t["seed"],
        max_length=cfg["data"]["max_seq_len"],
        packing=False,
        report_to="none",
        dataset_text_field="text",
    )
    trainer = SFTTrainer(
        model=model, args=args,
        train_dataset=data["train"], eval_dataset=data["validation"],
        processing_class=tok, callbacks=[TimeCap(cfg["max_hours"])])

    trainer.train()
    trainer.save_model(out)
    tok.save_pretrained(out)
    print(f"[done] LoRA adapter saved to {out}")

    # Merge to a standalone fp16 model for serving (vLLM, etc.)
    merged = Path(out + "_merged")
    print(f"[merge] writing merged fp16 model to {merged} ...")
    del model, trainer
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    from peft import PeftModel
    m = PeftModel.from_pretrained(base, out)
    m = m.merge_and_unload()
    m.save_pretrained(merged, safe_serialization=True)
    tok.save_pretrained(merged)
    print(f"[done] merged model at {merged}")


if __name__ == "__main__":
    main()
