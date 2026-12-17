"""QLoRA fine-tune Gemma 4 E4B on the pairs formatted by ``xivlore sft``.

Runs in its own environment (see pyproject.toml beside this file), from the
repository root:

    uv run --project train train/qlora.py --max-steps 60   # smoke run
    uv run --project train train/qlora.py                  # full epoch

Training follows unsloth's Gemma 4 text recipe: the E4B instruct model loaded
in 4-bit, LoRA on the language layers only (the vision tower is left alone),
and loss on the assistant turns only, so the model learns answers rather than
questions. A reported loss in the low teens is normal for E4B — a quirk of its
multimodal pretraining, not a divergence.

The adapter, checkpoints, and GGUF export quote game text through their
training data, so everything lands under ``.cache/train/``, outside git. The
final print gives the ``ollama create`` command that registers the tuned model
for ``xivlore --chat-model``.
"""

import argparse
import json
from pathlib import Path

from unsloth import FastModel  # import unsloth first: it patches transformers
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import get_chat_template, train_on_responses_only

BASE_MODEL = "unsloth/gemma-4-E4B-it"
MAX_SEQ_LENGTH = 1024  # the pairs are short; the longest render well under this


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path(".cache/sft/train.jsonl"))
    parser.add_argument("--mix", type=Path, action="append", default=[],
                        help="extra chat-format JSONL mixed into training,"
                             " e.g. .cache/sft/refusals.jsonl (repeatable)")
    parser.add_argument("--out", type=Path, default=Path(".cache/train"))
    parser.add_argument("--max-steps", type=int, default=0,
                        help="stop after this many optimizer steps (0: one epoch)")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    model, tokenizer = FastModel.from_pretrained(
        BASE_MODEL,
        dtype=None,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        full_finetuning=False,
        # The desktop holds ~2 GB of the 12 GB card; stream the layers that
        # no longer fit from host RAM rather than failing to load.
        offload_layers="auto",
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")

    records = [json.loads(line)
               for path in [args.train, *args.mix]
               for line in path.read_text(encoding="utf-8").splitlines()]
    texts = [
        tokenizer.apply_chat_template(
            record["messages"], tokenize=False, add_generation_prompt=False,
        ).removeprefix("<bos>")  # training prepends <bos> again
        for record in records
    ]
    print(f"--- first of {len(texts):,} examples ---\n{texts[0]}\n---")

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_dict({"text": texts}),
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=1,
            max_steps=args.max_steps or -1,
            warmup_steps=5,
            learning_rate=2e-4,
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            seed=args.seed,
            output_dir=str(args.out / "checkpoints"),
            save_steps=500,
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
    )
    trainer.train()

    adapter_dir = args.out / "lora"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"adapter saved to {adapter_dir}")

    model.save_pretrained_gguf(str(args.out / "gguf"), tokenizer,
                               quantization_method="q8_0")
    # unsloth writes the merged GGUF and a ready Modelfile into a directory of
    # its own naming, so find the Modelfile instead of guessing the path.
    modelfile = max(args.out.rglob("Modelfile"), key=lambda p: p.stat().st_mtime)
    print(f"gguf saved; register it with:\n"
          f"  ollama create xivlore-e4b -f {modelfile}\n"
          f"then ask with:\n"
          f"  uv run xivlore ask 'Who leads the Crystarium?' --chat-model xivlore-e4b")


if __name__ == "__main__":
    main()
