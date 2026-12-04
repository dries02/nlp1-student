import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer


class FineTuner:
    def __init__(self, device: str, model_name: str, use_bf16: bool, qlora: bool = False) -> None:
        self.device = device
        self.model_name = model_name
        self.use_cuda_bf16 = (
            use_bf16
            and torch.device(device).type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        self.qlora = qlora

        self._load_tokenizer_and_model()

    def _load_tokenizer_and_model(self) -> None:
        kwargs = {}

        if self.use_cuda_bf16:
            kwargs["dtype"] = torch.bfloat16            # updated from torch_dtype

        if self.model_name == "llama-3b-instruct":
            mid = "meta-llama/Llama-3.2-3B-Instruct"
        elif self.model_name == "qwen-3b-instruct":
            mid = "Qwen/Qwen2.5-3B-Instruct"
        elif self.model_name == "qwen-1.5b-instruct":
            mid = "Qwen/Qwen2.5-1.5B-Instruct"
        elif self.model_name == "smollm2-135m-instruct":
            mid = "HuggingFaceTB/SmolLM2-135M-Instruct"
        else:
            raise ValueError(f"Model {self.model_name} not found")

        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.qlora:
            if not torch.cuda.is_available():
                raise RuntimeError("QLoRA requires a supported CUDA GPU.")

            compute_dtype = torch.bfloat16 if self.use_cuda_bf16 else torch.float16

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = {"": torch.cuda.current_device()}

        self.model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)

        if self.qlora:
            self.model = prepare_model_for_kbit_training(self.model)
        else:
            self.model.to(self.device)

    def load_lora_config(self, r: int, lora_alpha: int, lora_dropout: float,
                         target_modules: list[str], bias: str, task_type: str) -> None:
        self.lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias=bias,
            task_type=task_type,
        )

    def load_training_arguments(self, output_dir: str, num_train_epochs: int,
                                per_device_train_batch_size: int,
                                per_device_eval_batch_size: int,
                                learning_rate: float, logging_steps: int,
                                save_strategy: str, report_to: str,
                                eval_strategy: str, gradient_accumulation_steps: int,
                                seed: int) -> None:
        is_cuda = torch.device(self.device).type == "cuda"

        self.training_args = SFTConfig(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            eval_strategy=eval_strategy,
            save_strategy=save_strategy,
            logging_steps=logging_steps,
            report_to=report_to,
            use_cpu=not is_cuda,                                # added
            bf16=self.use_cuda_bf16,                            # added
            fp16=False,                                         # added
            max_length=256,
            completion_only_loss=True,
            packing=False,
            seed=seed,
            disable_tqdm=False,
            gradient_checkpointing=False,                   # added, increases VRAM usage but faster
        )

    def _prepare_peft_model(self) -> None:
        self.model = get_peft_model(self.model, self.lora_config)

        if not self.qlora:
            self.model.to(self.device)

        self.model.print_trainable_parameters()

    def _create_text_from_example(self, example) -> dict:
        sentence1, sentence2, raw_label = example
        label = {0: "A", 1: "B"}[int(raw_label)]

        instruction = (
            "You are a bot that determines whether two sentences are paraphrases.\n"
            "The options are: (A) Not paraphrases, (B) Paraphrases.\n"
            "Respond only with the letter of the category (A/B)."
        )

        return {
            "prompt": [
                {"role": "system", "content": instruction},
                {
                    "role": "user",
                    "content": f"Sentence 1: {sentence1}\nSentence 2: {sentence2}\nAnswer:",
                },
            ],
            "completion": [{"role": "assistant", "content": label}],
        }

    def train(self, training_set: list, validation_set: list,
              fold: int, output_dir: str) -> None:
        self._prepare_peft_model()

        training_set = [self._create_text_from_example(x) for x in training_set]
        validation_set = [self._create_text_from_example(x) for x in validation_set]

        training_dataset = Dataset.from_list(training_set)
        validation_dataset = Dataset.from_list(validation_set)

        method = "qlora" if self.qlora else "lora"
        fold_dir = f"{output_dir}/{self.model_name}-{method}-fold-{fold}"
        os.makedirs(fold_dir, exist_ok=True)

        self.training_args.output_dir = fold_dir

        trainer = SFTTrainer(
            model=self.model,
            args=self.training_args,
            train_dataset=training_dataset,
            eval_dataset=validation_dataset,
            processing_class=self.tokenizer,
        )

        trainer.train()

        with open(f"{fold_dir}/trainer_log_history.json", "w") as f:
            json.dump(trainer.state.log_history, f, indent=2)

        self.model.save_pretrained(f"{fold_dir}/lora-adapter")
        self.tokenizer.save_pretrained(f"{fold_dir}/lora-adapter")

        meta_data = {}
        meta_data["train_config"] = self.training_args.to_dict()
        meta_data["lora_config"] = self.lora_config.to_dict()
        meta_data["model_name"] = self.model_name
        meta_data["fold"] = fold
        meta_data["qlora"] = self.qlora

        with open(f"{fold_dir}/meta_data.json", "w") as f:
            json.dump(meta_data, f, indent=2, default=str)
