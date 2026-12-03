
import argparse
import random
import pickle
import os
import json

from datasets import Dataset
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer


class FineTuning:
    def __init__(self, device: str, model_name: str, use_bf16: bool, qlora: bool = False):
        self.device = device
        self.model_name = model_name
        self.use_bf16 = use_bf16
        self.qlora = qlora

        self._load_tokenizer_and_model()

    def _load_tokenizer_and_model(self):
        kwargs = {}

        if self.use_bf16 and torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16

        if self.model_name == "llama-3b-instruct":
            mid = "meta-llama/Llama-3.2-3B-Instruct"
        elif self.model_name == "qwen-1.5b-instruct":
            mid = "Qwen/Qwen2.5-1.5B-Instruct"
        else:
            raise ValueError(f"Model {self.model_name} not found")

        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.qlora:
            if not torch.cuda.is_available():
                raise RuntimeError("QLoRA requires a supported CUDA GPU.")

            compute_dtype = torch.bfloat16 if self.use_bf16 else torch.float16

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
                         target_modules: list[str], bias: str, task_type: str):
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
                                seed: int):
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
            bf16=self.use_bf16,
            fp16=not self.use_bf16,
            max_length=256,
            completion_only_loss=True,
            packing=False,
            seed=seed,
            disable_tqdm=False,
        )

    def _prepare_peft_model(self):
        self.model = get_peft_model(self.model, self.lora_config)

        if not self.qlora:
            self.model.to(self.device)

        self.model.print_trainable_parameters()

    def _create_text_from_example(self, example):
        instruction = """You are a bot that determines whether two sentences are paraphrases.
    The options are: (A) Not paraphrases, (B) Paraphrases.
    Respond only with the letter of the category (A/B)."""

        map_label_to_letter = {0: "A", 1: "B"}
        label = map_label_to_letter[int(example[2])]

        instance = f"Sentence 1: {example[0]}\nSentence 2: {example[1]}\nAnswer:"

        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": instance},
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        full_text = self.tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": label}],
            tokenize=False,
            add_generation_prompt=False,
        )

        return {
            "prompt": prompt,
            "completion": full_text[len(prompt):],
        }

    def train(self, training_set: list, validation_set: list,
              fold: int, output_dir: str):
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


if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

    args = argparse.ArgumentParser()
    args.add_argument("--fold", type=int, default=None)
    args.add_argument("--device", type=str, default="cuda")
    args.add_argument("--model_name", type=str, default="llama-3b-instruct")
    args.add_argument("--input_path", type=str, default="data/cross_validation_sets.pkl")
    args.add_argument("--use_bf16", action=argparse.BooleanOptionalAction, default=True)
    args.add_argument("--qlora", action="store_true")
    args.add_argument("--output_dir", type=str, default="lora-models")
    args.add_argument("--seed", type=int, default=64)
    args.add_argument("--num_train_epochs", type=int, default=1)
    args.add_argument("--per_device_train_batch_size", type=int, default=4)
    args.add_argument("--per_device_eval_batch_size", type=int, default=4)
    args.add_argument("--gradient_accumulation_steps", type=int, default=8)
    args.add_argument("--learning_rate", type=float, default=2e-4)
    args.add_argument("--logging_steps", type=int, default=100)
    args.add_argument("--save_strategy", type=str, default="no")
    args.add_argument("--report_to", type=str, default="none")
    args.add_argument("--eval_strategy", type=str, default="epoch")
    args.add_argument("--r", type=int, default=8)
    args.add_argument("--lora_alpha", type=int, default=16)
    args.add_argument("--lora_dropout", type=float, default=0.05)
    args.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    args.add_argument("--bias", type=str, default="none")
    args.add_argument("--task_type", type=str, default="CAUSAL_LM")
    args = args.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input_path, "rb") as f:
        cross_validation_sets = pickle.load(f)

    folds = cross_validation_sets[0] if isinstance(cross_validation_sets, list) else cross_validation_sets

    def training_set_from_cross_validation_sets(folds: dict, fold: int, output_dir: str):
        ft = FineTuning(
            device=args.device,
            model_name=args.model_name,
            use_bf16=args.use_bf16,
            qlora=args.qlora,
        )

        ft.load_lora_config(
            r=args.r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.target_modules,
            bias=args.bias,
            task_type=args.task_type,
        )

        ft.load_training_arguments(
            output_dir=output_dir,
            num_train_epochs=args.num_train_epochs,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            logging_steps=args.logging_steps,
            save_strategy=args.save_strategy,
            report_to=args.report_to,
            eval_strategy=args.eval_strategy,
            seed=args.seed,
        )

        ft.train(
            training_set=folds[fold]["training"],
            validation_set=folds[fold]["validation"],
            fold=fold,
            output_dir=output_dir,
        )

        del ft
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.fold is not None:
        training_set_from_cross_validation_sets(folds, args.fold, args.output_dir)
    else:
        for fold in folds.keys():
            training_set_from_cross_validation_sets(folds, fold, args.output_dir)
