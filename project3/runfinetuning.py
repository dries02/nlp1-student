import argparse
import os
import pickle
import random

import torch
from utils.finetuner import FineTuner


def train_fold(fold_data: dict, fold: int, output_dir: str, args: argparse.Namespace) -> None:
    ft = FineTuner(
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
        training_set=fold_data["training"],
        validation_set=fold_data["validation"],
        fold=fold,
        output_dir=output_dir,
    )


def parse_args() -> argparse.Namespace:
    args = argparse.ArgumentParser()

    args.add_argument("--fold", type=int, default=None)
    args.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args.add_argument("--model_name", type=str, required=True,
        choices={"llama-3b-instruct", "qwen-1.5b-instruct", "qwen-3b-instruct", "smollm2-135m-instruct"})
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

    args.add_argument("--debug", action="store_true")

    return args.parse_args()


def main() -> None:
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input_path, "rb") as f:
        cross_validation_sets = pickle.load(f)

    folds = cross_validation_sets[0] if isinstance(cross_validation_sets, list) else cross_validation_sets

    output_dir = args.output_dir

    if args.debug:
        output_dir = os.path.join(output_dir, "debug")
    os.makedirs(output_dir, exist_ok=True)

    if args.fold is not None:
        selected_folds = [args.fold]
    elif args.debug:
        selected_folds = [next(iter(folds))]
    else:
        selected_folds = folds

    for fold in selected_folds:
        fold_data = folds[fold]

        if args.debug:          # overfit on a single batch for debugging purposes
            training = fold_data["training"]
            batch = []
            for label in (0, 1):
                examples = [row for row in training if row[2] == label]
                batch.extend(examples[:2])

            fold_data = {"training": batch, "validation": batch}
            print(f"Overfit batch labels: {[row[2] for row in batch]}")

        train_fold(fold_data, fold, output_dir, args)

if __name__ == "__main__":
    main()
