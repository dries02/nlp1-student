import argparse
import json
import os
import pickle

import torch
from tqdm import tqdm
from utils.constants import MODEL_CHECKPOINTS
from utils.generator import Generator, parse_generated_string
from utils.prompting import SYSTEM_PROMPT_PARAPHRASE


def parse_args() -> argparse.Namespace:
    args = argparse.ArgumentParser()

    args.add_argument("--fold", type=int, default=None)
    args.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args.add_argument("--model_name", type=str, choices=MODEL_CHECKPOINTS.keys(), required=True)
    args.add_argument("--input_path", type=str, default="data/cross_validation_sets.pkl")
    args.add_argument("--output_path", type=str, default="predictions")
    args.add_argument("--adapter_path", type=str, default=None)
    args.add_argument("--batch_size", type=int, default=16)
    args.add_argument("--method", type=str, default="lora", choices=["lora", "qlora"])
    args.add_argument("--experiment_name", type=str, default="baseline")
    args.add_argument("--cv_path", default="data/cross_validation_sets.pkl")
    args.add_argument("--run_swapped", action="store_true")

    return args.parse_args()


def generate_predictions(
    gen: Generator,
    data,
    fold: str,
    instruction: str,
    args: argparse.Namespace,
    *,
    swapped: bool = False,
) -> None:
    records = {}
    data = list(data)
    order = "swapped" if swapped else "original"

    for start in tqdm(range(0, len(data), args.batch_size), desc=f"fold {fold} {order}"):
        batch = data[start : start + args.batch_size]
        sentences = [(s2, s1) if swapped else (s1, s2) for s1, s2, _ in batch]

        _, strings, logits, token_probs, binary_probs = gen.generate_greedy_batch(
            sentences, instruction
        )

        for offset, (_, _, label) in enumerate(batch):
            records[start + offset] = {
                "sentence": sentences[offset],
                "generated_string": strings[offset],
                "predicted_label": parse_generated_string(strings[offset]),
                "label": label,
                "logits": logits[offset],
                "token_probabilities": token_probs[offset],
                "binary_probabilities": binary_probs[offset],
            }

    suffix = "_swapped" if swapped else ""
    filename = f"{args.model_name}_{args.experiment_name}{suffix}_{fold}.json"

    with open(os.path.join(args.output_path, filename), "w") as f:
        json.dump(records, f, indent=4)


def resolve_adapter_path(fold: str | int, args: argparse.Namespace) -> str | None:
    if args.adapter_path is None:
        return None
    return f"{args.adapter_path}/{args.model_name}-{args.method}-fold-{fold}/lora-adapter"


def main() -> None:
    args = parse_args()
    system_prompt = SYSTEM_PROMPT_PARAPHRASE

    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)

    folds = {str(k): v for k, v in sets[0].items()}
    if args.fold is not None:
        fold = str(args.fold)
        folds = {fold: folds[fold]}

    os.makedirs(args.output_path, exist_ok=True)
    gen = None

    for fold, data in tqdm(folds.items(), desc="folds"):
        if gen is None or args.adapter_path is not None:
            gen = Generator(
                args.model_name,
                device=args.device,
                adapter_path=resolve_adapter_path(fold, args),
            )

        generate_predictions(gen, data["validation"], fold, system_prompt, args, swapped=args.run_swapped)


if __name__ == "__main__":
    main()
