import argparse
import json
import os
import pickle
import random
from pathlib import Path

# import torch
from tqdm import tqdm
from utils.constants import MODEL_CHECKPOINTS
from utils.generator import Generator, parse_generated_string
from utils.prompting import SYSTEM_PROMPTS


def parse_args() -> argparse.Namespace:
    args = argparse.ArgumentParser()

    args.add_argument("--fold", type=int, default=None)
    args.add_argument("--instruction_type", type=str, choices=["0-shot", "few-shot"], required=True)
    args.add_argument("--device", type=str, default="cuda")
    args.add_argument("--model_name", type=str, choices=MODEL_CHECKPOINTS.keys(), required=True)
    args.add_argument("--input_path", type=str, default="data/cross_validation_sets.pkl")
    args.add_argument("--output_path", type=str, default="predictions")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--adapter_path", type=str, default=None)
    args.add_argument("--num_examples_per_class", type=int, default=1)
    args.add_argument("--batch_size", type=int, default=16)
    args.add_argument("--method", type=str, default="lora", choices=["lora", "qlora"])
    args.add_argument("--experiment_name", type=str, default="baseline")
    args.add_argument("--prompt_type", type=str, choices=SYSTEM_PROMPTS.keys(), default="paraphrase")
    args.add_argument("--cv_path", default="data/cross_validation_sets.pkl")
    args.add_argument("--demo_order", choices=["01", "0101", "0011", "0000", "1111"])
    args.add_argument("--run_swapped", action="store_true")
    return args.parse_args()


def ordered_demonstrations(training, order: str, seed: int, fold: str):
    examples_by_label = {}

    for label in (0, 1):
        examples = [example for example in training if example[2] == label]
        rng = random.Random(f"{seed}:{fold}:{label}")
        rng.shuffle(examples)
        examples_by_label[label] = iter(examples)

    return [next(examples_by_label[int(label)]) for label in order]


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
    filename = (
        f"{args.model_name}_{args.experiment_name}_{args.instruction_type}_"
        f"{args.prompt_type}{suffix}_{fold}.json"
    )
    with open(os.path.join(args.output_path, filename), "w") as f:
        json.dump(records, f, indent=4)


def resolve_adapter_path(fold, args) -> str | None:
    if args.adapter_path is None:
        return None
    return f"{args.adapter_path}/{args.model_name}-{args.method}-fold-{fold}/lora-adapter"


# def free_generation(gen) -> None:
#     # Drop model/tokenizer refs so the next fold can load without OOM.
#     if gen is None:
#         return
#     del gen.model
#     del gen.tokenizer
#     if torch.cuda.is_available():
#         torch.cuda.empty_cache()


def sample_demonstrations(training, num_per_class: int, seed: int, fold: str):
    rng = random.Random(f"{seed}:{fold}")
    demonstrations = []

    for label in (0, 1):
        candidates = [example for example in training if example[2] == label]
        demonstrations.extend(rng.sample(candidates, num_per_class))

    rng.shuffle(demonstrations)
    return demonstrations


def main() -> None:
    args = parse_args()
    system_prompt = SYSTEM_PROMPTS[args.prompt_type]
    few_shot = args.instruction_type == "few-shot"

    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)

    if "paraphrases" in args.input_path:
        fold = str(args.fold) if args.fold is not None else Path(args.input_path).parent.name
        training = []

        if few_shot:
            with open(args.cv_path, "rb") as f:
                cv_folds = {str(k): v for k, v in pickle.load(f)[0].items()}
            training = cv_folds[fold]["training"]

        folds = {fold: {"training": training, "validation": sets}}
    else:
        folds = {str(k): v for k, v in sets[0].items()}
        if args.fold is not None:
            fold = str(args.fold)
            folds = {fold: folds[fold]}

    os.makedirs(args.output_path, exist_ok=True)
    gen = None

    for fold, data in tqdm(folds.items(), desc="folds"):
        if gen is None or args.adapter_path is not None:
            # free_generation(gen)
            gen = Generator(
                args.model_name,
                device=args.device,
                adapter_path=resolve_adapter_path(fold, args),
            )

        if not few_shot:
            gen.demonstrations = None
        elif args.demo_order is not None:
            gen.demonstrations = ordered_demonstrations(
                data["training"], args.demo_order, args.seed, fold
            )
        else:
            gen.demonstrations = sample_demonstrations(
                data["training"], args.num_examples_per_class, args.seed, fold
            )

        generate_predictions(gen, data["validation"], fold, system_prompt, args, swapped=args.run_swapped)

    # free_generation(gen)


if __name__ == "__main__":
    main()
