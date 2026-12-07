import argparse
import json
import os
import pickle
import random

import torch
import pandas as pd
from tqdm import tqdm
from utils.generator import Generator, parse_generated_string
from utils.constants import MODEL_CHECKPOINTS
from utils.prompting import SYSTEM_PROMPTS


def parse_args() -> argparse.Namespace:
    # Parse arguments
    args = argparse.ArgumentParser()
    args.add_argument("--fold", type=int, default=None)
    args.add_argument("--instruction_type", type=str, default="0-shot", choices=["0-shot", "few-shot"])
    args.add_argument("--device", type=str, default="cuda")
    args.add_argument("--model_name", choices=MODEL_CHECKPOINTS, default="qwen-3b-instruct")
    args.add_argument("--input_path", type=str, default="data/cross_validation_sets.pkl")
    args.add_argument("--output_path", type=str, default="predictions")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--adapter_path", type=str, default=None)
    args.add_argument("--num_examples_per_class", type=int, default=1)
    args.add_argument("--batch_size", type=int, default=16)
    args.add_argument("--method", type=str, default="lora", choices=["lora", "qlora"])
    args.add_argument("--experiment_name", type=str, default="baseline")
    args.add_argument("--dataset", type=str, default="paws", choices=["paws", "multipit", "paraphrases", "stress"])
    args.add_argument("--evaluation_path", type=str, default=None)
    args.add_argument("--symmetric", action="store_true")
    return args.parse_args()

def generate_predictions(gen, data, save_data_dict, fold: int, instruction: str, seed: int, batch_size: int, args):
    save_data_dict[fold] = {}
    data = list(data)
    n = len(data)

    for start in tqdm(range(0, n, batch_size), desc=f"fold {fold} greedy"):
        batch = data[start : start + batch_size]
        sentences = [(s1, s2) for s1, s2, _ in batch]
        labels = [l for _, _, l in batch]


        if args.symmetric:
            predicted_labels, probabilities = gen.predict_symmetric_batch(sentences, instruction)
            generated_strings = [None] * len(sentences)
        else:
            _, generated_strings = gen.generate_greedy_batch(sentences, instruction)
            predicted_labels = [parse_generated_string(s) for s in generated_strings]
            probabilities = [None] * len(sentences)

        for offset, (sentence, label, generated_string, prediction, prob) in enumerate(
            zip(sentences, labels, generated_strings, predicted_labels, probabilities)):
            idx = start + offset
            save_data_dict[fold][idx] = {
                "sentence": sentence,
                "generated_string": generated_string,
                "predicted_label": prediction,
                "label": label,
                "probability": prob,
            }

        filename = f"{args.model_name}_{args.experiment_name}_{args.dataset}_{args.instruction_type}_{fold}.json"

        with open(os.path.join(args.output_path, filename), "w") as f:
            json.dump({str(k): v for k, v in save_data_dict[fold].items()}, f, indent=4)


def resolve_adapter_path(fold, args):
    if args.adapter_path is None:
        return None
    return f"{args.adapter_path}/{args.model_name}-{args.method}-fold-{fold}/lora-adapter"

def free_generation(gen):
    # Drop model/tokenizer refs so the next fold can load without OOM.
    if gen is None:
        return
    del gen.model
    del gen.tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()

    random.seed(args.seed)

    # Load cross validation sets
    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)

    evaluation_data = None

    if args.dataset == "multipit":
        df = pd.read_csv("data/ood/raw/multipit_expert/test.csv")
        evaluation_data = list(zip(df["sentence1"], df["sentence2"], df["label"].astype(int)))

    elif args.dataset in {"paraphrases", "stress"}:
        if args.evaluation_path is None:
            raise ValueError(f"--evaluation_path is required for {args.dataset}")
        with open(args.evaluation_path, "rb") as f:
            evaluation_data = pickle.load(f)

    original_model_name = args.model_name.split("-ft")[0]


    # instruction = SYSTEM_PROMPTS["paraphrase"]
    instruction = (
        "You are a bot that determines whether two sentences are paraphrases.\n"
        "The options are: (A) Not paraphrases, (B) Paraphrases.\n"
        "Respond only with the letter of the category (A/B). Answer:"
    )

    if args.instruction_type == "few-shot":
        examples_folds = {}
        for fold, data in sets[0].items():
            examples_text = "\n\nHere are some examples of inputs and outputs:\n"
            examples = data["training"]

            gold_labels = [x[2] for x in examples]
            unique_labels = sorted(set(gold_labels))
            map_label_to_letter = {0: "A", 1: "B"}

            for l in unique_labels:
                index_for_class = [i for i, x in enumerate(gold_labels) if x == l]
                chosen_index = random.sample(index_for_class, args.num_examples_per_class)
                letter = map_label_to_letter[l]

                for i in chosen_index:
                    examples_text += (
                        f"Sentence 1: {examples[i][0]}\n"
                        f"Sentence 2: {examples[i][1]}\n"
                        f"Answer: {letter}\n\n"
                    )

            examples_folds[fold] = instruction + examples_text
            print(examples_folds[fold])

    elif args.instruction_type != "0-shot":
        raise ValueError(f"Instruction type {args.instruction_type} not found")


    os.makedirs(args.output_path, exist_ok=True)

    predictions = {}

    if args.fold is None:
        # Evaluate all folds
        gen = None

        for fold, data in tqdm(sets[0].items()):
            if gen is None or args.adapter_path is not None:
                free_generation(gen)
                gen = Generator(
                    args.model_name,
                    device=args.device,
                    adapter_path=resolve_adapter_path(fold, args),
                )

            if args.instruction_type == "few-shot":
                fold_instruction = examples_folds[fold]
            else:
                fold_instruction = instruction

            data_to_evaluate = data["validation"] if evaluation_data is None else evaluation_data

            generate_predictions(
                gen, data_to_evaluate, predictions, fold,
                fold_instruction, seed=args.seed,
                batch_size=args.batch_size,
                args=args,
            )

        free_generation(gen)

    else:
        # Evaluate one fold
        if args.instruction_type == "few-shot":
            instruction = examples_folds[args.fold]

        gen = Generator(
            args.model_name,
            device=args.device,
            adapter_path=resolve_adapter_path(args.fold, args),
        )

        data_to_evaluate = (
            evaluation_data
            if evaluation_data is not None
            else sets[0][args.fold]["validation"]
        )

        generate_predictions(
            gen, data_to_evaluate, predictions, args.fold,
            instruction, seed=args.seed,
            batch_size=args.batch_size,
            args=args,
        )

        free_generation(gen)


if __name__ == "__main__":
    main()
