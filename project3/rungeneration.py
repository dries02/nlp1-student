import argparse
import json
import os
import pickle
import random

import torch
from tqdm import tqdm
from utils.constants import MODEL_CHECKPOINTS
from utils.generator import Generator, parse_generated_string
from utils.prompting import build_prompt, SYSTEM_PROMPT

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

    return args.parse_args()


def generate_predictions(
        gen, data, save_data_dict, fold: int, instruction: str, seed: int, batch_size: int, args: argparse.Namespace) -> None:
    save_data_dict[fold] = {}
    data = list(data)
    n = len(data)

    for start in tqdm(range(0, n, batch_size), desc=f"fold {fold} greedy"):
        batch = data[start : start + batch_size]
        sentences = [(s1, s2) for s1, s2, _ in batch]
        labels = [l for _, _, l in batch]

        _, generated_strings = gen.generate_greedy_batch(sentences, instruction)

        for offset, (sentence, label, generated_string) in enumerate(
            zip(sentences, labels, generated_strings)
        ):
            idx = start + offset
            save_data_dict[fold][idx] = {
                "sentence": sentence,
                "generated_string": generated_string,
                "predicted_label": parse_generated_string(generated_string),
                "label": label,
            }

    filename = f"{args.model_name}_{args.experiment_name}_{args.instruction_type}_{fold}.json"

    with open(os.path.join(args.output_path, filename), "w") as f:
        json.dump({str(k): v for k, v in save_data_dict[fold].items()}, f, indent=4)

def resolve_adapter_path(fold, args) -> str | None:
    if args.adapter_path is None:
        return None
    return f"{args.adapter_path}/{args.model_name}-{args.method}-fold-{fold}/lora-adapter"

def free_generation(gen) -> None:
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
    
    original_model_name = args.model_name.split("-ft")[0]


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

            examples_folds[fold] = SYSTEM_PROMPT + examples_text
            print(examples_folds[fold])

    os.makedirs(args.output_path, exist_ok=True)

    predictions = {}

    if "paraphrases" in args.input_path:
        #For the purposes of the paraphrasing analysis experiment
        fold = args.input_path.split("/")[-2]
        
        # Initialize generation (use fold from input path, same as predictions key)
        gen = Generator(
            args.model_name, device=args.device, adapter_path=resolve_adapter_path(fold, args)
        )

        instruction = examples_folds[fold] if args.instruction_type == "few-shot" else SYSTEM_PROMPT

        generate_predictions(gen, sets, predictions, fold, instruction, args.seed, args.batch_size, args)
    else:
        if args.fold is None:
            # pickle layout: [ {fold: {"training": ..., "validation": ...}, ...} ]
            gen = None
            for fold, data in tqdm(sets[0].items()):
                # FT LoRA: one adapter per fold. Base model: load once and reuse.
                if gen is None or args.adapter_path is not None:
                    free_generation(gen)
                    gen = Generator(
                        args.model_name,
                        device=args.device,
                        adapter_path=resolve_adapter_path(fold, args),
                    )

                fold_instruction = examples_folds[fold] if args.instruction_type == "few-shot" else SYSTEM_PROMPT
                generate_predictions(
                    gen, data["validation"], predictions, fold, fold_instruction,
                    args.seed, args.batch_size, args
                )
            free_generation(gen)
        else:
            instruction = examples_folds[fold] if args.instruction_type == "few-shot" else SYSTEM_PROMPT
            
            # Initialize generation
            gen = Generator(
                args.model_name,
                device=args.device,
                adapter_path=resolve_adapter_path(args.fold, args),
            )

            generate_predictions(
                gen, sets[0][args.fold]["validation"], predictions, args.fold, instruction,
                args.seed, args.batch_size, args
            )


if __name__ == "__main__":
    main()
