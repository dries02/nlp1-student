import argparse
import json
import os
import pickle
import random

from utils.dipperparaphraser import DipperParaphraser


def parse_args() -> argparse.Namespace:
    args = argparse.ArgumentParser()
    args.add_argument("--paraphrase_model", type=str, default="DipperParaphraser")
    args.add_argument("--fold", type=int, default=0)
    args.add_argument("--input_path", type=str, default="data/cross_validation_sets.pkl")
    args.add_argument("--output_path", type=str, default="data/paraphrases")
    args.add_argument("--lex_diversity", type=int, default=40)
    args.add_argument("--order_diversity", type=int, default=20)
    args.add_argument("--top_p", type=float, default=0.75)
    args.add_argument("--top_k", type=int, default=None)
    args.add_argument("--max_length", type=int, default=512)
    args.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    args.add_argument("--num_samples_per_class", type=int, default=100)
    args.add_argument("--seed", type=int, default=42)
    return args.parse_args()


def main() -> None:
    args = parse_args()

    output_path = os.path.join(args.output_path, args.paraphrase_model, str(args.fold))
    os.makedirs(output_path, exist_ok=True)

    if args.paraphrase_model == "DipperParaphraser":
        dp = DipperParaphraser()
    elif args.paraphrase_model == "t5-base":
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        checkpoint = "humarin/chatgpt_paraphraser_on_T5_base"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(device).eval()

        @torch.inference_mode()
        def rewrite(sentence):
            inputs = tokenizer(f"paraphrase: {sentence}", return_tensors="pt").to(device)
            output = model.generate(
                **inputs, do_sample=False, num_beams=4, max_new_tokens=128
            )
            return tokenizer.decode(output[0], skip_special_tokens=True).strip()
    else:
        raise ValueError(f"Paraphrase model {args.paraphrase_model} not supported")

    # Load cross validation sets
    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)

    set_validation = sets[0][args.fold]["validation"]

    paraphrases = []
    original_pairs = []
    paraphrased_pairs = []

    # Sample examples from each class
    unique_labels = sorted({label for _, _, label in set_validation})
    random.seed(args.seed)

    for label in unique_labels:
        idx_class = [
            idx for idx, (_, _, l) in enumerate(set_validation)
            if l == label
        ]
        idx_class_sampled = random.sample(idx_class, args.num_samples_per_class)

        for idx in idx_class_sampled:
            sentence1, sentence2, label = set_validation[idx]
            if args.paraphrase_model == "t5-base":
                paraphrased_text = rewrite(sentence1)
            else:
                paraphrased_text = dp.paraphrase(
                    sentence1,
                    lex_diversity=args.lex_diversity,
                    order_diversity=args.order_diversity,
                    do_sample=args.do_sample,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_length=args.max_length,
                ).strip()

            paraphrases.append({
                "sentence1": sentence1,
                "sentence2": sentence2,
                "paraphrased_sentence1": paraphrased_text,
                "label": int(label),
                "original_order_idx": idx,
            })

            original_pairs.append((sentence1, sentence2, int(label)))
            paraphrased_pairs.append((paraphrased_text, sentence2, int(label)))

            if len(paraphrases) % 20 == 0:
                save_results(output_path, paraphrases, original_pairs, paraphrased_pairs)

    save_results(output_path, paraphrases, original_pairs, paraphrased_pairs)

    # Save experiments metadata
    metadata = {
        "paraphrase_model": args.paraphrase_model,
        "fold": args.fold,
        "lex_diversity": args.lex_diversity,
        "order_diversity": args.order_diversity,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_length": args.max_length,
        "do_sample": args.do_sample,
        "num_samples_per_class": args.num_samples_per_class,
        "seed": args.seed,
    }

    with open(f"{output_path}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def save_results(output_path, paraphrases, original_pairs, paraphrased_pairs):
    with open(f"{output_path}/paraphrases.json", "w") as f:
        json.dump(paraphrases, f, indent=2)

    with open(f"{output_path}/original.pkl", "wb") as f:
        pickle.dump(original_pairs, f)

    with open(f"{output_path}/paraphrased.pkl", "wb") as f:
        pickle.dump(paraphrased_pairs, f)


if __name__ == "__main__":
    main()
