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
    args.add_argument("--input_path", type=str, default="/home/eilia/nlp1/part3/data/cross_validation_sets.pkl")
    args.add_argument("--output_path", type=str, default="/home/eilia/nlp1/part3/data/paraphrases")
    args.add_argument("--lex_diversity", type=int, default=40)
    args.add_argument("--order_diversity", type=int, default=20)
    args.add_argument("--top_p", type=float, default=0.75)
    args.add_argument("--top_k", type=int, default=None)
    args.add_argument("--max_length", type=int, default=512)
    args.add_argument("--do_sample", type=bool, default=True)
    args.add_argument("--num_samples_per_class", type=int, default=100)
    args.add_argument("--seed", type=int, default=42)
    return args.parse_args()


def main() -> None:
    args = parse_args()

    output_path = os.path.join(args.output_path, args.paraphrase_model, str(args.fold))
    os.makedirs(output_path, exist_ok=True)

    if args.paraphrase_model == "DipperParaphraser":
        dp = DipperParaphraser()
    else:
        raise ValueError(f"Paraphrase model {args.paraphrase_model} not supported")

    # Load cross validation sets
    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)

    set_validation = sets[0][args.fold]["validation"]
    paraphrases = []
    gen_text = []

    #Sample 100 sentences from each class for the purposes of this analysis
    unique_labels = {label for _, label in set_validation}
    random.seed(args.seed)
    
    for label in unique_labels:
        #We are sampling num_samples_per_class sentences from each class to paraphrase, for our ablation study.
        idx_class = [idx for idx, (sentence, l) in enumerate(set_validation) if l == label]
        idx_class_sampled = random.sample(idx_class, args.num_samples_per_class)
        
        for idx in idx_class_sampled:
            sentence = set_validation[idx][0]
            label = set_validation[idx][1]
            paraphrased_text = dp.paraphrase(sentence, lex_diversity=args.lex_diversity, order_diversity=args.order_diversity, do_sample=args.do_sample, top_p=args.top_p, top_k=args.top_k, max_length=args.max_length)        
            paraphrases.append({"sentence": sentence, "paraphrased_sentence": paraphrased_text, "label": label, "original_order_idx": idx})
            gen_text.append((paraphrased_text, label))
            
            if len(paraphrases) % 100 == 0:
                with open(f"{output_path}/paraphrases.json", "w") as f:
                    json.dump(paraphrases, f)
                with open(f"{output_path}/paraphrases_for_generation.pkl", "wb") as f:
                    pickle.dump(gen_text, f)
    
    with open(f"{output_path}/paraphrases.json", "w") as f:
        json.dump(paraphrases, f)
    with open(f"{output_path}/paraphrases_for_generation.pkl", "wb") as f:
        pickle.dump(gen_text, f)

    #Save experiments metadata
    metadata = {
        "paraphrase_model": args.paraphrase_model,
        "fold": args.fold,
        "lex_diversity": args.lex_diversity,
        "order_diversity": args.order_diversity,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_length": args.max_length,
        "do_sample": args.do_sample,
        "num_samples_per_class": args.num_samples_per_class
    }
    with open(f"{output_path}/metadata.json", "w") as f:
        json.dump(metadata, f)


if __name__ == "__main__":
    main()
