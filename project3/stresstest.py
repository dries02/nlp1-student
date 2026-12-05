import argparse
import os
import pickle
import random


def parse_args():
    args = argparse.ArgumentParser()
    args.add_argument("--fold", type=int, default=0)
    args.add_argument("--input_path", type=str, default="data/cross_validation_sets.pkl")
    args.add_argument("--output_path", type=str, default="data/stress_tests")
    args.add_argument("--num_samples_per_class", type=int, default=100)
    args.add_argument("--seed", type=int, default=42)
    return args.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)

    validation = sets[0][args.fold]["validation"]

    selected_indices = []

    for label in (0, 1):
        indices = [
            i for i, (_, _, y) in enumerate(validation)
            if int(y) == label
        ]
        selected_indices.extend(random.sample(indices, args.num_samples_per_class))

    selected_indices.sort()

    original_pairs = []
    swapped_pairs = []
    identical_pairs = []

    for idx in selected_indices:
        sentence1, sentence2, label = validation[idx]
        label = int(label)

        original_pairs.append((sentence1, sentence2, label))
        swapped_pairs.append((sentence2, sentence1, label))
        identical_pairs.append((sentence1, sentence1, 1))

    output_path = os.path.join(args.output_path, str(args.fold))
    os.makedirs(output_path, exist_ok=True)

    for name, pairs in {
        "original": original_pairs,
        "swapped": swapped_pairs,
        "identical": identical_pairs}.items():
        with open(os.path.join(output_path, f"{name}.pkl"), "wb") as f:
            pickle.dump(pairs, f)

    print(f"Saved {len(original_pairs)} examples per test")


if __name__ == "__main__":
    main()
