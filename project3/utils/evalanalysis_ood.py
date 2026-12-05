import json
import os

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluate_predictions(output_path, model_name, instruction_type,
                         experiment_name="baseline", dataset="paws", print_results=True):
    """A function that processes the predictions given the path you have used to save 
    the predictions and the model name and instruction type you have used,
    and returns the classification scores for each assessed fold"""

    predictions = os.listdir(output_path)

    prefix = f"{model_name}_{experiment_name}_{dataset}_{instruction_type}_"
    predictions = [
        p for p in predictions
        if p.startswith(prefix) and p.endswith(".json")
    ]

    #Load predictions
    predictions_list = [(p.split("_")[-1].replace(".json", ""),json.load(open(f"{output_path}/{p}", "r"))) for p in predictions]
    
    dict_performance = {}
    p = []
    for i in range(len(predictions_list)):
        fold, predictions = predictions_list[i]
        p.append(predictions)

        preds = []
        gold = []
        for v in predictions.values():
            preds.append(v["predicted_label"])
            gold.append(v["label"])

        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, average="macro"),
            "recall": recall_score(gold, preds, average="macro"),
            "f1": f1_score(gold, preds, average="macro"),
            "invalid_rate": preds.count(-1) / len(preds)
        }
    
    if print_results:
        for fold, result in dict_performance.items():
            print(f"Fold {fold}:")
            print(f"Accuracy: {result['accuracy']}")
            print(f"Precision: {result['precision']}")
            print(f"Recall: {result['recall']}")
            print(f"F1: {result['f1']}")
            print("--------------------------------")
        
    return dict_performance

def change_rate(original_path, swapped_path):
    with open(original_path) as f:
        original = json.load(f)

    with open(swapped_path) as f:
        swapped = json.load(f)

    assert original.keys() == swapped.keys()

    flips = sum(original[k]["predicted_label"] != swapped[k]["predicted_label"] for k in original)
    return flips / len(original)

