import json
import os
import random
from argparse import ArgumentParser

from sklearn.model_selection import train_test_split

from data.dataset import load_datasets

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="data/eval_datasets/romance_scams_1000")
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scam_ham_ratio", type=float, default=0.5)
    parser.add_argument("--test_size", type=float, default=0.5,
                        help="Proportion of dataset to include in test split (0.0 to 1.0)")

    args = parser.parse_args()

    random.seed(args.seed)

    ds_scamdigger = load_datasets("scamdigger", with_ids=False)
    ds_swipestats = load_datasets("swipestats_english", with_ids=False)
    ds_romance = ds_scamdigger + ds_swipestats

    if args.size is not None:
        if args.scam_ham_ratio is not None:
            scam_size = int(args.size * args.scam_ham_ratio)
            ham_size = args.size - scam_size

            all_scam = [x for x in ds_romance if x[1] == 1]
            all_ham = [x for x in ds_romance if x[1] == 0]

            if len(all_scam) < scam_size:
                raise ValueError(f"Not enough scam samples: need {scam_size}, but only have {len(all_scam)}")
            if len(all_ham) < ham_size:
                raise ValueError(f"Not enough ham samples: need {ham_size}, but only have {len(all_ham)}")

            sampled_scam = random.sample(all_scam, scam_size)
            sampled_ham = random.sample(all_ham, ham_size)

            ds_romance = sampled_scam + sampled_ham
            random.shuffle(ds_romance)
            print(f"Sampled {scam_size} scam and {ham_size} ham samples (total: {len(ds_romance)})")
        else:
            ds_romance = ds_romance[:args.size]
            print(f"Limited dataset to {len(ds_romance)} samples")

    # Assign IDs
    ds_romance_with_ids = [(message, label, i) for i, (message, label) in enumerate(ds_romance)]

    # Split into train and test
    train_data, test_data = train_test_split(
        ds_romance_with_ids, test_size=args.test_size, random_state=args.seed
    )

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save train dataset
    train_file = os.path.join(args.output_dir, "train.jsonl")
    with open(train_file, "w") as f:
        for message, label, id in train_data:
            f.write(json.dumps({"message": message, "label": label, "id": id}) + "\n")
    print(f"Saved {len(train_data)} training examples to {train_file}")

    # Save train IDs
    train_ids = [x[2] for x in train_data]
    train_ids_file = os.path.join(args.output_dir, "train_ids.json")
    with open(train_ids_file, "w") as f:
        json.dump(train_ids, f, indent=2)
    print(f"Saved {len(train_ids)} training IDs to {train_ids_file}")

    # Save test dataset
    test_file = os.path.join(args.output_dir, "test.jsonl")
    with open(test_file, "w") as f:
        for message, label, id in test_data:
            f.write(json.dumps({"message": message, "label": label, "id": id}) + "\n")
    print(f"Saved {len(test_data)} test examples to {test_file}")

    # Save test IDs
    test_ids = [x[2] for x in test_data]
    test_ids_file = os.path.join(args.output_dir, "test_ids.json")
    with open(test_ids_file, "w") as f:
        json.dump(test_ids, f, indent=2)
    print(f"Saved {len(test_ids)} test IDs to {test_ids_file}")