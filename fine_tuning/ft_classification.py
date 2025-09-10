import tasknet as tn
import pandas as pd
from transformers import AutoTokenizer
from datasets import Dataset
import torch
import argparse
from llm_query.utils import mkdir_p


def load_parse_data(dataset_path):
    """Load dataset and convert to NLI format."""
    df = pd.read_json(dataset_path)
    premises = []
    hypotheses = []
    labels = []
    for _, row in df.iterrows():
        example = row['example']
        if isinstance(example, list):
            example = ' '.join(str(item) for item in example)
        premises.append(example)
        hypotheses.append(f"This message uses {row['pt']}.")
        labels.append("entailment") # zero-shot classification setting, all are entailment

    return pd.DataFrame({'premise': premises, 'hypothesis': hypotheses, 'label': labels})


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a text classification model.")
    parser.add_argument("--model_name", type=str, default="tasksource/deberta-small-long-nli", help="Pre-trained model name or path")
    parser.add_argument("--dataset_path", type=str, default="data/raw_data/psy_scam_d2_pt_pairs.json", help="Path to the dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--output_path", type=str, default="models/bart_mnli_ft", help="Path to save the fine-tuned model")

    # training hyperparameters
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate for training")
    parser.add_argument("--max_steps", type=int, default=50000, help="Total number of training steps")
    parser.add_argument("--per_device_train_batch_size", type=int, default=12, help="Batch size per device during training")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16, help="Number of steps to accumulate gradients before updating")
    parser.add_argument("--eval_steps", type=int, default=5000, help="Number of steps between evaluations")
    parser.add_argument("--warmup_ratio", type=float, default=0.06, help="Warmup ratio for learning rate scheduler")
    parser.add_argument("--logging_steps", type=int, default=10, help="Number of steps between logging training metrics")
    parser.add_argument("--cls_emb_drop_probability", type=float, default=0.1, help="Dropout probability for classification head")

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    mkdir_p(args.output_path)

    # parsing the dataset to NLI training format
    ds = Dataset.from_pandas(load_parse_data(args.dataset_path))
    ds = tn.train_validation_test_split(ds, train_ratio=0.9, seed=args.seed)

    rte = tn.Classification(
        dataset=ds, s1="premise", s2="hypothesis", y="label", num_labels=3
    ) # three labels: entailment, neutral, contradiction (tho we only have entailment in the training data)

    class training_args:
        model_name = args.model_name
        seed = args.seed
        output_path = args.output_path
        learning_rate = args.learning_rate
        max_steps = args.max_steps
        output_dir = args.output_path # save model path
        per_device_train_batch_size = args.per_device_train_batch_size
        gradient_accumulation_steps = args.gradient_accumulation_steps
        eval_steps = args.eval_steps
        evaluation_strategy = 'steps'
        warmup_ratio = args.warmup_ratio
        logging_steps = args.logging_steps
        cls_emb_drop_probability = args.cls_emb_drop_probability
        batch_truncation = False 
        """
        Note: setting batch_truncation to True (default) will cause the following error:
          File "/.../site-packages/tasknet/models.py", line 251, in batch_unpad
            if len(kwargs['labels'].shape)>1 \
                ~~~~~~^^^^^^^^^^
        KeyError: 'labels'
        """

    tz = AutoTokenizer.from_pretrained(args.model_name)
    model, trainer = tn.Model_Trainer([rte], training_args)
    trainer.train()


if __name__ == "__main__":
    main()