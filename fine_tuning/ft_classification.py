import pandas as pd
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EvalPrediction
)
from datasets import Dataset, DatasetDict
import torch
import argparse
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import os
from llm_query.utils import mkdir_p



def load_parse_data(dataset_path):
    """Load dataset and convert to NLI format."""
    df = pd.read_json(dataset_path)
    premises = []
    hypotheses = []
    labels = []

    pt_list = df['pt'].unique().tolist()
    
    for _, row in df.iterrows():
        example = row['example']
        if isinstance(example, list):
            example = ' '.join(str(item) for item in example)
        premises.append(example)
        hypotheses.append(f"This message uses {row['pt']}.")
        labels.append(0)  # 0 for entailment (using integer labels)

        # add negative for this example with a randomly chosen different pt
        negative_pt = np.random.choice([pt for pt in pt_list if pt != row['pt']])
        hypotheses.append(f"This message uses {negative_pt}.")
        premises.append(example)
        labels.append(2)  # 2 for contradiction (using integer labels)
    
    return pd.DataFrame({
        'premise': premises, 
        'hypothesis': hypotheses, 
        'label': labels
    })


def train_validation_split(df, train_ratio=0.9, seed=42):
    """Split dataframe into train and validation sets."""
    np.random.seed(seed)
    shuffled_indices = np.random.permutation(len(df))
    train_size = int(len(df) * train_ratio)
    
    train_indices = shuffled_indices[:train_size]
    val_indices = shuffled_indices[train_size:]
    
    train_df = df.iloc[train_indices].reset_index(drop=True)
    val_df = df.iloc[val_indices].reset_index(drop=True)
    
    return train_df, val_df


def tokenize_function(examples, tokenizer, max_length=512):
    """Tokenize premise-hypothesis pairs for NLI."""
    # For NLI tasks, we concatenate premise and hypothesis with [SEP] token
    return tokenizer(
        examples['premise'],
        examples['hypothesis'],
        truncation=True,
        padding=False,  # We'll use dynamic padding with DataCollator
        max_length=max_length,
        return_token_type_ids=True if 'token_type_ids' in tokenizer.model_input_names else False
    )


def compute_metrics(eval_pred: EvalPrediction):
    """Compute evaluation metrics."""
    predictions = np.argmax(eval_pred.predictions, axis=1)
    labels = eval_pred.label_ids
    
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a text classification model for NLI.")
    parser.add_argument("--model_name", type=str, default="tasksource/deberta-small-long-nli", 
                        help="Pre-trained model name or path")
    parser.add_argument("--dataset_path", type=str, default="data/raw_data/psy_scam_d2_pt_pairs.json", 
                        help="Path to the dataset")
    parser.add_argument("--seed", type=int, default=42, 
                        help="Random seed for reproducibility")
    parser.add_argument("--output_path", type=str, default="models/deberta_nli_ft", 
                        help="Path to save the fine-tuned model")
    
    # Training hyperparameters
    parser.add_argument("--learning_rate", type=float, default=2e-5, 
                        help="Learning rate for training")
    parser.add_argument("--per_device_train_batch_size", type=int, default=12, 
                        help="Batch size per device during training")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16, 
                        help="Batch size per device during evaluation")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16, 
                        help="Number of steps to accumulate gradients before updating")
    parser.add_argument("--eval_steps", type=int, default=5000, 
                        help="Number of steps between evaluations")
    parser.add_argument("--warmup_ratio", type=float, default=0.06, 
                        help="Warmup ratio for learning rate scheduler")
    parser.add_argument("--logging_steps", type=int, default=10, 
                        help="Number of steps between logging training metrics")
    parser.add_argument("--save_steps", type=int, default=5000, 
                        help="Number of steps between saving checkpoints")
    parser.add_argument("--max_length", type=int, default=512, 
                        help="Maximum sequence length")
    parser.add_argument("--train_ratio", type=float, default=0.9, 
                        help="Ratio of data to use for training")
    parser.add_argument("--num_train_epochs", type=int, default=5, 
                        help="Number of training epochs (overrides max_steps if set)")
    # New W&B arguments
    parser.add_argument("--use_wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb_project", type=str, default="scam-detect-nli", help="W&B project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Optional W&B run name")

    args = parser.parse_args()

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Optional W&B init (before TrainingArguments so report_to is accurate)
    if args.use_wandb:
        try:
            import wandb  # type: ignore
            wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
        except ImportError:
            print("wandb not installed. Proceeding without W&B logging.")
            args.use_wandb = False

    # Create output directory
    mkdir_p(args.output_path)

    # Load and parse dataset
    print("Loading dataset...")
    df = load_parse_data(args.dataset_path)
    
    # Split into train and validation
    print("Splitting dataset...")
    train_df, val_df = train_validation_split(df, train_ratio=args.train_ratio, seed=args.seed)
    
    # Convert to Hugging Face Dataset format
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)
    
    # Load tokenizer and model
    print(f"Loading tokenizer and model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3,
    )
    
    # Tokenize datasets
    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer, args.max_length),
        batched=True,
        remove_columns=['premise', 'hypothesis']
    )
    
    tokenized_val = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer, args.max_length),
        batched=True,
        remove_columns=['premise', 'hypothesis']
    )
    
    # Data collator for dynamic padding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_path,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        learning_rate=args.learning_rate,
        logging_dir=f"{args.output_path}/logs",
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=args.seed,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=1,
        remove_unused_columns=False,
        report_to=["wandb"] if args.use_wandb else "none",
        run_name=args.wandb_run_name if args.use_wandb else None
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Save the final model
    print(f"Saving model to {args.output_path}")
    trainer.save_model(args.output_path)
    tokenizer.save_pretrained(args.output_path)
    
    # Evaluate on validation set
    print("Final evaluation...")
    eval_results = trainer.evaluate()
    print(f"Evaluation results: {eval_results}")
    
    # Save evaluation results
    with open(f"{args.output_path}/eval_results.txt", "w") as f:
        for key, value in eval_results.items():
            f.write(f"{key}: {value}\n")
    
    print("Training completed!")


if __name__ == "__main__":
    main()