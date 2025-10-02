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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import os
from llm_query.utils import mkdir_p
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig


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


@hydra.main(config_path="../config/fine_tuning_extractor", config_name="config")
def main(cfg: DictConfig):
    # Set seed for reproducibility
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # Optional W&B init (before TrainingArguments so report_to is accurate)
    if cfg.use_wandb:
        try:
            import wandb  # type: ignore
            wandb.init(project=cfg.wandb_project, name=cfg.wandb_run_name, config=dict(cfg))
        except ImportError:
            print("wandb not installed. Proceeding without W&B logging.")
            cfg.use_wandb = False

    # Create output directory
    mkdir_p(cfg.output_path)

    # Load and parse dataset
    print("Loading dataset...")
    df = load_parse_data(to_absolute_path(cfg.dataset_path))
    
    # Split into train and validation
    print("Splitting dataset...")
    train_df, val_df = train_validation_split(df, train_ratio=cfg.train_ratio, seed=cfg.seed)
    
    # Convert to Hugging Face Dataset format
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)
    
    # Load tokenizer and model
    print(f"Loading tokenizer and model: {cfg.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=3,
    )
    
    # Tokenize datasets
    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer, cfg.max_length),
        batched=True,
        remove_columns=['premise', 'hypothesis']
    )
    
    tokenized_val = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer, cfg.max_length),
        batched=True,
        remove_columns=['premise', 'hypothesis']
    )
    
    # Data collator for dynamic padding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=cfg.output_path,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_ratio=cfg.warmup_ratio,
        learning_rate=cfg.learning_rate,
        logging_dir=f"{cfg.output_path}/logs",
        logging_steps=cfg.logging_steps,
        eval_strategy="epoch",
        save_strategy="no",
        save_total_limit=3,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=cfg.seed,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=1,
        remove_unused_columns=False,
        report_to=["wandb"] if cfg.use_wandb else "none",
        run_name=cfg.wandb_run_name if cfg.use_wandb else None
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
    print(f"Saving model to {cfg.output_path}")
    trainer.save_model(cfg.output_path)
    tokenizer.save_pretrained(cfg.output_path)
    
    # Evaluate on validation set
    print("Final evaluation...")
    eval_results = trainer.evaluate()
    print(f"Evaluation results: {eval_results}")
    
    # Save evaluation results
    with open(f"{cfg.output_path}/eval_results.txt", "w") as f:
        for key, value in eval_results.items():
            f.write(f"{key}: {value}\n")
    
    print("Training completed!")


if __name__ == "__main__":
    main()
