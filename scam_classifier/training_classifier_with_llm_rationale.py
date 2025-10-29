# forked from training_classifier.py
# this script is used to train a classifier with LLM annotated PT rationale
from scam_classifier.training_classifier import *
from scam_classifier.extract_rationale import load_llm_annotated_pt_rationale

@hydra.main(config_path="../config/scam_classifier", config_name="llm_annotated_rationale", version_base=None)
def main(cfg: DictConfig):
    
    # Initialize wandb if enabled
    if cfg.use_wandb:
        # Convert Hydra config to a plain container to satisfy wandb's JSON serialization
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        wandb.init(
            entity=cfg.wandb_team,
            project=cfg.wandb_project,
            config=cfg_dict,
            name=f"scam_classifier_{cfg.model.name}_{cfg.model.lambda_er}",
            tags=[cfg.model.attribution_type, *cfg.wandb_tags]
        )
        
        # Log the Hydra config file as an artifact
        config_artifact = wandb.Artifact(
            name=f"hydra_config_{cfg.model.name}_{cfg.model.lambda_er}",
            type="config",
            description="Hydra configuration file used for training"
        )
        
        # Create a temporary file with the resolved config
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as tmp_file:
            # Convert OmegaConf to YAML string and write to temp file
            config_yaml = OmegaConf.to_yaml(cfg)
            tmp_file.write(config_yaml)
            tmp_file_path = tmp_file.name
        
        # Add the config file to the artifact
        config_artifact.add_file(tmp_file_path, "hydra_config.yaml")
        
        # Also try to add the original config file if it exists
        original_config_path = "config/scam_classifier/default.yaml"
        if os.path.exists(original_config_path):
            config_artifact.add_file(original_config_path, "original_config.yaml")
        
        wandb.log_artifact(config_artifact)
        
        # Clean up the temporary file
        os.unlink(tmp_file_path)
    
    dataset = load_llm_annotated_pt_rationale(cfg.dataset.path, cfg.dataset.pt_to_extract)
    dataset = dataset.train_test_split(test_size=1-cfg.dataset.train_ratio, seed=cfg.seed)

    train_ds, test_ds = dataset["train"], dataset["test"]

    # dataset structure: {message, labels, sentences, feature_scores}
    # message: str
    # labels: int
    # chunks: List[str] # list of chunks in the message (sentences, tokens, or words)
    # feature_scores: List[List[float]] # feature scores for each unit of text (token or word)

    # ------------------- Tokenize datasets & init model -------------------

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    
    # Initialize model with ER loss
    print(f"Loading model with ER loss: {cfg.model.name}")
    model = ScamClassifier(
        model_name_or_path=cfg.model.name,
        attribution_type=cfg.model.attribution_type,
        num_labels=cfg.model.num_labels,
        lambda_er=cfg.model.lambda_er
    )


    # Tokenize datasets
    print("Tokenizing datasets...")
    max_length = min(cfg.dataset.max_length, model.config.max_position_embeddings)
    tokenized_train = train_ds.map(
        lambda x: tokenize_function_with_feature_score(x, tokenizer, text_key="text", max_length=max_length),
        batched=True,
        remove_columns=['text', 'chunks', 'feature_score_aggregated'],
    )
    tokenized_val = test_ds.map(
        lambda x: tokenize_function_with_feature_score(x, tokenizer, text_key="text", max_length=max_length),
        batched=True,
        remove_columns=['text', 'chunks', 'feature_score_aggregated']
    )

    # print column names
    print(f"Tokenized train dataset column names: {tokenized_train.column_names}")
    print(f"Tokenized val dataset column names: {tokenized_val.column_names}")

    # print first row of tokenized train dataset
    print(f"First row of tokenized train dataset: {tokenized_train[0]}")
    print(f"First row of tokenized val dataset: {tokenized_val[0]}")
    
    # Custom data collator
    data_collator = DataCollatorWithPaddingAndFeatureScore(
        tokenizer=tokenizer,
        padding=True
    )

    # ------------------- Training -------------------
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=cfg.training.output_path,
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.training.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        warmup_ratio=cfg.training.warmup_ratio,
        learning_rate=cfg.training.learning_rate,
        logging_dir=f"{cfg.training.output_path}/logs",
        logging_steps=cfg.training.logging_steps,
        eval_strategy=cfg.training.eval_strategy,
        save_strategy=cfg.training.save_strategy,
        save_total_limit=cfg.training.save_total_limit,
        metric_for_best_model=cfg.training.metric_for_best_model,
        greater_is_better=cfg.training.greater_is_better,
        seed=cfg.seed,
        fp16=cfg.training.fp16,
        dataloader_num_workers=cfg.training.dataloader_num_workers,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=["wandb"] if cfg.use_wandb else "none",
    )
    
    # Initialize custom trainer
    trainer = ERTrainer(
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
    
    # Save final model
    print(f"Saving model to {cfg.training.output_path}")
    trainer.save_model(cfg.training.output_path)
    tokenizer.save_pretrained(cfg.training.output_path)
    
    # Log model artifacts to wandb
    if cfg.use_wandb:
        # Log the final model as an artifact
        model_artifact = wandb.Artifact(
            name=f"scam_classifier_model_{cfg.model.name}_{cfg.model.lambda_er}",
            type="model",
            description=f"Scam classifier with ER loss (lambda_er={cfg.model.lambda_er})"
        )
        model_artifact.add_dir(cfg.training.output_path)
        wandb.log_artifact(model_artifact)
        
        # Log training configuration
        wandb.config.update({
            "final_model_path": cfg.training.output_path,
            "model_architecture": cfg.model.name,
            "attribution_type": cfg.model.attribution_type,
            "lambda_er": cfg.model.lambda_er,
            "num_labels": cfg.model.num_labels,
            "training_epochs": cfg.training.num_train_epochs,
            "learning_rate": cfg.training.learning_rate,
            "batch_size": cfg.training.per_device_train_batch_size,
            "max_length": cfg.dataset.max_length,
            "datasets": cfg.dataset.names,
            "hydra_config_resolved": OmegaConf.to_yaml(cfg)
        }, allow_val_change=True)
        
        # Finish wandb run
        wandb.finish()
    
    print("Training completed!")


if __name__ == "__main__":
    main()