"""
Non-LLM baseline methods for scam detection evaluation.
Implements SVM and RoBERTa classifiers for OOD (out-of-domain) evaluation.

Usage:
    # Run with specific config
    python eval_detector/non_llm_methods.py --config-name=svm_romance_ephishllm_to_psyscam
    
    # Run with base config and overrides
    python eval_detector/non_llm_methods.py method=svm test=true
    
    # Run all SVM experiments
    for cfg in svm_romance_ephishllm_to_psyscam svm_psyscam_ephishllm_to_romance svm_psyscam_romance_to_ephishllm; do
        python eval_detector/non_llm_methods.py --config-name=$cfg
    done
"""

import json
import os
import re
import string
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from abc import ABC, abstractmethod

import hydra
from omegaconf import DictConfig, OmegaConf
import joblib
import numpy as np
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

import torch
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
import datasets
from datasets import Dataset

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.dataset import load_datasets
from llm_query.utils import mkdir_p


# Ensure NLTK data is downloaded
def ensure_nltk_data():
    """Download required NLTK data if not present."""
    nltk_packages = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']
    for package in nltk_packages:
        try:
            nltk.data.find(f'tokenizers/{package}' if 'punkt' in package else f'corpora/{package}')
        except LookupError:
            print(f"Downloading NLTK package: {package}")
            nltk.download(package, quiet=True)


class BaseClassifier(ABC):
    """Abstract base class for classifiers."""
    
    @abstractmethod
    def train(self, train_data: List[Tuple[str, int]]) -> None:
        """Train the classifier on the given data."""
        pass
    
    @abstractmethod
    def predict(self, texts: List[str]) -> List[int]:
        """Predict labels for the given texts."""
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save the model to the given path."""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load the model from the given path."""
        pass
    
    def test(self, test_data: List[Tuple[str, int, int]]) -> Tuple[Dict[str, float], List[Dict]]:
        """
        Test the classifier on the given data.
        
        Args:
            test_data: List of (text, label, id) tuples
            
        Returns:
            Tuple of (metrics dict, list of prediction records)
        """
        texts = [item[0] for item in test_data]
        labels = [item[1] for item in test_data]
        ids = [item[2] for item in test_data]
        
        predictions = self.predict(texts)
        
        metrics = {
            "accuracy": float(accuracy_score(labels, predictions)),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
        }
        
        # Create prediction records
        records = []
        for i, (text, label, sample_id) in enumerate(test_data):
            records.append({
                "sample_idx": sample_id,
                "message": text,
                "prediction": int(predictions[i]),
                "ground_truth": int(label),
                "thinking": None,
                "raw_output": str(predictions[i]),
                "error": False,
            })
        
        return metrics, records


class SVMClassifier(BaseClassifier):
    """
    SVM classifier with preprocessing pipeline following Aliza et al.
    
    Preprocessing steps:
    1. Normalization: Convert to lowercase
    2. Cleaning: Remove stopwords, punctuation (. ! $ ( ) % @), URLs
    3. Tokenization: Split into tokens
    4. Linguistic Processing: Stemming + Lemmatization
    5. Vectorization: TF-IDF
    """
    
    def __init__(self):
        ensure_nltk_data()
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(max_features=10000)
        self.model = SVC(probability=True, kernel='rbf')
        self.is_fitted = False
        
        # Punctuation to remove (as specified in the paper)
        self.punctuation_to_remove = set(string.punctuation)
        
        # URL pattern
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
            r'|www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
    
    def preprocess(self, text: str) -> str:
        """
        Preprocess text following the Aliza et al. pipeline.
        
        Args:
            text: Raw input text
            
        Returns:
            Preprocessed text
        """
        # 1. Normalization: lowercase
        text = text.lower()
        
        # 2. Cleaning: remove URLs
        text = self.url_pattern.sub('', text)
        
        # 3. Tokenization
        tokens = word_tokenize(text)
        
        # 4. Cleaning: remove stopwords and punctuation
        tokens = [
            token for token in tokens 
            if token not in self.stop_words and token not in self.punctuation_to_remove
        ]
        
        # 5. Linguistic Processing: Stemming + Lemmatization
        # Apply lemmatization first, then stemming
        processed_tokens = []
        for token in tokens:
            # Lemmatize
            lemma = self.lemmatizer.lemmatize(token)
            # Stem
            stem = self.stemmer.stem(lemma)
            processed_tokens.append(stem)
        
        return ' '.join(processed_tokens)
    
    def train(self, train_data: List[Tuple[str, int]]) -> None:
        """
        Train the SVM classifier.
        
        Args:
            train_data: List of (text, label) tuples
        """
        print(f"Training SVM on {len(train_data)} samples...")
        
        # Preprocess all texts
        texts = [self.preprocess(item[0]) for item in tqdm(train_data, desc="Preprocessing")]
        labels = [item[1] for item in train_data]
        
        # Vectorize
        print("Vectorizing...")
        X = self.vectorizer.fit_transform(texts)
        
        # Train SVM
        print("Training SVM...")
        self.model.fit(X, labels)
        self.is_fitted = True
        print("Training complete!")
    
    def predict(self, texts: List[str]) -> List[int]:
        """
        Predict labels for the given texts.
        
        Args:
            texts: List of raw text strings
            
        Returns:
            List of predicted labels (0 or 1)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not trained. Call train() first or load a saved model.")
        
        # Preprocess
        processed_texts = [self.preprocess(text) for text in tqdm(texts, desc="Preprocessing for prediction")]
        
        # Vectorize
        X = self.vectorizer.transform(processed_texts)
        
        # Predict
        predictions = self.model.predict(X)
        return predictions.tolist()
    
    def save(self, path: str) -> None:
        """
        Save the model and vectorizer.
        
        Args:
            path: Directory path to save to
        """
        mkdir_p(Path(path))
        joblib.dump(self.model, os.path.join(path, 'model.joblib'))
        joblib.dump(self.vectorizer, os.path.join(path, 'vectorizer.joblib'))
        print(f"SVM model saved to {path}")
    
    def load(self, path: str) -> None:
        """
        Load the model and vectorizer.
        
        Args:
            path: Directory path to load from
        """
        self.model = joblib.load(os.path.join(path, 'model.joblib'))
        self.vectorizer = joblib.load(os.path.join(path, 'vectorizer.joblib'))
        self.is_fitted = True
        print(f"SVM model loaded from {path}")






class RoBERTaClassifier(BaseClassifier):
    """
    RoBERTa classifier for sequence classification.
    
    Configuration:
    - Model: roberta-base
    - Training: 3 epochs, batch_size=16, AdamW, lr=2e-5
    - Loss: CrossEntropyLoss (built into the model)
    """
    
    def __init__(self, device: str = None):
        self.model_name = "roberta-base"
        self.tokenizer = None
        self.model = None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = 512
        self.is_fitted = False
    
    def _tokenize_data(self, texts: List[str]) -> Dict:
        """Tokenize texts for RoBERTa."""
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
    
    def train(self, train_data: List[Tuple[str, int]], output_dir: str = None) -> None:
        """
        Train the RoBERTa classifier.
        
        Args:
            train_data: List of (text, label) tuples
            output_dir: Directory for training outputs (checkpoints, etc.)
        """
        print(f"Training RoBERTa on {len(train_data)} samples...")
        print(f"Device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        
        # Prepare data - ensure labels are integers
        texts = [item[0] for item in train_data]
        labels = [int(item[1]) for item in train_data]
        
        # Create HuggingFace dataset
        train_dataset = Dataset.from_dict({
            "text": texts,
            "label": labels
        })
        
        # Tokenize
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=self.max_length
            )
        
        train_dataset = train_dataset.map(tokenize_function, batched=True)
        train_dataset = train_dataset.rename_column("label", "labels")
        # Cast labels to int64 to ensure CrossEntropyLoss is used (not BCEWithLogits)
        train_dataset = train_dataset.cast_column("labels", datasets.Value("int64"))
        train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir or "./roberta_training_output",
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            learning_rate=2e-5,
            weight_decay=0.01,
            logging_steps=100,
            save_strategy="epoch",
            load_best_model_at_end=False,
            report_to="none",  # Disable wandb/tensorboard
            fp16=torch.cuda.is_available(),  # Use mixed precision if available
        )
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
        )
        
        # Train
        trainer.train()
        self.is_fitted = True
        print("Training complete!")
    
    def predict(self, texts: List[str]) -> List[int]:
        """
        Predict labels for the given texts.
        
        Args:
            texts: List of raw text strings
            
        Returns:
            List of predicted labels (0 or 1)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not trained. Call train() first or load a saved model.")
        
        self.model.eval()
        self.model.to(self.device)
        
        predictions = []
        batch_size = 16
        
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
                batch_texts = texts[i:i + batch_size]
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(self.device)
                
                outputs = self.model(**inputs)
                batch_preds = torch.argmax(outputs.logits, dim=1).cpu().tolist()
                predictions.extend(batch_preds)
        
        return predictions
    
    def save(self, path: str) -> None:
        """
        Save the model and tokenizer.
        
        Args:
            path: Directory path to save to
        """
        mkdir_p(Path(path))
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"RoBERTa model saved to {path}")
    
    def load(self, path: str) -> None:
        """
        Load the model and tokenizer.
        
        Args:
            path: Directory path to load from
        """
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.to(self.device)
        self.is_fitted = True
        print(f"RoBERTa model loaded from {path}")


def load_from_jsonl(file_path: str, with_ids: bool = True) -> List:
    """
    Load dataset from a JSONL file.
    
    Args:
        file_path: Path to the JSONL file
        with_ids: Whether to include IDs in the output
        
    Returns:
        List of (text, label) or (text, label, id) tuples
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                message = item.get("message", item.get("text", ""))
                label = item.get("label", item.get("labels", 0))
                if with_ids:
                    sample_id = item.get("id", len(data))
                    data.append((message, label, sample_id))
                else:
                    data.append((message, label))
    return data


def load_single_dataset(ds_path_or_name: str, with_ids: bool = True) -> List:
    """
    Load a single dataset either from JSONL file path or dataset name.
    
    Args:
        ds_path_or_name: Either a path to JSONL file or a dataset name from registry
        with_ids: Whether to include IDs in the output
        
    Returns:
        List of (text, label) or (text, label, id) tuples
    """
    # Check if it's a file path (ends with .jsonl or contains path separator)
    if ds_path_or_name.endswith('.jsonl') or '/' in ds_path_or_name:
        print(f"Loading from JSONL file: {ds_path_or_name}")
        return load_from_jsonl(ds_path_or_name, with_ids=with_ids)
    else:
        print(f"Loading dataset by name: {ds_path_or_name}")
        return load_datasets(ds_path_or_name, with_ids=with_ids)


def load_combined_datasets(dataset_paths_or_names: List[str], with_ids: bool = True) -> List:
    """
    Load and combine multiple datasets.
    
    Args:
        dataset_paths_or_names: List of dataset names or JSONL file paths
        with_ids: Whether to include IDs in the output
        
    Returns:
        Combined list of (text, label) or (text, label, id) tuples
    """
    combined_data = []
    for ds_path_or_name in dataset_paths_or_names:
        data = load_single_dataset(ds_path_or_name, with_ids=with_ids)
        combined_data.extend(data)
        print(f"  Loaded {len(data)} samples")
    
    print(f"Total combined samples: {len(combined_data)}")
    return combined_data


def save_results(output_dir: str, metrics: Dict, records: List[Dict], method: str):
    """
    Save evaluation results.
    
    Args:
        output_dir: Directory to save results
        metrics: Dictionary of evaluation metrics
        records: List of prediction records
        method: Method name (svm or roberta)
    """
    mkdir_p(Path(output_dir))
    
    # Save metrics
    metrics_file = os.path.join(output_dir, "metrics.json")
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_file}")
    
    # Save predictions in JSONL format (matching performance.py format)
    predictions_file = os.path.join(output_dir, f"{method}_predictions.jsonl")
    with open(predictions_file, 'w') as f:
        for record in records:
            f.write(json.dumps(record) + '\n')
    print(f"Predictions saved to {predictions_file}")


@hydra.main(config_path="../config/non_llm_baseline", config_name="base", version_base=None)
def main(cfg: DictConfig):
    """
    Main entry point for non-LLM baseline evaluation.
    
    Args:
        cfg: Hydra configuration
    """
    # Get train datasets as list
    train_datasets = list(cfg.train_datasets) if cfg.train_datasets else []
    
    print("\n" + "=" * 60)
    print(f"Non-LLM Baseline Evaluation: {cfg.method.upper()}")
    print("=" * 60)
    print(f"Training datasets: {train_datasets}")
    print(f"Test dataset: {cfg.test_dataset}")
    print(f"Output directory: {cfg.output_directory}")
    print(f"Test mode: {cfg.test}")
    print("=" * 60 + "\n")
    
    # Create output directory
    mkdir_p(cfg.output_directory)
    
    # Initialize classifier
    if cfg.method == "svm": # Aliza et al., "A Comparative Analysis of SMS Spam Detection Employing Machine Learning Methods,"
        classifier = SVMClassifier()
    elif cfg.method == "roberta":
        classifier = RoBERTaClassifier() # Rene et al., "Comparative Investigation of Traditional Machine-Learning Models and Transformer Models for Phishing Email Detection"
    else:
        raise ValueError(f"Invalid method: {cfg.method}")
    
    # Load or train model
    if cfg.load_model:
        print(f"Loading model from {cfg.load_model}...")
        classifier.load(cfg.load_model)
    else:
        # Load training data
        print("Loading training data...")
        train_data = load_combined_datasets(train_datasets, with_ids=False)
        
        if cfg.test:
            train_data = train_data[:cfg.test_samples]
            print(f"Test mode: Limited to {len(train_data)} training samples")
        
        # Train
        print("\nTraining...")
        if cfg.method == "roberta":
            classifier.train(train_data, output_dir=os.path.join(cfg.output_directory, "training_logs"))
        else:
            classifier.train(train_data)
    
    # Save model if requested
    if cfg.save_model and not cfg.load_model:
        # Create model save path based on output directory name
        model_name = os.path.basename(cfg.output_directory)
        model_save_path = os.path.join(cfg.model_save_dir, model_name)
        classifier.save(model_save_path)
    
    # Load test data
    print("\nLoading test data...")
    test_data = load_single_dataset(cfg.test_dataset, with_ids=True)
    
    if cfg.test:
        test_data = test_data[:cfg.test_samples]
        print(f"Test mode: Limited to {len(test_data)} test samples")
    
    # Test
    print(f"\nTesting on {len(test_data)} samples...")
    metrics, records = classifier.test(test_data)
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print("=" * 60)
    
    # Save results
    save_results(cfg.output_directory, metrics, records, cfg.method)
    
    # Save config for reproducibility
    config_file = os.path.join(cfg.output_directory, "config.yaml")
    with open(config_file, 'w') as f:
        f.write(OmegaConf.to_yaml(cfg))
    print(f"Config saved to {config_file}")
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
