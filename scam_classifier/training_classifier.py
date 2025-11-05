import os
# Set tokenizers parallelism to false to avoid warnings when forking
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers.modeling_outputs import SequenceClassifierOutput, ModelOutput
from transformers import AutoModelForSequenceClassification, AutoConfig, AutoTokenizer
from transformers import Trainer, TrainingArguments
import torch
import torch.nn.functional as F
from datasets import load_from_disk
import numpy as np
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
import torch.nn as nn
from torch.nn import CrossEntropyLoss, L1Loss, MSELoss, KLDivLoss
from typing import Any, Optional, Union, Tuple
from dataclasses import dataclass, field
import wandb
import tempfile
from collections import Counter
import shutil

from scam_classifier.extract_rationale import annotate_rationale, ActivatedSumTanhAggregator, SumAggregator
from data.dataset import load_hf_dataset

# all supported attribution types
ATT_TYPE = ["top_layer_attn"]
EXT_TYPE = ["ZeroShotClassifier", "AttributionExtractor"]

@dataclass
class ScamClassifierOutput(ModelOutput):
    """
    Custom output class that extends SequenceClassifierOutput with component losses.
    Note: component losses are tensors (not floats) to work with DataParallel.
    """
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    task_loss: Optional[torch.FloatTensor] = None
    er_loss: Optional[torch.FloatTensor] = None
    lambda_er: Optional[torch.FloatTensor] = None

class CustomClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config):
        super().__init__()
        if config.hidden_size is None:
            if config.hidden_dim is not None:
                config.hidden_size = config.hidden_dim
            else:
                raise ValueError("hidden_size or hidden_dim must be provided by the model config")

        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features[:, 0, :]  # take <s> token (equiv. to [CLS])
        x = self.dense(x)
        x = self.activation(x)
        x = self.out_proj(x)
        return x



class ScamClassifier(torch.nn.Module):
    def __init__(self, model_name_or_path, attribution_type, num_labels=2, lambda_er=1.0, er_loss_function="mae"):
        super().__init__()

        # Store config for Trainer compatibility
        self.config = AutoConfig.from_pretrained(
            model_name_or_path,
            output_hidden_states=True,
            output_attentions=True,
            num_labels=num_labels,
            classifier_dropout=0.0,
        )
        self.config.lambda_er = lambda_er
        self.er_loss_function = er_loss_function
        # Load the pre-trained model
        self.base_model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            num_labels=num_labels,
            output_attentions=True,
            output_hidden_states=True
        )

        if attribution_type not in ATT_TYPE:
            raise ValueError(f"Invalid attribution type: {attribution_type}")
        
        self.attribution_type = attribution_type
        self.classifier = CustomClassificationHead(self.config)
        self.lambda_er = lambda_er
        self.num_labels = num_labels

        
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        feature_score=None,
        return_dict=True,
        **kwargs
    ):
        # Forward through base model
        base_model_args = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_attentions": True,
            "output_hidden_states": True,
            "return_dict": return_dict,
        }
        
        if token_type_ids is not None:
            base_model_args["token_type_ids"] = token_type_ids
        
        outputs = self.base_model(**base_model_args, **kwargs)
        
        # Get the last hidden state (before the classification head)
        sequence_output = outputs.hidden_states[-1]
        logits = self.classifier(sequence_output)
        
        task_loss = None
        er_loss = None
        total_loss = None
        
        # Create a mask for special tokens ([CLS] and [SEP])
        # [CLS] is always the first token (index 0) and [SEP] is always the last non-padding token
        batch_size, seq_len = input_ids.shape
        special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        special_tokens_mask[:, 0] = True  # [CLS] is always at position 0
        
        # Find [SEP] position for each sequence (last non-padding token)
        seq_lengths = attention_mask.sum(dim=1)  # Length of each sequence (including special tokens)
        for i in range(batch_size):
            sep_position = seq_lengths[i] - 1  # [SEP] is at the last position before padding
            special_tokens_mask[i, sep_position] = True
        
        # We want to MASK OUT special tokens, so invert the mask.
        # `True` where it is NOT a special token.
        non_special_tokens_mask = ~special_tokens_mask

        # Compute task loss
        if labels is not None:
            loss_fct = CrossEntropyLoss()
            task_loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1).long())
            # Store for instance tracking (may not work with DataParallel)
            self.last_task_loss = task_loss.item()
            
        # Compute ER loss if feature_score is available
        if task_loss is not None and feature_score is not None:
            attention_weights = outputs.attentions
            if self.attribution_type == "top_layer_attn":
                attribution = self.aggregate_attention(
                    attention_weights, attention_mask, top_layer_only=True
                )
            else:
                raise ValueError(f"Invalid attribution type: {self.attribution_type}")
            
            er_loss = self.compute_er_loss(
                attribution, feature_score, attention_mask, self.er_loss_function,
                non_special_tokens_mask=non_special_tokens_mask
            )

            # Store for instance tracking (may not work with DataParallel)
            self.last_er_loss = er_loss.item()
            
            # Combine losses based on lambda_er
            if self.lambda_er > 0:
                total_loss = task_loss + self.lambda_er * er_loss
            else:
                total_loss = task_loss
        else:
            # No ER loss available
            total_loss = task_loss
            if task_loss is not None:
                # Set er_loss to 0 for tracking purposes
                self.last_er_loss = 0.0
        
        # Return results
        final_loss = total_loss if total_loss is not None else task_loss
        
        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((final_loss,) + output) if final_loss is not None else output

        # Return component losses in our custom output class
        return ScamClassifierOutput(
            loss=final_loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            task_loss=task_loss.detach() if task_loss is not None else None,
            er_loss=torch.tensor(self.last_er_loss, device=logits.device) if hasattr(self, 'last_er_loss') else None,
            lambda_er=torch.tensor(self.lambda_er, device=logits.device)
        )
    
    def aggregate_attention(self, attentions, attention_mask, top_layer_only=True):
        """
        Aggregate attention across layers and heads.
        
        """
        # attentions: list of tensors (batch_size, num_heads, seq_len, seq_len)
        stacked = torch.stack(attentions, dim=0)  # (num_layers, batch, heads, seq, seq)
        
        # Average over layers and heads
        if top_layer_only:
            avg_attention = stacked[-1].mean(dim=1)  # (batch, seq_len, seq_len)
        else:
            avg_attention = stacked.mean(dim=(0, 2))  # (batch, seq_len, seq_len)
        
        # Get attention from [CLS] token (index 0) to all other tokens
        cls_attention = avg_attention[:, 0, :]  # (batch, seq_len)
        
        return cls_attention

    
    def compute_er_loss(self, attributions, rationales, attention_mask, er_loss_function, rational_scaling_factor=100.0, non_special_tokens_mask=None):
        """
        Compute ER divergence between model attention and rationales.

        Reference: Joshi et al. 2022
        https://github.com/INK-USC/ER-Test/blob/38f9c4acf91b8a42c9d97d6e4d59fd70f2529b89/src/utils/losses.py
        """

        # Ensure rationales is float
        rationales = rationales.float()
        attributions = rational_scaling_factor * attributions

        # Combine attention_mask with non_special_tokens_mask if provided
        if non_special_tokens_mask is not None:
            combined_mask = attention_mask.float() * non_special_tokens_mask.float()
        else:
            combined_mask = attention_mask.float()

        # Mask out padding tokens AND special tokens
        attributions = attributions * combined_mask
        rationales = rationales * combined_mask
        
        # Add small epsilon for numerical stability
        eps = 1e-8
        
        if er_loss_function == "kl":
            # For KL divergence, normalize to probability distributions
            # Mask out padding tokens before softmax
            attributions_masked = attributions.clone()
            attributions_masked[combined_mask == 0] = -1e6
            model_probs = F.softmax(attributions_masked, dim=-1)
            
            # Transform rationale to distribution (scale uniformly by rationale_sum)
            rationale_sum = rationales.sum(dim=-1, keepdim=True)
            target_probs = rationales / (rationale_sum + eps)
            
            # KLDivLoss expects log-probabilities as first argument
            model_probs_clamped = model_probs.clamp(min=eps)
            log_model_probs = torch.log(model_probs_clamped)
            kl_div = KLDivLoss(reduction='none')(log_model_probs, target_probs)
            kl_div = kl_div * combined_mask
            loss = kl_div
        elif er_loss_function in ['mse', 'l1', 'l2', 'mae']:
            # For MSE/L1, apply sigmoid to get values in [0,1]
            attributions_sigmoid = F.sigmoid(attributions)
            
            if er_loss_function == "mae" or er_loss_function == "l1":
                # Compute L1 loss
                mae = L1Loss(reduction='none')(attributions_sigmoid, rationales)
                mae = mae * combined_mask
                loss = mae
            elif er_loss_function == "mse" or er_loss_function == "l2":
                # Compute MSE
                mse = MSELoss(reduction='none')(attributions_sigmoid, rationales)
                mse = mse * combined_mask
                loss = mse
        else:
            raise ValueError(f"Invalid ER loss function: {er_loss_function}")

        num_tokens = combined_mask.sum()
        loss = loss.sum() / (num_tokens + eps)

        return loss
    
    # Make it compatible with Trainer's save/load
    def save_pretrained(self, save_directory):
        """Save the model."""
        os.makedirs(save_directory, exist_ok=True)
        
        # Save the base model first
        self.base_model.save_pretrained(save_directory)
        
        # Save the custom classifier head
        torch.save(self.classifier.state_dict(), os.path.join(save_directory, "classifier.pt"))
        
        # Update config with custom attributes and save
        # Important: Don't overwrite the config.json, just update it
        import json
        config_path = os.path.join(save_directory, "config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config_dict = json.load(f)
            # Add our custom fields
            config_dict['lambda_er'] = self.lambda_er
            config_dict['attribution_type'] = self.attribution_type
            with open(config_path, 'w') as f:
                json.dump(config_dict, f, indent=2)
        
    @classmethod
    def from_pretrained(cls, save_directory, device, **kwargs):
        """Load the model."""
        config = AutoConfig.from_pretrained(save_directory)
        lambda_er = kwargs.get('lambda_er', getattr(config, 'lambda_er', 1.0))
        
        # This is a bit of a workaround to call __init__ with the right signature
        # while loading parts of the model from files.
        attribution_type = kwargs.get('attribution_type', getattr(config, 'attribution_type', 'top_layer_attn'))
        model = cls(save_directory, attribution_type=attribution_type, num_labels=config.num_labels, lambda_er=lambda_er)

        # Load the custom classifier head's state dict
        classifier_path = os.path.join(save_directory, "classifier.pt")
        if os.path.exists(classifier_path):
            model.classifier.load_state_dict(torch.load(classifier_path, map_location=device))

        return model
    
    # Trainer compatibility methods
    @property
    def device(self):
        """Get model device for Trainer."""
        return next(self.parameters()).device
    
    def resize_token_embeddings(self, new_num_tokens):
        """Resize token embeddings for Trainer."""
        return self.base_model.resize_token_embeddings(new_num_tokens)
    
    def get_input_embeddings(self):
        """Get input embeddings for Trainer."""
        return self.base_model.get_input_embeddings()
    
    def set_input_embeddings(self, value):
        """Set input embeddings for Trainer."""
        self.base_model.set_input_embeddings(value)


class ERTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Store component losses for logging
        self.current_task_loss = None
        self.current_er_loss = None
        self.current_lambda_er = None
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute loss with proper handling of feature_score / rationale
        """
        labels = inputs.pop("labels", None)
        
        # Forward pass
        outputs = model(**inputs, labels=labels)
        
        loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
        
        # Extract component losses from our custom output class
        if hasattr(outputs, 'task_loss') and outputs.task_loss is not None:
            # Convert tensors to floats (handle both scalar tensors and regular tensors)
            self.current_task_loss = float(outputs.task_loss.mean().item() if outputs.task_loss.dim() > 0 else outputs.task_loss.item())
            self.current_er_loss = float(outputs.er_loss.mean().item() if outputs.er_loss.dim() > 0 else outputs.er_loss.item()) if outputs.er_loss is not None else 0.0
            self.current_lambda_er = float(outputs.lambda_er.mean().item() if outputs.lambda_er.dim() > 0 else outputs.lambda_er.item()) if outputs.lambda_er is not None else 0.0
        
        return (loss, outputs) if return_outputs else loss

    
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """
        Prediction step that handles feature_score / rationale gracefully
        """
        # Ignore variable-length outputs that can't be concatenated across batches
        if ignore_keys is None:
            ignore_keys = []
        
        # Add hidden_states and attentions to ignore_keys since they have variable lengths
        # Also add our custom attributes
        ignore_keys = list(ignore_keys) + ["hidden_states", "attentions", "task_loss", "er_loss", "lambda_er"]
        
        # Store the original forward output before super() processes it
        labels = inputs.get("labels")
        with torch.no_grad():
            outputs = model(**inputs)
            
        # Extract component losses from outputs if available (for eval logging)
        if hasattr(outputs, 'task_loss') and outputs.task_loss is not None:
            if not hasattr(self, '_eval_task_losses'):
                self._eval_task_losses = []
            if not hasattr(self, '_eval_er_losses'):
                self._eval_er_losses = []
            # Convert tensors to floats
            task_loss_val = float(outputs.task_loss.mean().item() if outputs.task_loss.dim() > 0 else outputs.task_loss.item())
            er_loss_val = float(outputs.er_loss.mean().item() if outputs.er_loss.dim() > 0 else outputs.er_loss.item()) if outputs.er_loss is not None else 0.0
            self._eval_task_losses.append(task_loss_val)
            self._eval_er_losses.append(er_loss_val)
        
        result = super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys
        )
        
        return result
    
    def log(self, logs, start_time=None):
        """
        Override log method to inject component losses at the trainer's logging intervals.
        """
        # Inject component losses if available
        if self.current_task_loss is not None:
            logs['task_loss'] = self.current_task_loss
            logs['er_loss'] = self.current_er_loss
            logs['lambda_er'] = self.current_lambda_er
            # Also log the total loss if 'loss' is present
            if 'loss' in logs:
                logs['total_loss'] = float(logs['loss'])

        # Call parent with expected positional args
        super().log(logs, start_time)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        """
        Run evaluation and also report mean task and ER losses collected during eval.
        """
        # Reset accumulators before eval
        self._eval_task_losses = []
        self._eval_er_losses = []
        
        metrics = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
        
        # Append aggregated losses if any were collected
        if len(self._eval_task_losses) > 0:
            metrics[f"{metric_key_prefix}_task_loss"] = float(sum(self._eval_task_losses) / len(self._eval_task_losses))
        if len(self._eval_er_losses) > 0:
            metrics[f"{metric_key_prefix}_er_loss"] = float(sum(self._eval_er_losses) / len(self._eval_er_losses))
        
        return metrics
        

    def save_model(self, output_dir=None, _internal_call=False):
        """
        Override save_model to use our custom save_pretrained method.
        """
        if output_dir is None:
            output_dir = self.args.output_dir
        
        # Use our custom save_pretrained method
        self.model.save_pretrained(output_dir)
        
        # Save tokenizer/processing_class if available
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        
        # Save training args
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))
    
@dataclass
class DataCollatorWithPaddingAndFeatureScore:
    tokenizer: Any
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    
    def __call__(self, features):
        # Separate feature_score before padding
        feature_score = None
        if "feature_score" in features[0]:
            feature_score = [f.pop("feature_score") for f in features]
        # Also defensively drop any stray columns that should not be padded
        if "feature_score_aggregated" in features[0]:
            _ = [f.pop("feature_score_aggregated", None) for f in features]
        
        # Use default data collator for standard features
        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt"
        )
        
        # Add padded feature_score back
        if feature_score is not None:
            max_len = batch["input_ids"].shape[1]
            padded_feature_score = []
            
            for feature_score in feature_score:
                if feature_score is not None:
                    # Pad or truncate rationale to match input length
                    if len(feature_score) < max_len:
                        padded = feature_score + [0] * (max_len - len(feature_score))
                    else:
                        padded = feature_score[:max_len]
                    padded_feature_score.append(padded)
                else:
                    # If no rationale, use zeros
                    padded_feature_score.append([0] * max_len)
            
            batch["feature_score"] = torch.tensor(padded_feature_score, dtype=torch.float32)
        
        return batch
    

def tokenize_function_with_feature_score(examples, tokenizer, text_key="text", max_length=512, debug=True):
    """
    Tokenize the full message and create token-level rationales from sentence-level PT scores.
    """
    # Tokenize ONCE with offset_mapping
    tokenized = tokenizer(
        examples[text_key],
        truncation=True,
        padding=False,
        max_length=max_length,
        add_special_tokens=True,
        return_offsets_mapping=True
    )
    
    assert tokenized['input_ids'][0][0] == tokenizer.cls_token_id
    assert tokenized['input_ids'][0][-1] == tokenizer.sep_token_id
    
    all_token_level_feature_scores = []
    
    # Use the offset_mapping from the first tokenization
    for i, (full_text, chunks, feature_score_aggregated) in enumerate(
        zip(examples[text_key], examples['chunks'], examples['feature_score_aggregated'])
    ):
        input_ids = tokenized['input_ids'][i]
        offset_mapping = tokenized['offset_mapping'][i] 
        seq_length = len(input_ids)
        
        token_level_feature_scores = [0.0] * seq_length
        
        # Map text units (chunks) to tokens using offset_mapping
        char_position = 0
        for chunk, s in zip(chunks, feature_score_aggregated): 
            chunk_start = full_text.find(chunk, char_position)
            
            if chunk_start == -1:
                continue
                
            chunk_end = chunk_start + len(chunk)
            char_position = chunk_end
            
            for token_idx, (start, end) in enumerate(offset_mapping):
                if start is None or end is None:
                    continue
                    
                if start < chunk_end and end > chunk_start:
                    token_level_feature_scores[token_idx] = s

        all_token_level_feature_scores.append(token_level_feature_scores)
    
    tokenized['feature_score'] = all_token_level_feature_scores
    
    # We no longer need offset mappings after constructing token-level scores
    if 'offset_mapping' in tokenized:
        tokenized.pop('offset_mapping')

    # if debug is true, print the first row of the tokenized dataset
    if debug:
        print("\n=== DEBUG: First Entry ===")
        print(f"Input IDs: {tokenized['input_ids'][0]}")
        print(f"\nDetokenized: {tokenizer.decode(tokenized['input_ids'][0])}")
        
        # Print snippet where feature_score is non-zero
        print(f"\nSnippet where feature_score is non-zero:")
        feature_scores = tokenized['feature_score'][0]
        for idx, score in enumerate(feature_scores):
            if score != 0:
                token = tokenizer.decode([tokenized['input_ids'][0][idx]])
                print(f"  Token {idx}: '{token}' (score: {score})")
        print("=== END DEBUG ===\n")
    
    return tokenized




def compute_metrics(eval_pred):
    """Compute evaluation metrics."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    
    predictions = np.argmax(eval_pred.predictions, axis=1)
    labels = eval_pred.label_ids
    
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    
    # Compute per-class metrics
    precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
        labels, predictions, average=None, zero_division=0
    )
    
    # Log confusion matrix to wandb
    if wandb.run is not None:
        cm = confusion_matrix(labels, predictions)
        wandb.log({
            "eval/confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=labels,
                preds=predictions,
                class_names=["ham", "scam"]
            )
        })
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'precision_ham': precision_per_class[0] if len(precision_per_class) > 0 else 0.0,
        'recall_ham': recall_per_class[0] if len(recall_per_class) > 0 else 0.0,
        'f1_ham': f1_per_class[0] if len(f1_per_class) > 0 else 0.0,
        'precision_scam': precision_per_class[1] if len(precision_per_class) > 1 else 0.0,
        'recall_scam': recall_per_class[1] if len(recall_per_class) > 1 else 0.0,
        'f1_scam': f1_per_class[1] if len(f1_per_class) > 1 else 0.0,
    }
    
    return metrics


@hydra.main(config_path="../config/scam_classifier", config_name="default", version_base=None)
def main(cfg: DictConfig):
    # Set seeds
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    
    if cfg.feature_extractor.extractor not in EXT_TYPE:
        raise ValueError(f"Invalid extractor: {cfg.feature_extractor.extractor}")
    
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
    
    # ------------------- Annotate dataset with rationales -------------------
    # if the annotated dataset directory does not exist, or is empty, annotate the dataset
    if (not os.path.exists(cfg.feature_extractor.annotated_ds_dir) or
        not os.path.isdir(cfg.feature_extractor.annotated_ds_dir) or
        not any(os.scandir(cfg.feature_extractor.annotated_ds_dir))):
        print("Annotating dataset with rationales...")
        datasets = cfg.dataset.names
        # load the data mixture with pre-split
        dataset = load_hf_dataset(datasets, cfg.dataset.train_ratio, cfg.seed)
        annotate_rationale(model=cfg.feature_extractor.model_name, 
                        extractor=cfg.feature_extractor.extractor,
                        dataset=dataset, 
                        features=cfg.features, 
                        save_dir=cfg.feature_extractor.annotated_ds_dir,
                        batch_size=cfg.feature_extractor.batch_size,
                        sentence_partitioner=cfg.feature_extractor.sentence_partitioner
                        )

    dataset = load_from_disk(cfg.feature_extractor.annotated_ds_dir)
    print(f"Dataset loaded successfully\n Columns: {dataset.column_names}")

    # aggregate feature scores
    if (not os.path.exists(cfg.feature_extractor.aggregated_ds_dir) or
        not os.path.isdir(cfg.feature_extractor.aggregated_ds_dir) or
        not any(os.scandir(cfg.feature_extractor.aggregated_ds_dir))):
        print("Aggregating feature scores...")
        if cfg.feature_extractor.extractor == "ZeroShotClassifier":
            aggregator = ActivatedSumTanhAggregator(c=1, pre_activate=True)
        elif cfg.feature_extractor.extractor == "AttributionExtractor":
            aggregator = SumAggregator()
        dataset = dataset.map(
            lambda x: {"feature_score_aggregated": [aggregator(score) for score in x['feature_scores']]},
            batched=True
        )
        dataset.save_to_disk(cfg.feature_extractor.aggregated_ds_dir)
        print("Dataset saved successfully with aggregated feature scores")
    
    dataset = load_from_disk(cfg.feature_extractor.aggregated_ds_dir)
    print("Dataset loaded successfully with aggregated feature scores")
    print(f"Columns: {dataset.column_names}")

    # dataset composition
    print("Dataset composition: (0: ham, 1: scam)")
    print(f"Train dataset composition: {Counter(dataset['train']['labels'])}")
    print(f"Test dataset composition: {Counter(dataset['test']['labels'])}")

    train_ds, test_ds = dataset["train"], dataset["test"]

    # dataset structure: {message, labels, chunks, feature_scores}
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
        lambda_er=cfg.model.lambda_er,
        er_loss_function=cfg.model.er_loss_function,
    )


    # Tokenize datasets
    print("Tokenizing datasets...")
    max_length = min(cfg.dataset.max_length, model.config.max_position_embeddings)
    tokenized_train = train_ds.map(
        lambda x: tokenize_function_with_feature_score(x, tokenizer, text_key="text", max_length=max_length),
        batched=True,
        remove_columns=['text', 'chunks', 'feature_scores', 'feature_score_aggregated'],
    )
    tokenized_val = test_ds.map(
        lambda x: tokenize_function_with_feature_score(x, tokenizer, text_key="text", max_length=max_length),
        batched=True,
        remove_columns=['text', 'chunks', 'feature_scores', 'feature_score_aggregated']
    )

    # print column names
    print(f"Tokenized train dataset column names: {tokenized_train.column_names}")
    print(f"Tokenized val dataset column names: {tokenized_val.column_names}")
    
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