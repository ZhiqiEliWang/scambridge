from sentence_transformers import SentenceTransformer
from typing import List, Tuple
import torch
import numpy as np
import sys
import re
import string
from nltk.tokenize.punkt import PunktSentenceTokenizer
from tqdm import tqdm
import argparse
import matplotlib.pyplot as plt
import seaborn as sns


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def load_embedding_model(model_name):
    if "Qwen3" in model_name:
        model = SentenceTransformer(
            model_name,
            model_kwargs={
                        "attn_implementation": "flash_attention_2", 
                        "device_map": "auto",
                        "dtype": torch.float16
                          },
            tokenizer_kwargs={"padding_side": "left"},
        )
    elif "gemma" in model_name or "all-MiniLM" in model_name:
        model = SentenceTransformer(model_name)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return model


def load_classifier_pipeline(model_name):
    if any(x in model_name for x in [
        "facebook/bart-large-mnli", 
        "tasksource/deberta-small-long-nli", 
        "deberta_nli_ft", 
        "bart_nli_ft"
    ]):
        from transformers import pipeline, AutoTokenizer

        # Load tokenizer with explicit model_max_length to avoid truncation warnings
        tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=512)

        clf = pipeline(
            "zero-shot-classification",
            model=model_name,
            tokenizer=tokenizer,
            hypothesis_template="This message uses {}.",
            # ^ default hypothesis_template is "This example is {}."
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return clf


def load_classifier_model(model_name):
    if any(x in model_name for x in [
        "facebook/bart-large-mnli", 
        "tasksource/deberta-small-long-nli", 
        "deberta_nli_ft", 
        "bart_nli_ft"
    ]):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return model, tokenizer


class SentencePartitioner():
    def __init__(self, model_name):
        self.model_name = model_name
        if "punkt" in model_name:
            self.model = PunktSentenceTokenizer()

        if "wtp-bert-mini" in model_name:
            from wtpsplit import WtP
            self.model = WtP("wtp-bert-mini")
            self.model.to(pick_device())
        else:
            raise ValueError(f"Unknown model name: {model_name}")

    def partition_into_sentences(self, text, verbose=False) -> List[str]:
        text = text.replace("\n", " ").replace("\r", " ").replace("\\n", " ").replace("\\r", " ")
        text = re.sub(' +', ' ', text)
        if "punkt" in self.model_name:
            return self.model.tokenize(text)
        elif "wtp" in self.model_name:
            return self.model.split(text)
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")
        
    def __call__(self, text, verbose=False) -> List[str]:
        return self.partition_into_sentences(text, verbose)




class Extractor():
    def __init__(self):
        pass

    def extract_feature(self, feature):
        """
        extract the feature from text
        """
        pass

class EmbeddingExtractor(Extractor):
    """
    Extract feature by embedding
    """
    def __init__(self, model_name):
        super().__init__()
        self.model = load_embedding_model(model_name)

    def extract_features(self, text, 
                         features_name:List[str], 
                         aggregation, 
                         chunk_size,
                         overlap_size=12,
                         feature_description_mapping = None
                         ) -> List[float]:
        """
        extract the features from text

        Args:
            text: The input text to extract features from
            features: The list of features to extract
            aggregation: The aggregation method to use
            chunk_size: The chunk size to use for text splitting
            feature_description_mapping: A mapping of feature names to their descriptions

        Returns:
            A list of extracted feature scores
        """
        if feature_description_mapping is not None:
            features = [feature_description_mapping[f] for f in features_name]
        else: # if no mapping provided, just use the feature names
            features = features_name

        # break the text into chunks if chunk_size > 0
        if chunk_size > 0:
            step_size = max(1, chunk_size - overlap_size)  # Ensure step size is at least 1
            text_list = [text[i:i+chunk_size] for i in range(0, len(text), step_size)]
        else:
            text_list = [text]
        text_ebd_list = self.model.encode(text_list)

        features_ebd_list = [
            self.model.encode(feature) for feature in features
        ]

        similarities = []

        for f_ebd in features_ebd_list:
            sim = [self.model.similarity(f_ebd, t_ebd) for t_ebd in text_ebd_list]
            if aggregation == "max":
                similarities.append(max(sim))
            elif aggregation == "mean":
                similarities.append(sum(sim)/len(sim))
            else:
                raise ValueError(f"Unknown aggregation method: {aggregation}")

        # float-ify similarities
        similarities = [float(s) for s in similarities]
        return similarities
    

class ZeroShotClassifier(Extractor):
    """
    Load a zero-shot classification model and use it to classify text
    """
    def __init__(self, model_name):
        super().__init__()
        self.model_name = model_name
        self.pipeline = load_classifier_pipeline(model_name)
        self.sentence_tokenizer = None

    def extract_features(self, text, 
                         features_name:List[str], 
                         aggregation=None, 
                         chunk_size=0,
                         overlap_size=0,
                         feature_description_mapping=None,
                         sentence_partition=False,
                         verbose=False,
                         sentence_partitioner=None,
                         ) -> List[float] | List[Tuple[str, List[float]]]:
        """
        extract the features from text

        Args:
            text: The input text to extract features from
            features_name: The list of candidate labels to classify
            aggregation: The aggregation method to use ("max" or "mean"), or None to return all scores
            chunk_size: The chunk size to use for text splitting (not used in this extractor)
            feature_description_mapping: A mapping of feature names to their descriptions (not used in this extractor)
            sentence_partition: Whether to partition the text into sentences
            verbose: Whether to print verbose output

        Returns:
            A list of scores for each candidate label
            or a list of (sentence, list of scores) if aggregation is None
        """

        if sentence_partition is not False and chunk_size > 0:
            raise ValueError("Cannot use both sentence_partition and chunk_size at the same time.")

        if feature_description_mapping is not None:
            features = [feature_description_mapping[f] for f in features_name]
        else: # if no mapping provided, just use the feature names
            features = features_name

        if chunk_size > 0:
            step_size = max(1, chunk_size - overlap_size)  # Ensure step size is at least 1
            text_list = [text[i:i+chunk_size] for i in range(0, len(text), step_size)]
        elif sentence_partition:
            if self.sentence_tokenizer is None:
                print("Initializing sentence tokenizer to partition text into sentences.")
                self.sentence_tokenizer = SentencePartitioner(sentence_partitioner)
            text_list = self.sentence_tokenizer(text, verbose)
        else:
            text_list = [text]

        if verbose:
            print(f"Text partitioned into {len(text_list)} {'sentences' if sentence_partition else 'chunks'}.")

        scores = {label: [] for label in features}
        for t in text_list:
            score = self.pipeline(t, candidate_labels=features, multi_label=True)
            if verbose:
                print(f"\n{'Text chunk' if not sentence_partition else 'Sentence'}: {t}")
                if score['labels']:
                    max_label_len = max(len(lbl) for lbl in score['labels'])
                    for feature in features:
                        print(f"  {feature:<{max_label_len}} : {score['scores'][features.index(feature)]:.4f}")
            for lbl, sc in zip(score['labels'], score['scores']):
                scores[lbl].append(sc)

        ret = []
        if aggregation is None: # no aggregation, return all scores for each sentence
            for i, s in enumerate(text_list):
                sent_scores = []
                for lbl in features:
                    if scores[lbl]:
                        sent_scores.append(scores[lbl][i])
                    else:
                        raise ValueError(f"No scores found for label {lbl} for text: {s}")
                ret.append((s, sent_scores))

        else: # aggregate scores across all sentences
            for lbl in features:
                if scores[lbl]:
                    if aggregation == "max":
                        ret.append(float(max(scores[lbl])))
                    elif aggregation == "mean":
                        ret.append(float(sum(scores[lbl]) / len(scores[lbl])))
                    else:
                        raise ValueError(f"Unknown aggregation method: {aggregation}")

        return ret
    
    def extract_features_batched(self, 
                                texts: List[str],
                                features_name: List[str], 
                                aggregation=None, 
                                chunk_size=0,
                                overlap_size=0,
                                feature_description_mapping=None,
                                sentence_partition=True,
                                batch_size=128,
                                verbose=False,
                                sentence_partitioner="punkt",
                                ) -> List[List[float]] | List[List[Tuple[str, List[float]]]]:
        """
        Extract features from multiple texts in batches for improved performance.
        Uses the pipeline's built-in batching capabilities.

        Args:
            texts: List of input texts to extract features from
            features_name: The list of candidate labels to classify
            aggregation: The aggregation method to use ("max" or "mean"), or None to return all scores
            chunk_size: The chunk size to use for text splitting
            overlap_size: The overlap size between chunks
            feature_description_mapping: A mapping of feature names to their descriptions
            sentence_partition: Whether to partition the text into sentences
            batch_size: Number of text segments to process in parallel (passed to pipeline)
            verbose: Whether to print verbose output

        Returns:
            A list of results, one per input text:
            - If aggregation is specified: List[List[float]] - scores for each text
            - If aggregation is None: List[List[Tuple[str, List[float]]]] - (segment, scores) for each text
        """
        if sentence_partition is not False and chunk_size > 0:
            raise ValueError("Cannot use both sentence_partition and chunk_size at the same time.")

        if feature_description_mapping is not None:
            features = [feature_description_mapping[f] for f in features_name]
        else:
            features = features_name

        # reload the model with batch size
        self.pipeline = load_classifier_pipeline(self.model_name)

        # Prepare all text segments with their source text index
        all_segments = []
        text_segment_counts = []
        
        for text_idx, text in tqdm(enumerate(texts), desc="Partitioning text into sentences"):
            if chunk_size > 0:
                step_size = max(1, chunk_size - overlap_size)
                text_list = [text[i:i+chunk_size] for i in range(0, len(text), step_size)]
            elif sentence_partition:
                if self.sentence_tokenizer is None:
                    print("Initializing sentence tokenizer to partition text into sentences.")
                    self.sentence_tokenizer = SentencePartitioner(sentence_partitioner)
                text_list = self.sentence_tokenizer(text, verbose)
            else:
                text_list = [text]
            
            text_segment_counts.append(len(text_list))
            all_segments.extend(text_list)
            
            if verbose:
                print(f"Text {text_idx} partitioned into {len(text_list)} {'sentences' if sentence_partition else 'chunks'}.")

        # Process segments in batches
        all_scores = []
        for i in tqdm(range(0, len(all_segments), batch_size), desc="Extracting features (batched)"):
            batch = all_segments[i:i+batch_size]
            
            # Process batch - model always receives a list and returns list of dicts
            batch_results = self.pipeline(batch, candidate_labels=features, multi_label=True)
            
            for segment_text, result in zip(batch, batch_results):
                scores_dict = {}
                for lbl, sc in zip(result['labels'], result['scores']):
                    scores_dict[lbl] = sc
                all_scores.append(scores_dict)
                
                if verbose:
                    print(f"\n{'Text chunk' if not sentence_partition else 'Sentence'}: {segment_text}")
                    if result['labels']:
                        max_label_len = max(len(lbl) for lbl in result['labels'])
                        for feature in features:
                            idx = features.index(feature) if feature in result['labels'] else -1
                            if idx >= 0 and idx < len(result['scores']):
                                print(f"  {feature:<{max_label_len}} : {result['scores'][idx]:.4f}")

        # Reorganize scores by original text
        results = []
        segment_idx = 0
        
        for text_idx, num_segments in enumerate(text_segment_counts):
            text_scores = {label: [] for label in features}
            text_segments = []
            
            for _ in range(num_segments):
                score_dict = all_scores[segment_idx]
                text_segments.append(all_segments[segment_idx])
                
                for lbl, sc in score_dict.items():
                    if lbl in text_scores:
                        text_scores[lbl].append(sc)
                
                segment_idx += 1
            
            # Generate output for this text
            if aggregation is None:
                # Return all scores for each segment
                text_result = []
                for i, s in enumerate(text_segments):
                    sent_scores = []
                    for lbl in features:
                        if text_scores[lbl]:
                            sent_scores.append(text_scores[lbl][i])
                        else:
                            raise ValueError(f"No scores found for label {lbl} for text: {s}")
                    text_result.append((s, sent_scores))
                results.append(text_result)
            else:
                # Aggregate scores
                text_result = []
                for lbl in features:
                    if text_scores[lbl]:
                        if aggregation == "max":
                            text_result.append(float(max(text_scores[lbl])))
                        elif aggregation == "mean":
                            text_result.append(float(sum(text_scores[lbl]) / len(text_scores[lbl])))
                        else:
                            raise ValueError(f"Unknown aggregation method: {aggregation}")
                    else:
                        raise ValueError(f"No scores found for label {lbl}")
                    
                results.append(text_result)
        
        return results


class AttributionExtractor(Extractor):
    """
    load a ZeroShotClassifier model and use it to extract the attribution scores for each token in the text
    using cross-attention to PT keywords
    """

    def __init__(self, model_name, hypothesis_template="This message uses {}."):
        """
        Initialize the AttributionExtractor

        Args:
            model_name: The name of the model to use
            hypothesis_template: The template to use for the hypothesis
        """
        super().__init__()
        self.model_name = model_name
        self.model, self.tokenizer = load_classifier_model(model_name)
        self.hypothesis_template = hypothesis_template
        self.model.eval()  # Set to evaluation mode
        self.device = pick_device()
        self.model.to(self.device)
    @staticmethod
    def _is_punctuation(token):
        """
        Check if a token is punctuation or whitespace.
        
        Args:
            token: A string token
        Returns:
            True if token is punctuation/whitespace, False otherwise
        """
        # Strip special characters like Ġ (space marker in some tokenizers)
        cleaned_token = token.replace('Ġ', '').replace('▁', '').replace('##', '')
        
        # Check if empty after cleaning (pure whitespace token)
        if not cleaned_token:
            return True
        
        # Check if all characters are punctuation
        if all(c in string.punctuation for c in cleaned_token):
            return True
        
        return False
    
    def _extract_cross_attention_to_pt_keyword(self,
                                              pt_keyword,
                                              inputs,
                                              outputs,
                                              layer_idx=-1,
                                              ):
        """
        Extract attention from sentence tokens to PT keyword tokens.
        
        Args:
            sentence: The input sentence xi
            pt_keyword: The specific PT keyword to focus on
            inputs: Tokenized inputs from tokenizer
            outputs: Model outputs with attention weights
            layer_idx: Which attention layer to use (-1 for last)
        Returns:
            attention_weights: Array of shape (num_tokens_in_sentence,)
            sentence_tokens: List of tokens from the sentence
            mask: Boolean array where True indicates non-punctuation tokens
        """
        # Extract attention weights
        # outputs.attentions is a tuple of attention matrices, one per layer
        # Shape: (batch_size, num_heads, seq_len, seq_len)
        attention = outputs.attentions[layer_idx]
        
        # Average across attention heads
        attention = attention.mean(dim=1).squeeze(0)  # Shape: (seq_len, seq_len)
        
        # Find token positions
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        # Identify separator token (e.g., [SEP] for BERT, </s> for RoBERTa)
        sep_token = self.tokenizer.sep_token
        sep_positions = [i for i, tok in enumerate(tokens) if tok == sep_token]
        
        if len(sep_positions) < 2:
            raise ValueError("Could not find two separator tokens")
        
        # Tokens between [CLS] and first [SEP] are from sentence
        sentence_start = 1  # After [CLS]
        sentence_end = sep_positions[0]
        
        # Tokens after first [SEP] and before second [SEP] are from hypothesis
        hypothesis_start = sep_positions[0] + 1
        hypothesis_end = sep_positions[1]
        
        # Find PT keyword token positions in hypothesis
        hypothesis_tokens = tokens[hypothesis_start:hypothesis_end]
        pt_keyword_tokens = self.tokenizer.tokenize(pt_keyword)
        
        # Find where PT keyword appears in hypothesis
        pt_positions = []
        for i in range(len(hypothesis_tokens) - len(pt_keyword_tokens) + 1):
            if hypothesis_tokens[i:i+len(pt_keyword_tokens)] == pt_keyword_tokens:
                pt_positions = list(range(
                    hypothesis_start + i,
                    hypothesis_start + i + len(pt_keyword_tokens)
                ))
                break
        
        if not pt_positions:
            print(f"Warning: PT keyword '{pt_keyword}' not found in hypothesis")
            # Fall back to all hypothesis tokens
            pt_positions = list(range(hypothesis_start, hypothesis_end))
        
        # Extract attention from sentence tokens to PT keyword tokens
        # attention[i, j] = attention from token i to token j
        sentence_attention = attention[sentence_start:sentence_end, :]
        
        # Average attention to PT keyword tokens
        attention_to_pt = sentence_attention[:, pt_positions].sum(dim=1)
        
        # Get the actual sentence tokens (without special tokens)
        sentence_tokens = tokens[sentence_start:sentence_end]
        
        # Create punctuation mask (True for non-punctuation tokens)
        mask = np.array([not self._is_punctuation(tok) for tok in sentence_tokens])
        
        return attention_to_pt.cpu().numpy(), sentence_tokens, mask

    def _apply_temperature_scaling(self, attention_weights, temperature=None):
        """
        Apply temperature scaling with numerical stability.
        
        Args:
            attention_weights: Raw attention scores
            temperature: Temperature to use for scaling
        """
        if temperature is None:
            temperature = self.temperature
            
        # Handle edge cases
        if temperature <= 0:
            raise ValueError("Temperature must be positive")
        
        # Scale by temperature
        scaled = attention_weights / temperature
        
        # Softmax with numerical stability
        scaled = scaled - np.max(scaled)  # Prevent overflow
        exp_scaled = np.exp(scaled)
        
        # Normalize
        probs = exp_scaled / exp_scaled.sum()
        
        return probs

    def _weight_pt_scores_by_attention(self,
                                     sentence,
                                     pt_name,
                                     pt_score,
                                     inputs,
                                     outputs):
        """
        Weight the PT score for each token by its attention to PT keywords.
        Punctuation tokens are filtered out.
        
        Args:
            sentence: Input sentence text
            pt_name: Name of the PT
            pt_score: Overall score from feature extractor
            inputs: Tokenized inputs from tokenizer
            outputs: Model outputs with attention weights
        
        Returns:
            token_scores: Weighted scores for each token (punctuation filtered)
            sentence_tokens: Corresponding tokens (punctuation filtered)
        """
        # Get attention weights and mask
        attention_weights, sentence_tokens, mask = self._extract_cross_attention_to_pt_keyword(
            pt_name, inputs, outputs
        )
        
        # Apply mask to filter out punctuation
        attention_weights = attention_weights[mask]
        sentence_tokens = [tok for tok, keep in zip(sentence_tokens, mask) if keep]
        
        # Apply temperature scaling to attention weights
        if attention_weights.sum() > 0:
            attention_weights = self._apply_temperature_scaling(attention_weights, temperature=0.1)
        else:
            # If all weights are zero, use zero distribution
            attention_weights = np.zeros_like(attention_weights)
        
        # Weight each token's contribution by attention
        token_scores = attention_weights * pt_score
        
        return token_scores, sentence_tokens

    def extract_features(self,
                        text: str | List[str],
                        features_name: List[str],
                        verbose=False,
                        batch_size=32,
                        ) -> List[float] | List[Tuple[str, List[float]]] | dict:
        """
        Extract features from text using cross-attention to PT keywords.
        
        Args:
            text: Input text or list of texts
            features_name: List of PT feature names
            aggregation: Aggregation method (not used, kept for API compatibility)
            verbose: Whether to print detailed information
            batch_size: Batch size for processing multiple texts (only used when text is List[str])
        
        Returns:
            If single text (str):
                - List of scores for each PT
            If multiple texts (List[str]):
                - List[List[float]] - scores for each text
        """
        # Single text processing
        if isinstance(text, str):
            text = [text]
        outputs = []
        for t in tqdm(text, desc="Processing text") :
            outputs.append(self._process_single_text(t, features_name, verbose))
        return outputs
    
    def _process_single_text(self, text, features_name, verbose):
        """Process a single text item."""
        message_pt_scores = []
        token_pt_scores_dict = {}
        
        for pt_name in features_name:
            # Format hypothesis with PT keyword
            hypothesis = self.hypothesis_template.format(pt_name)
            
            # Tokenize inputs
            inputs = self.tokenizer(text, hypothesis, return_tensors="pt").to(self.device)

            # Get model outputs with attention
            with torch.no_grad():
                outputs = self.model(
                    **inputs,
                    output_attentions=True
                )

            # calculate the PT score with entailment score
            logits = outputs[0]
            entailment_contradiction_score = logits[:,[0,2]]
            probs = entailment_contradiction_score.softmax(dim=1)
            # probability of the hypothesis being true -> pt score for the sentence
            message_pt_score = probs[:,1].item() 
            message_pt_scores.append(message_pt_score)
            
            # Get attention-weighted scores
            token_scores, sentence_tokens = self._weight_pt_scores_by_attention(
                text, pt_name, pt_score=message_pt_score, inputs=inputs, outputs=outputs
            )
            
            token_pt_scores_dict[pt_name] = {
                'tokens': sentence_tokens,
                'scores': token_scores.tolist()
            }
            
            if verbose:
                print(f"\nPT: {pt_name}")
                print(f"Message-level PT score: {message_pt_score:.4f}")
                print("Token attributions:")
                for tok, score in zip(sentence_tokens, token_scores):
                    print(f"  {tok}: {score:.4f}")
        
        return {
            'message_level_pt_scores': message_pt_scores,
            'token_pt_scores': token_pt_scores_dict
        }


# =================== below are demo functions ===================


def visualize_token_attentions_for_pt(
    tokens: List[str],
    attn: np.ndarray,
    output_path: str,
    pt_name: str,
) -> None:
    """
    Visualize token attentions as naturally flowing highlighted text for a specific PT.
    Similar to visualize_token_attentions in scam_classifier/visualize_classifier_rationale.py
    """
    # Normalize attention
    attn = np.asarray(attn, dtype=np.float64)
    if attn.size > 0 and float(attn.sum()) > 0.0:
        attn = attn / (attn.sum() + 1e-8)
    else:
        attn = np.zeros(len(tokens), dtype=np.float64)
    
    # Merge subword tokens into words
    words = []
    word_attentions = []
    current_word = ""
    current_attn = 0.0
    
    for tok, a in zip(tokens, attn):
        # Handle different tokenizer formats (Ġ for GPT, ▁ for SentencePiece, ## for BERT)
        clean_tok = tok.replace("Ġ", "").replace("▁", "").replace("##", "")
        
        if tok.startswith("##"):  # BERT-style subword
            current_word += clean_tok
            current_attn = max(current_attn, a)
        elif tok.startswith("Ġ") or tok.startswith("▁"):  # New word for GPT/SentencePiece
            if current_word:
                words.append(current_word)
                word_attentions.append(current_attn)
            current_word = clean_tok
            current_attn = a
        else:  # First token or continuation
            if current_word and not tok.startswith("##"):
                words.append(current_word)
                word_attentions.append(current_attn)
                current_word = clean_tok
                current_attn = a
            elif not current_word:
                current_word = clean_tok
                current_attn = a
            else:
                current_word += clean_tok
                current_attn = max(current_attn, a)
    
    if current_word:
        words.append(current_word)
        word_attentions.append(current_attn)
    
    word_attentions = np.array(word_attentions)
    max_attn = word_attentions.max() if len(word_attentions) > 0 else 1.0
    
    # Create figure
    fig = plt.figure(figsize=(14, 8))
    
    # Add colorbar at the top
    cbar_ax = fig.add_axes([0.15, 0.92, 0.7, 0.02])
    cmap = plt.get_cmap('YlOrRd')
    norm = plt.Normalize(vmin=0, vmax=max_attn)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                      cax=cbar_ax, orientation='horizontal')
    cb.set_label('Attention Weight', fontsize=11)
    
    # Main text area
    ax = fig.add_axes([0.05, 0.05, 0.9, 0.82])
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    # Layout parameters
    x, y = 0.02, 0.95
    line_height = 0.08
    word_spacing = 0.008
    
    for word, att in zip(words, word_attentions):
        # Estimate word width
        word_width = len(word) * 0.011 + 0.015
        
        # Wrap to next line if needed
        if x + word_width > 0.98:
            x = 0.02
            y -= line_height
            
            # Check if we need more vertical space
            if y < 0.05:
                break
        
        # Color based on attention
        color = cmap(att / (max_attn + 1e-8)) if max_attn > 0 else (1, 1, 1)
        
        # Draw word
        ax.text(x, y, word,
                fontsize=12,
                bbox=dict(
                    facecolor=color,
                    edgecolor='none',
                    alpha=0.85,
                    pad=3,
                    boxstyle='round,pad=0.3'
                ),
                ha='left',
                va='top')
        
        x += word_width + word_spacing
    
    # Add title
    title = f"Token Attention Scores for: {pt_name}"
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _plot_token_scores(pt_name, top_5, bottom_5):
    """
    Plot the top 5 and bottom 5 token scores for a PT.
    
    Args:
        pt_name: Name of the PT
        top_5: List of (token, score) tuples for top 5 tokens
        bottom_5: List of (token, score) tuples for bottom 5 tokens
    """
    # Prepare data for plotting
    all_tokens = []
    all_scores = []
    colors = []
    
    # Add top 5 tokens (in reverse order for plotting)
    for token, score in reversed(top_5):
        display_token = token.replace('Ġ', ' ').replace('▁', ' ')
        all_tokens.append(display_token)
        all_scores.append(score)
        colors.append('red')  # Red for high scores
    
    # Add bottom 5 tokens
    for token, score in bottom_5:
        display_token = token.replace('Ġ', ' ').replace('▁', ' ')
        all_tokens.append(display_token)
        all_scores.append(score)
        colors.append('blue')  # Blue for low scores
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    bars = plt.barh(range(len(all_tokens)), all_scores, color=colors, alpha=0.7)
    
    # Customize the plot
    plt.yticks(range(len(all_tokens)), all_tokens)
    plt.xlabel('Attention Score')
    plt.title(f'Token Attention Scores for: {pt_name}')
    plt.grid(axis='x', alpha=0.3)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', alpha=0.7, label='Top 5 tokens'),
        Patch(facecolor='blue', alpha=0.7, label='Bottom 5 tokens')
    ]
    plt.legend(handles=legend_elements, loc='lower right')
    
    # Add value labels on bars
    for i, (bar, score) in enumerate(zip(bars, all_scores)):
        plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{score:.4f}', ha='left', va='center', fontsize=8)
    
    plt.tight_layout()
    
    # Save the plot
    safe_pt_name = pt_name.replace(' ', '_').replace('/', '_')
    filename = f'token_scores_{safe_pt_name}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"  Plot saved as: {filename}")
    
    plt.close()


def _plot_score_distribution(pt_name, all_scores):
    """
    Plot the distribution of all token scores a PT.
    
    Args:
        pt_name: Name of the PT
        all_scores: List of all token scores
    """
    plt.figure(figsize=(10, 6))
    
    # Create histogram
    plt.hist(all_scores, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    
    # Add statistics
    mean_score = np.mean(all_scores)
    std_score = np.std(all_scores)
    median_score = np.median(all_scores)
    
    # Add vertical lines for statistics
    plt.axvline(mean_score, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_score:.4f}')
    plt.axvline(median_score, color='green', linestyle='--', linewidth=2, label=f'Median: {median_score:.4f}')
    
    # Customize the plot
    plt.xlabel('Attention Score')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of Token Attention Scores for: {pt_name}')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Add text box with statistics
    stats_text = f'Mean: {mean_score:.4f}\nStd: {std_score:.4f}\nMedian: {median_score:.4f}\nMin: {np.min(all_scores):.4f}\nMax: {np.max(all_scores):.4f}'
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the plot
    safe_pt_name = pt_name.replace(' ', '_').replace('/', '_')
    filename = f'score_distribution_{safe_pt_name}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"  Distribution plot saved as: {filename}")
    
    # Close the plot to free memory
    plt.close()


def demo():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="AttributionExtractor demo: extract attention scores for each token")
    parser.add_argument("--text", type=str, default="""    To whom it may concern,
    
    I am sharing a Job Information to students who might be interested in a Paid UNICEF Part-Time Job to make up to five hundred CAD Weekly
    
    Attached is further information about the employment schedule, if interested kindly contact Dr Nicholas Hoffman with your alternative email address for urgent details of employment
    
    NOTE: THIS IS STRICTLY A WORK FROM HOME POSITION.
    
    Regards,
    
    Academy Career Opportunity.""",
    help="Input text to analyze")
    parser.add_argument("--model_name", type=str, required=True, help="Attribution model name")
    args = parser.parse_args()

    text = args.text
    model_name = args.model_name

    # Use AttributionExtractor to extract attention scores for each token
    extractor = AttributionExtractor(model_name)
    pts = [ 
        "Authority and Impersonation",
        "Phantom Riches",
        "Fear and Intimidation",
        "Liking",
        "Urgency and Scarcity",
        "Pretext and trust",
        "Reciprocity",
        "Consistency",
        "Social Proof"
    ]
    
    # Extract features with token attributions
    # This uses cross-attention to PT keywords to score each token
    output = extractor.extract_features(
        text, 
        pts, 
        verbose=True
    )
    
    # Handle the new output format (list of dicts)
    if isinstance(output, list) and len(output) > 0:
        result = output[0]  # Get the first (and only) result
    else:
        result = output
    
    # Print results
    print(f"\n{'='*80}")
    print(f"Input text: {text}")
    print(f"{'='*80}\n")

    
    print(f"\n{'='*80}")
    print("Token-level PT Scores:")
    print(f"{'='*80}\n")
    
    # Print token scores for each PT and create attention visualizations
    for pt_name in pts:
        attributions = result['token_pt_scores'][pt_name]
        tokens = attributions['tokens']
        scores = attributions['scores']
        
        print(f"\nPT: {pt_name}")
        print("-" * 80)
        
        if tokens and len(tokens) > 0:
            # Create list of (token, score) pairs for sorting
            token_score_pairs = list(zip(tokens, scores))
            
            # Sort by score (descending)
            token_score_pairs.sort(key=lambda x: x[1], reverse=True)
            
            # Get top 5 and bottom 5 tokens
            top_5 = token_score_pairs[:5]
            bottom_5 = token_score_pairs[-5:] if len(token_score_pairs) >= 5 else token_score_pairs
            
            print("Top 5 tokens:")
            for token, score in top_5:
                display_token = token.replace('Ġ', ' ').replace('▁', ' ')
                print(f"  {display_token:<20}: {score:.6f}")
            
            print("\nBottom 5 tokens:")
            for token, score in bottom_5:
                display_token = token.replace('Ġ', ' ').replace('▁', ' ')
                print(f"  {display_token:<20}: {score:.6f}")
            
            # Create attention visualization for this PT
            safe_pt_name = pt_name.replace(' ', '_').replace('/', '_')
            filename = f'attention_viz_{safe_pt_name}.png'
            visualize_token_attentions_for_pt(tokens, np.array(scores), filename, pt_name)
            print(f"  Attention visualization saved as: {filename}")
            
        else:
            print("  (No tokens found)")
        print()


if __name__ == "__main__":
    demo()
