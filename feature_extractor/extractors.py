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
from transformers_interpret import ZeroShotClassificationExplainer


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
    
    def extract_features(self, 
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
        if isinstance(texts, str):
            texts = [texts]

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
    Load a ZeroShotClassifier model and use it to extract the attribution scores for each token in the text
    using cross-attention to PT keywords.
    
    Memory Optimization:
    -------------------
    This extractor uses gradient-based attribution (via transformers-interpret) which is memory-intensive.
    To reduce GPU memory usage, the following optimizations are implemented:
    
    1. enable_memory_optimization (default: True): Automatically clears GPU cache after each feature
    2. max_length parameter: Limits sequence length to reduce computational graph size
    3. Batch processing: Message-level scores are computed in a single forward pass
    4. Explicit memory cleanup: GPU cache is cleared after batch inference and after each feature
    
    For large models or limited GPU memory, consider:
    - Reducing max_length (e.g., 256 instead of 512)
    - Processing fewer texts at once
    - Using a smaller model variant
    """

    def __init__(self, model_name, hypothesis_template="This message uses {}.", enable_memory_optimization=True):
        """
        Initialize the AttributionExtractor

        Args:
            model_name: The name of the model to use
            hypothesis_template: The template to use for the hypothesis
            enable_memory_optimization: Whether to enable aggressive memory optimization (default: True)
        """
        super().__init__()
        self.model_name = model_name
        self.model, self.tokenizer = load_classifier_model(model_name)
        self.device = pick_device()
        self.model.to(self.device)
        self.explainer = ZeroShotClassificationExplainer(self.model, self.tokenizer)
        self.explainer.device = self.device
        self.hypothesis_template = hypothesis_template
        self.enable_memory_optimization = enable_memory_optimization
    
    def _clear_memory(self):
        """
        Clear GPU memory cache to reduce memory usage.
        """
        if self.enable_memory_optimization:
            # Clear PyTorch cache
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            elif self.device.type == "mps":
                torch.mps.empty_cache()
            
            # Clear model gradients if any
            if hasattr(self.model, 'zero_grad'):
                self.model.zero_grad(set_to_none=True)
    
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

    def extract_features(self,
                        text: str | List[str],
                        features_name: List[str],
                        verbose=False,
                        batch_size=32,
                        max_length=512,
                        ) -> List[float] | List[Tuple[str, List[float]]] | dict:
        """
        Extract features from text using cross-attention to PT keywords.
        
        Args:
            text: Input text or list of texts
            features_name: List of PT feature names
            aggregation: Aggregation method (not used, kept for API compatibility)
            verbose: Whether to print detailed information
            batch_size: Batch size for processing multiple texts (only used when text is List[str])
            max_length: Maximum sequence length for tokenization (reduce to save memory, default: 512)
        
        Returns:
            List[List[Tuple[str, List[float]]]] - (chunk, feature_scores) for each text
        """
        # Single text processing
        if isinstance(text, str):
            text = [text]

        all_texts = [] # final output
        
        for t in tqdm(text, desc="Processing text"):
            text_t_features = [] # list of (word, feature_scores) for the text
            output = self._process_single_text(t, features_name, verbose, max_length)

            words = output['words'] # list of words in the text
            for i, w in enumerate(words): # for each word in the text
                feature_scores_for_w = []
                # get a list of feature scores for the word in the order of features_name
                for feature in features_name: # for each feature
                    scores = output['word_level_pt_scores'][feature][i][1]
                    feature_scores_for_w.append(scores) 
                text_t_features.append((w, feature_scores_for_w))
            all_texts.append(text_t_features)

        return all_texts
    
    def _process_single_text(self, text, features_name, verbose, max_length=512):
        """Process a single text item."""
        message_pt_scores = []
        word_level_pt_scores_dict = {}
        words = []  # Will be overwritten by each feature (keeping last one, as per original design)
        
        # =============== Batch message-level PT score calculation ===============
        # Prepare all hypotheses at once
        hypotheses = [self.hypothesis_template.format(pt_name) for pt_name in features_name]
        
        # Batch tokenize all text-hypothesis pairs in one go
        texts_for_batch = [text] * len(hypotheses)
        inputs = self.tokenizer(
            texts_for_batch, 
            hypotheses, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=max_length
        )
        
        # Batch process all message-level scores in a single forward pass
        with torch.no_grad():
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)
            logits = outputs[0]
            entailment_contradiction_score = logits[:,[0,2]]
            probs = entailment_contradiction_score.softmax(dim=1)
            # Extract message-level PT scores for all features at once
            message_pt_scores = probs[:,1].cpu().tolist()
        
        # Clear memory after batch inference
        self._clear_memory()

        # also cut the text to max_length (tokenized)
        text = self.tokenizer.decode(
            inputs['input_ids'][0],
            skip_special_tokens=True,          # Remove [CLS], [SEP]
            clean_up_tokenization_spaces=True  # Fix spacing artifacts
        )
        
        for idx, pt_name in enumerate(features_name):
            words = [] # reset the words list for each PT
            message_pt_score = message_pt_scores[idx]

            
            # =============== attribution calculation ===============
            attributions = self.explainer(text, [pt_name], hypothesis_template=self.hypothesis_template)
            
            # Initialize the dictionary for this PT if it doesn't exist
            if pt_name not in word_level_pt_scores_dict:
                word_level_pt_scores_dict[pt_name] = []

            max_score = max(score for _, score in attributions[pt_name])
            # Process word-level attributions
            for word, score in attributions[pt_name]:
                # Clean the word token
                clean_word = word.replace("Ġ", "").replace("▁", "").replace("##", "")
                # Skip empty words or punctuation
                if not clean_word or self._is_punctuation(clean_word) or clean_word == "[CLS]":
                    continue
                words.append(clean_word)
                # clip negative scores to 0 and scale by message-level PT score
                if score < 0:
                    score_scaled = 0
                else:
                    score_scaled = score

                # scale to 0-1 (normalize to confidence), then scale by message-level PT score
                score_scaled = score_scaled / (max_score + 1e-8)
                score_scaled = score_scaled * message_pt_score
                word_level_pt_scores_dict[pt_name].append((clean_word, score_scaled))
                if verbose:
                    print(f"  {clean_word:<20}: {score:.6f}")
            
            if verbose:
                self.explainer.visualize(html_filepath=f"attribution_{pt_name}.html")
            
            # # Clear memory after processing each feature to reduce GPU memory usage
            # self._clear_memory()
        
        return {
            'message_level_pt_scores': message_pt_scores,
            'word_level_pt_scores': word_level_pt_scores_dict,
            'words': words
        }


# =================== below are demo functions ===================


def visualize_word_attentions_for_pt(
    word_score_pairs: List[Tuple[str, float]],
    output_path: str,
    pt_name: str,
) -> None:
    """
    Visualize word attentions as naturally flowing highlighted text for a specific PT.
    Similar to visualize_token_attentions in scam_classifier/visualize_classifier_rationale.py
    """
    if not word_score_pairs:
        print(f"No word scores found for {pt_name}")
        return
    
    # Extract words and scores
    words = [pair[0] for pair in word_score_pairs]
    scores = np.array([pair[1] for pair in word_score_pairs], dtype=np.float64)
    
    # Normalize scores
    if scores.size > 0 and float(scores.sum()) > 0.0:
        scores = scores / (scores.sum() + 1e-8)
    else:
        scores = np.zeros(len(words), dtype=np.float64)
    
    max_score = scores.max() if len(scores) > 0 else 1.0
    
    # Create figure
    fig = plt.figure(figsize=(14, 8))
    
    # Add colorbar at the top
    cbar_ax = fig.add_axes([0.15, 0.92, 0.7, 0.02])
    cmap = plt.get_cmap('YlOrRd')
    norm = plt.Normalize(vmin=0, vmax=max_score)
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
    
    for word, score in zip(words, scores):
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
        color = cmap(score / (max_score + 1e-8)) if max_score > 0 else (1, 1, 1)
        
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
    title = f"Word Attention Scores for: {pt_name}"
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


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
    parser.add_argument("--no-memory-opt", action="store_true", help="Disable memory optimization (not recommended)")
    parser.add_argument("--max-length", type=int, default=512, help="Maximum sequence length (reduce to save memory)")
    args = parser.parse_args()

    text = args.text
    model_name = args.model_name

    # Use AttributionExtractor to extract attention scores for each token
    # Memory optimization is enabled by default to reduce GPU memory usage
    extractor = AttributionExtractor(model_name, enable_memory_optimization=not args.no_memory_opt)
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
        verbose=False,
        max_length=args.max_length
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

    # Print message-level scores
    print(f"\n{'='*80}")
    print("Message-level PT Scores:")
    print(f"{'='*80}\n")
    
    for i, pt_name in enumerate(pts):
        score = result['message_level_pt_scores'][i]
        print(f"{pt_name:<30}: {score:.6f}")
    
    print(f"\n{'='*80}")
    print("Word-level PT Scores:")
    print(f"{'='*80}\n")
    
    # Print word scores for each PT and create attention visualizations
    for pt_name in pts:
        word_scores = [
            (word, score) for word, score in result['word_level_pt_scores'][pt_name]
        ]
        # Create attention visualization for this PT
        safe_pt_name = pt_name.replace(' ', '_').replace('/', '_')
        filename = f'word_attention_viz_{safe_pt_name}.png'
        visualize_word_attentions_for_pt(word_scores, filename, pt_name)
        print(f"  Word attention visualization saved as: {filename}")

        print(f"\nPT: {pt_name}")
        print("-" * 80)
        
        if word_scores and len(word_scores) > 0:
            # Sort by score (descending)
            word_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Get top 5 and bottom 5 words
            top_5 = word_scores[:5]
            bottom_5 = word_scores[-5:] if len(word_scores) >= 5 else word_scores
            
            print("Top 5 words:")
            for word, score in top_5:
                print(f"  {word:<20}: {score:.6f}")
            
            print("\nBottom 5 words:")
            for word, score in bottom_5:
                print(f"  {word:<20}: {score:.6f}")
            

            
        else:
            print("  (No words found)")
        print()


if __name__ == "__main__":
    demo()
