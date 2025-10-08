from sentence_transformers import SentenceTransformer
from typing import List, Tuple
import torch
import sys
import re
from nltk.tokenize.punkt import PunktSentenceTokenizer
from tqdm import tqdm
import argparse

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


def load_classifier_model(model_name):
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


class SentencePartitioner():
    def __init__(self, model_name):
        self.model_name = model_name
        if "punkt" in model_name:
            self.model = PunktSentenceTokenizer()

        if "wtp-bert-mini" in model_name:
            from wtpsplit import WtP
            self.model = WtP("wtp-bert-mini")
            if torch.cuda.is_available():
                self.model.to(torch.device("cuda"))
            elif torch.backends.mps.is_available():
                self.model.to(torch.device("mps"))
            else:
                self.model.to(torch.device("cpu"))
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
        self.pipeline = load_classifier_model(model_name)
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
        self.pipeline = load_classifier_model(self.model_name)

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



def demo():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="ZeroShotClassifier sentence-level feature extraction demo")
    parser.add_argument("--text", type=str, required=True, help="Input text to analyze")
    parser.add_argument("--model_name", type=str, required=True, help="ZeroShotClassifier model name")
    args = parser.parse_args()

    text = args.text
    model_name = args.model_name

    extractor = ZeroShotClassifier(model_name)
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
    output = extractor.extract_features(
        text, 
        pts, 
        aggregation="max", 
        chunk_size=0, 
        sentence_partition=True, 
        verbose=True,
        sentence_partitioner="wtp-bert-mini"
    )


if __name__ == "__main__":
    demo()
