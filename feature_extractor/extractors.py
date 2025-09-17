from email.mime import text
from sentence_transformers import SentenceTransformer
from typing import List, Tuple
import torch
import sys
import argparse
from nltk.tokenize.punkt import PunktSentenceTokenizer
import re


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
        from transformers import pipeline
        clf = pipeline(
            "zero-shot-classification",
            model=model_name, 
            hypothesis_template="This message uses {}.",
            # ^ default hypothesis_template is "This example is {}."
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return clf



def partition_into_sentences(text, tokenizer) -> List[str]:
    """
    Partition text into sentences.
    """

    # remove all newlines
    text = text.replace("\n", " ").replace("\r", " ").replace("\\n", " ").replace("\\r", " ")
    # remove multiple spaces
    text = re.sub(' +', ' ', text)
    sentences = tokenizer.tokenize(text)
    return sentences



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
        self.model = load_classifier_model(model_name)
        self.sentence_tokenizer = None

    def extract_features(self, text, 
                         features_name:List[str], 
                         aggregation=None, 
                         chunk_size=0,
                         overlap_size=12,
                         feature_description_mapping=None,
                         sentence_partition=False,
                         verbose=False,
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
                self.sentence_tokenizer = PunktSentenceTokenizer()
            text_list = partition_into_sentences(text, self.sentence_tokenizer)
        else:
            text_list = [text]

        if verbose:
            print(f"Text partitioned into {len(text_list)} {'sentences' if sentence_partition else 'chunks'}.")

        scores = {label: [] for label in features}
        for t in text_list:
            score = self.model(t, candidate_labels=features, multi_label=True)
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


def demo():
    # Given a message, iterate through all sentence and print the pt scores for each sentence
    parser = argparse.ArgumentParser(description="Process some text.")
    parser.add_argument("--text", type=str, help="The text to process")
    parser.add_argument("--model_name", type=str, default="tasksource/deberta-small-long-nli", help="The model name to use")
    args = parser.parse_args()

    text = args.text
    extractor = ZeroShotClassifier(args.model_name)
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
    scores = extractor.extract_features(text, pts, aggregation="max", chunk_size=0, sentence_partition=True, verbose=True)
    

if __name__ == "__main__":
    demo()