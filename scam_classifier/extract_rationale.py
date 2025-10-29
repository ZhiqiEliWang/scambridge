# this script contains the function to extract rationale for each message

from feature_extractor.extractors import ZeroShotClassifier, AttributionExtractor
from typing import List
from datasets import Dataset, DatasetDict
import numpy as np
from llm_query.utils import mkdir_p
from typing import Union
import json


class ActivatedSumTanhAggregator:
    """
    Callable aggregator that applies tanh(c * sum(scores)).

    Initialize with a preset c (we recommend c = number of features),
    then call the instance with a list of scores.
    """

    def __init__(self, c: int = 9, pre_activate: bool = False):
        self.pre_activate = pre_activate
        self.c = c

    def _activate(self, s: np.ndarray) -> np.ndarray:
        """
        Vectorized piecewise linear activation:
        - [0, 0.5]: map to 0
        - [0.5, 0.7]: map to [0, 0.3] (slow rise)
        - [0.7, 1.0]: map to [0.3, 1.0] (fast rise)
        """
        return np.where(
            s < 0.5,
            0.0,
            np.where(
                s < 0.7,
                (s - 0.5) / 0.2 * 0.3,  # (0.7 - 0.5) = 0.2
                0.3 + (s - 0.7) / 0.3 * 0.7  # (1.0 - 0.7) = 0.3
            )
        )

    def __call__(self, scores: List[List[float]]) -> List[float]:
        scores_array = np.array(scores)  # shape: (n_samples, n_features)
        
        if self.pre_activate:
            scores_array = self._activate(scores_array)
        
        sum_scores = scores_array.sum(axis=1)
        return np.tanh(self.c * sum_scores).tolist()


class SumAggregator:
    """
    Callable aggregator that applies sum(scores).
    """

    def __call__(self, scores: List[List[float]]) -> List[float]:
        return np.array(scores).sum(axis=1).tolist()


def annotate_rationale(model: str, 
                       dataset: Union[Dataset, DatasetDict], 
                       features: List[str],
                       save_dir: str,
                       batch_size: int,
                       extractor: str,
                       sentence_partitioner=None,
                       ) -> Union[Dataset, DatasetDict]:
    """
    Annotate the rationale for each message using ZeroShotClassifier or AttributionExtractor

    Args:
        model: The zero shot classifier model name
        dataset: The dataset to annotate (can have train/test splits)
        features: The features to annotate
        save_dir: Directory to save annotated dataset
        batch_size: Number of text segments to process in parallel (passed to pipeline)
        extractor: The extractor to use (ZeroShotClassifier or AttributionExtractor)
        sentence_partitioner: The sentence partitioner to use (for ZeroShotClassifier)
    Returns:
        Union[Dataset, DatasetDict]: The annotated dataset
    """
    if extractor not in ["ZeroShotClassifier", "AttributionExtractor"]:
        raise ValueError(f"Invalid extractor: {extractor}")
    
    mkdir_p(save_dir)
    extractor_kwargs = {}
    if extractor == "ZeroShotClassifier":
        extractor = ZeroShotClassifier(model)
        extractor_kwargs = {"sentence_partitioner": sentence_partitioner}
    elif extractor == "AttributionExtractor":
        extractor = AttributionExtractor(model)
    
    # Check if dataset has splits (is a DatasetDict)
    if isinstance(dataset, DatasetDict):
        # Process each split separately
        annotated_splits = {}
        for split_name, split_dataset in dataset.items():
            print(f"Annotating {split_name} split...")
            annotated_splits[split_name] = _annotate_single_dataset(
                extractor, split_dataset, features, batch_size, extractor_kwargs
            )
        
        # Create new DatasetDict
        new_ds = DatasetDict(annotated_splits)
    else:
        # Process single dataset
        new_ds = _annotate_single_dataset(extractor, dataset, features, batch_size)
    
    # Save to disk
    new_ds.save_to_disk(save_dir)
    return new_ds


def _annotate_single_dataset(extractor: ZeroShotClassifier | AttributionExtractor, 
                             dataset: Dataset, 
                             features: List[str],
                             batch_size: int,
                             extractor_kwargs: dict,
                             ) -> Dataset:
    """
    Helper function to annotate a single dataset (without splits)
    
    Args:
        extractor: ZeroShotClassifier instance
        dataset: Single Dataset object
        features: List of features to extract
        batch_size: Number of text segments to process in parallel (passed to pipeline)
        extractor_kwargs: Dictionary of kwargs for the extractor
    Returns:
        Dataset: Annotated dataset with sentences and pt_scores
    """
    messages = dataset["text"]

    print(f"Extracting features for {len(messages)} messages")
    
    rationales = extractor.extract_features(
        messages, 
        features,
        batch_size=batch_size,
        **extractor_kwargs,
    )
    
    # Build lists for new columns
    # chunks could be sentences, tokens, or words
    all_chunks = []
    all_feature_scores = []
    
    for rationale in rationales:
        chunks = []
        feature_scores = []
        for chunk, feature_score in rationale:  # each message is split into chunks
            chunks.append(chunk)  # each sentence in the message
            feature_scores.append(feature_score)
        all_chunks.append(chunks)
        all_feature_scores.append(feature_scores)

    # Add new columns to dataset
    new_ds = dataset.add_column("chunks", all_chunks)
    new_ds = new_ds.add_column("feature_scores", all_feature_scores)


    return new_ds


def load_llm_annotated_pt_rationale(dataset_path: str, pt_to_extract: List[str]) -> Dataset:
    f"""
    Load the LLM annotated rationale for a given dataset.
    The dataset should have the following columns:
    - message: the message
    - pt_identified: the PTs identified in the message: <pt_name: chunks>
    Args:
        dataset_path: the path to the dataset
        pt_to_extract: the PTs to extract
    """
    all_messages = []
    all_labels = []
    all_chunks = []
    all_feature_scores = []
    if "jsonl" in dataset_path:
        with open(dataset_path, 'r') as f:
            for line in f:
                line_json = json.loads(line)
                if "id" not in line_json:
                    continue
                all_messages.append(line_json["message"])
                all_labels.append(line_json["gt"])
                chunks = []
                feature_scores = []
                # converting overlapping pt 
                pt_identified = line_json["pt_identified"]
                for pt, snippet in pt_identified.items():
                    if snippet == "":
                        continue
                    elif pt not in pt_to_extract:
                        continue
                    else:
                        chunks.append(snippet)
                        feature_scores.append(1)
                all_chunks.append(chunks)
                all_feature_scores.append(feature_scores)
    else:
        raise ValueError(f"Invalid dataset path: {dataset_path}")
    dataset = Dataset.from_dict({
        "text": all_messages,
        "labels": all_labels,
        "chunks": all_chunks,
        "feature_score_aggregated": all_feature_scores
    }) # the naming is misleading but it's because the training script assumes the column name is "feature_score_aggregated"
    return dataset