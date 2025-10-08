# this script contains the function to extract rationale for each message

from feature_extractor.extractors import ZeroShotClassifier
from typing import List
from datasets import Dataset, DatasetDict
import numpy as np
from llm_query.utils import mkdir_p
from typing import Union


class ScoreAggregator:
    """
    Callable aggregator that applies tanh(c * sum(scores)).

    Initialize with a preset c (we recommend c = number of features),
    then call the instance with a list of scores.
    """

    def __init__(self, c: int = 9, pre_activate: bool = False):
        self.pre_activate = pre_activate
        self.c = c

    def _activate(self, s: float) -> float:
        """
        Piecewise linear:
        - [0, 0.5]: map to 0
        - [0.5, 0.7]: map to [0, 0.3] (slow rise)
        - [0.7, 1.0]: map to [0.3, 1.0] (fast rise)
        """
        if s < 0.5:
            return 0.0
        elif s < 0.7:
            return (s - 0.5) / (0.7 - 0.5) * 0.3
        else:
            return 0.3 + (s - 0.7) / (1.0 - 0.7) * 0.7

    def __call__(self, scores: List[List[float]]) -> List[float]:
        ret = []
        for score in scores:
            if self.pre_activate: # activate the scores before aggregation
                sum_scores = sum(self._activate(s) for s in score)
            else:
                sum_scores = sum(score)
            ret.append(np.tanh(self.c * sum_scores))
        return ret


def annotate_rationale(model: str, 
                       dataset: Union[Dataset, DatasetDict], 
                       features: List[str],
                       save_dir: str,
                       batch_size: int,
                       sentence_partitioner: str
                       ) -> Union[Dataset, DatasetDict]:
    """
    Annotate the rationale for each message using ZeroShotClassifier

    Args:
        model (str): The zero shot classifier model name
        dataset (Union[Dataset, DatasetDict]): The dataset to annotate (can have train/test splits)
        features (List[str]): The features to annotate
        annotated_ds_dir (str): Directory to save annotated dataset
        batch_size (int): Number of text segments to process in parallel (passed to pipeline)
    Returns:
        Union[Dataset, DatasetDict]: The annotated dataset
    """
    
    mkdir_p(save_dir)
    extractor = ZeroShotClassifier(model)
    
    # Check if dataset has splits (is a DatasetDict)
    if isinstance(dataset, DatasetDict):
        # Process each split separately
        annotated_splits = {}
        for split_name, split_dataset in dataset.items():
            print(f"Annotating {split_name} split...")
            annotated_splits[split_name] = _annotate_single_dataset(
                extractor, split_dataset, features, batch_size, sentence_partitioner
            )
        
        # Create new DatasetDict
        new_ds = DatasetDict(annotated_splits)
    else:
        # Process single dataset
        new_ds = _annotate_single_dataset(extractor, dataset, features, batch_size)
    
    # Save to disk
    new_ds.save_to_disk(save_dir)
    return new_ds


def _annotate_single_dataset(extractor: ZeroShotClassifier, 
                             dataset: Dataset, 
                             features: List[str],
                             batch_size: int,
                             sentence_partitioner: str) -> Dataset:
    """
    Helper function to annotate a single dataset (without splits)
    
    Args:
        extractor: ZeroShotClassifier instance
        dataset: Single Dataset object
        features: List of features to extract
        batch_size: Number of text segments to process in parallel (passed to pipeline)
    Returns:
        Dataset: Annotated dataset with sentences and pt_scores
    """
    messages = dataset["text"]

    print(f"Extracting features for {len(messages)} messages")
    
    rationales = extractor.extract_features_batched(
        messages, 
        features,
        sentence_partition=True,
        batch_size=batch_size,
        sentence_partitioner=sentence_partitioner,
    )
    
    # Build lists for new columns
    all_sentences = []
    all_feature_scores = []
    
    for rationale in rationales:
        sentences = []
        feature_scores = []
        for sentence, feature_score in rationale:  # each message is split into sentences
            sentences.append(sentence)  # each sentence in the message
            feature_scores.append(feature_score)
        all_sentences.append(sentences)
        all_feature_scores.append(feature_scores)

    # Add new columns to dataset
    new_ds = dataset.add_column("sentences", all_sentences)
    new_ds = new_ds.add_column("feature_scores", all_feature_scores)


    return new_ds

