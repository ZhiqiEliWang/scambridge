from sentence_transformers import SentenceTransformer
from typing import List
import torch


def load_embedding_model(model_name):
    if "Qwen3-Embedding" in model_name:
        model = SentenceTransformer(
            "Qwen/Qwen3-Embedding-0.6B",
            model_kwargs={
                        "attn_implementation": "flash_attention_2", 
                        "device_map": "auto",
                        "dtype": torch.float16
                          },
            tokenizer_kwargs={"padding_side": "left"},
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return model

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
        text_list = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)] if chunk_size > 0 else [text]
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