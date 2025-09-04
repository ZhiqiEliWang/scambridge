from sentence_transformers import SentenceTransformer
from typing import List
from torch import Tensor


def load_embedding_model(model_name):
    if "Qwen3-Embedding" in model_name:
        model = SentenceTransformer(
            "Qwen/Qwen3-Embedding-0.6B",
            model_kwargs={
                        "attn_implementation": "flash_attention_2", 
                        "device_map": "auto"
                          },
            tokenizer_kwargs={"padding_side": "left"},
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return model

class Extractor():
    def __init__(self, text):
        self.text = text
    
    def extract_feature(self, feature):
        """
        extract the feature from text
        """
        pass

class EmbeddingExtractor(Extractor):
    """
    Extract feature by embedding
    """
    def __init__(self, text, model_name, chunk_size):
        super().__init__(text)
        self.model = SentenceTransformer(model_name)

        # break the text into chunks if chunk_size > 0
        text_list = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)] if chunk_size > 0 else [text]
        self.text_ebd_list = self.model.encode(text_list)


    def extract_features(self, features:List[str], aggregation) -> List[float]:
        """
        extract the features from text
        """
        features_ebd_list = [
            self.model.encode(feature) for feature in features
        ]

        similarities = []

        for f_ebd in features_ebd_list:
            sim = [self.model.similarity(f_ebd, t_ebd) for t_ebd in self.text_ebd_list]
            if aggregation == "max":
                similarities.append(max(sim))
            elif aggregation == "mean":
                similarities.append(sum(sim)/len(sim))
            else:
                raise ValueError(f"Unknown aggregation method: {aggregation}")

        # float-ify similarities
        similarities = [float(s) for s in similarities]
        return similarities