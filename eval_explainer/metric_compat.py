"""Import the pinned AlignScore release with the paper's newer Transformers version."""


def load_alignscore():
    import torch
    import transformers
    # Upstream imports this training optimizer at module load; inference never calls it.
    # Transformers removed the alias, so supply PyTorch's implementation for that import.
    if not hasattr(transformers, 'AdamW'):
        transformers.AdamW = torch.optim.AdamW
    from alignscore import AlignScore
    return AlignScore
