from transformers import ViTConfig


class BNTConfig(ViTConfig):
    model_type = 'bnt'

    def __init__(
        self,
        num_clusters=112,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_clusters = num_clusters


__all__ = ['BNTConfig']
