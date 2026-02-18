import torch
from torch import nn
import transformers
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPooling

from .configuration_bnt import BNTConfig
from ..vit import ViTModel


class DEC(nn.Module):
    def __init__(
        self,
        config: BNTConfig
    ):
        super().__init__()
        encoder_hidden_size = 32
        self.encoder = nn.Sequential(
            nn.Linear(config.image_size * config.hidden_size, encoder_hidden_size),
            nn.LeakyReLU(),
            nn.Linear(encoder_hidden_size, encoder_hidden_size),
            nn.LeakyReLU(),
            nn.Linear(encoder_hidden_size, config.image_size * config.hidden_size)
        )

        self.cluster_centers = nn.Parameter(
            torch.empty(config.num_clusters, config.hidden_size),
            requires_grad=False
        )
        nn.init.orthogonal_(self.cluster_centers)

    def forward(self, batch: torch.Tensor):
        bs, image_size, hidden_size = batch.shape

        # (bs, image_size, hidden_size) -> (bs, image_size * hidden_size)
        encoded: torch.Tensor = self.encoder(batch.view(bs, -1))

        # Assignment
        assignment: torch.Tensor = encoded.view(bs * image_size, hidden_size) @ self.cluster_centers.T
        assignment = assignment.pow(2).softmax(dim=-1).view(bs, image_size, -1)
        # Assignment end

        node_repr = assignment.mT @ encoded.view(bs, image_size, -1)
        return node_repr


class BNTPreTrainedModel(PreTrainedModel):
    config: BNTConfig
    base_model_prefix = 'bnt'
    main_input_name = 'pixel_values'


class BNTModel(BNTPreTrainedModel):
    def __init__(self, config: BNTConfig):
        super().__init__(config)
        self.vit = ViTModel(config, add_pooling_layer=False)
        self.dec = DEC(config)
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.head = transformers.models.siglip.modeling_siglip.SiglipMultiheadAttentionPoolingHead(config)
        self.post_init()

    def forward(self, pixel_values, **kwargs):
        outputs: BaseModelOutputWithPooling = self.vit(pixel_values=pixel_values, **kwargs)
        sequence_output = outputs.last_hidden_state

        pooled_output = self.dec(outputs.last_hidden_state)
        pooled_output = self.norm(pooled_output)
        pooled_output = self.head(pooled_output)

        return BaseModelOutputWithPooling(last_hidden_state=sequence_output, pooler_output=pooled_output)


__all__ = ['BNTModel']
