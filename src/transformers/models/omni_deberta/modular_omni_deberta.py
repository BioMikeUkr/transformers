# Copyright 2026 Knowledgator and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PyTorch OmniDeBERTa: one DeBERTa-v2 encoder shared by text, images and audio."""

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...configuration_utils import PreTrainedConfig
from ...masking_utils import create_bidirectional_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import (
    BaseModelOutputWithPooling,
    MaskedLMOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
)
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring, torch_compilable_check
from ...utils.generic import can_return_tuple
from ...utils.output_capturing import capture_outputs
from ..deberta_v2.modeling_deberta_v2 import (
    DebertaV2Intermediate,
    DebertaV2Output,
    DebertaV2SelfOutput,
    make_log_bucket_position,
)
from ..wav2vec2_conformer.modeling_wav2vec2_conformer import eager_attention_forward
from .generation_omni_deberta import OmniDebertaGenerationConfig, OmniDebertaGenerationMixin


MODALITIES = ("text", "image", "audio")
# rows of `OmniDebertaEmbeddings.modality_embeddings` and indices of the feed-forward experts
TEXT = 0
IMAGE = 1
AUDIO = 2


@auto_docstring(checkpoint="knowledgator/OmniDeBERTa-300M-A115M-Base")
@strict
class OmniDebertaConfig(PreTrainedConfig):
    r"""
    embedding_size (`int`, *optional*, defaults to 256):
        Width of the word embeddings; projected to `hidden_size` when different.
    relative_attention (`bool`, *optional*, defaults to `True`):
        Whether to use disentangled relative position attention (the `pos_att_type` terms).
    max_relative_positions (`int`, *optional*, defaults to -1):
        Largest relative distance; `max_position_embeddings` when not positive.
    position_buckets (`int`, *optional*, defaults to 512):
        Number of log buckets of the relative positions; 0 for one embedding per distance.
    norm_rel_ebd (`str`, *optional*, defaults to `"layer_norm"`):
        Normalization of the relative embeddings: `"layer_norm"` or `"none"`.
    share_att_key (`bool`, *optional*, defaults to `True`):
        Whether to project the relative embeddings with the content key / query projections.
    pos_att_type (`list[str]`, *optional*, defaults to `["c2p"]`):
        Disentangled attention terms: `"c2p"` (content to position) and / or `"p2c"` (position to content).
    position_biased_input (`bool`, *optional*, defaults to `False`):
        Whether to add absolute position embeddings to the word embeddings.
    image_size (`int`, *optional*, defaults to 256):
        Height and width of the images, cut into `patch_size` x `patch_size` patches, one position each.
    patch_size (`int`, *optional*, defaults to 16):
        Side of an image patch in pixels.
    num_channels (`int`, *optional*, defaults to 3):
        Channels of the images.
    num_mel_bins (`int`, *optional*, defaults to 128):
        Mel bins of the audio features.
    audio_conv_channels (`list[int]`, *optional*, defaults to `[128, 32]`):
        Channels of the two stride-2 convolutions of the audio stem: four mel frames make one audio position.
    relative_2d_layers (`list[int]`, *optional*, defaults to `[]`):
        1-based indices of the layers in which image patches use 2-D relative positions (rows `relative_2d_stride`
        apart, columns 1 apart). The other layers use the token order.
    relative_2d_stride (`int`, *optional*, defaults to 32):
        Position step between two patch rows in `relative_2d_layers`; at least the number of patch columns.
    modal_experts (`bool`, *optional*, defaults to `False`):
        Whether every layer has three feed-forward experts (text, image, audio) chosen per token by a fixed rule
        instead of one feed-forward block: patches go to the image expert, audio positions to the audio expert,
        words to the text expert, and the tokens of `expert_routed_token_ids` to the medium of their sequence
        (image if it holds an image, else audio if it holds a clip, else text).
    expert_routed_token_ids (`list[int]`, *optional*):
        Special tokens routed to the medium of their sequence: padding, `[CLS]`, `[SEP]`, the media boundaries,
        `[EMBED]` and the task markers.
    embed_token_pooling (`bool`, *optional*, defaults to `True`):
        Whether the sequence embedding is read at the first `[EMBED]` token (the first token when a sequence has
        none) instead of at `[CLS]`.
    projection_dim (`int`, *optional*, defaults to 768):
        Size of the sequence embedding (`pooler_output`).
    segment_head_dim (`int`, *optional*, defaults to 256):
        Width of the MLPs the `[SEGMENT]` state and the patch states go through before their scaled dot product in
        [`OmniDebertaForImageSegmentation`]; 0 for the dot product of the encoder states.
    segment_box_head (`bool`, *optional*, defaults to `True`):
        Whether [`OmniDebertaForImageSegmentation`] also predicts the box of the instance of every patch.
    segment_dice_weight (`float`, *optional*, defaults to 1.0):
        Weight of the soft Dice term of the segmentation loss.
    segment_box_loss_weight (`float`, *optional*, defaults to 1.0):
        Weight of the box loss in the segmentation loss.
    modalities (`list[str]`, *optional*, defaults to `["text", "image", "audio"]`):
        Modalities the model is built for. Without `"image"` / `"audio"` the model has no stem and no expert for
        it, and loading skips those weights. Without `"text"` (with `modal_experts`) the model has no text expert
        and encodes images or clips alone, whose special tokens go to the expert of their medium.
    mask_token_id (`int`, *optional*, defaults to 128000):
        Id of `[MASK]`.
    boi_token_id (`int`, *optional*, defaults to 128001):
        Id of `[IMG]`, the token before the patches of an image.
    eoi_token_id (`int`, *optional*, defaults to 128002):
        Id of `[/IMG]`, the token after the patches of an image.
    boa_token_id (`int`, *optional*, defaults to 128003):
        Id of `[AUD]`, the token before the positions of a clip.
    eoa_token_id (`int`, *optional*, defaults to 128004):
        Id of `[/AUD]`, the token after the positions of a clip.
    blank_token_id (`int`, *optional*, defaults to 128005):
        Id of `[BLANK]`, the token generation fills a slot too many with.
    embed_token_id (`int`, *optional*, defaults to 128009):
        Id of `[EMBED]`, the token the sequence embedding is read at.
    segment_token_id (`int`, *optional*, defaults to 128010):
        Id of `[SEGMENT]`, the segmentation task marker whose state is the query.
    image_token_id (`int`, *optional*, defaults to 128011):
        Id of the image patch placeholder.
    audio_token_id (`int`, *optional*, defaults to 128012):
        Id of the audio position placeholder.

    Example:

    ```python
    >>> from transformers import OmniDebertaConfig, OmniDebertaModel

    >>> configuration = OmniDebertaConfig()
    >>> model = OmniDebertaModel(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "omni_deberta"

    vocab_size: int = 128100
    hidden_size: int = 768
    embedding_size: int = 256
    num_hidden_layers: int = 16
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    hidden_dropout_prob: float | int = 0.0
    attention_probs_dropout_prob: float | int = 0.0
    max_position_embeddings: int = 8192
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-7
    relative_attention: bool = True
    max_relative_positions: int = -1
    position_buckets: int = 512
    norm_rel_ebd: str = "layer_norm"
    share_att_key: bool = True
    pos_att_type: str | list[str] | tuple[str, ...] | None = ("c2p",)
    position_biased_input: bool = False
    image_size: int = 256
    patch_size: int = 16
    num_channels: int = 3
    num_mel_bins: int = 128
    audio_conv_channels: list[int] | tuple[int, ...] = (128, 32)
    relative_2d_layers: list[int] | tuple[int, ...] = ()
    relative_2d_stride: int = 32
    modal_experts: bool = False
    expert_routed_token_ids: list[int] | tuple[int, ...] = (
        0, 1, 2, 128001, 128002, 128003, 128004, 128006, 128007, 128008, 128009, 128010,
    )  # fmt: skip
    embed_token_pooling: bool = True
    projection_dim: int = 768
    segment_head_dim: int = 256
    segment_box_head: bool = True
    segment_dice_weight: float = 1.0
    segment_box_loss_weight: float = 1.0
    modalities: list[str] | tuple[str, ...] = MODALITIES
    classifier_dropout: float | int | None = None
    pad_token_id: int | None = 0
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    mask_token_id: int = 128000
    boi_token_id: int = 128001
    eoi_token_id: int = 128002
    boa_token_id: int = 128003
    eoa_token_id: int = 128004
    blank_token_id: int = 128005
    embed_token_id: int = 128009
    segment_token_id: int = 128010
    image_token_id: int = 128011
    audio_token_id: int = 128012
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        if isinstance(self.pos_att_type, str):
            self.pos_att_type = [x.strip() for x in self.pos_att_type.lower().split("|")]
        self.pos_att_type = list(self.pos_att_type or [])
        self.audio_conv_channels = list(self.audio_conv_channels)
        self.relative_2d_layers = list(self.relative_2d_layers)
        self.expert_routed_token_ids = list(self.expert_routed_token_ids)
        self.modalities = [m for m in MODALITIES if m in self.modalities]
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be a multiple of num_attention_heads "
                f"({self.num_attention_heads})"
            )
        if not self.modalities:
            raise ValueError("modalities must name at least one of 'text', 'image' and 'audio'")
        if "text" not in self.modalities and not self.modal_experts:
            raise ValueError(f"a model without modal experts needs the text modality, got {self.modalities}")
        if not set(self.pos_att_type) <= {"c2p", "p2c"}:
            raise ValueError(f"pos_att_type must be among 'c2p' and 'p2c', got {self.pos_att_type}")
        if self.relative_2d_layers and self.relative_2d_stride < self.image_size // self.patch_size:
            raise ValueError(
                f"relative_2d_stride ({self.relative_2d_stride}) must be at least the number of patch columns "
                f"({self.image_size // self.patch_size})"
            )


@auto_docstring(
    custom_intro="""
    Output of [`OmniDebertaForImageSegmentation`].
    """
)
@dataclass
class OmniDebertaImageSegmentationOutput(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is given):
        Mask loss (BCE + `config.segment_dice_weight` x soft Dice) plus `config.segment_box_loss_weight` x box loss
        (L1 of the log distances to the box sides + 1 - GIoU) when `boxes` is given.
    logits (`torch.FloatTensor` of shape `(batch_size, num_patches)`):
        Above 0 for the patches that show what the text after `[SEGMENT]` names.
    pred_boxes (`torch.FloatTensor` of shape `(batch_size, num_patches, 4)`, *optional*):
        Box `(x0, y0, x1, y1)` in pixels of the instance every patch belongs to (`config.segment_box_head`).
    """

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    pred_boxes: torch.FloatTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None


@auto_docstring(
    custom_intro="""
    Output of [`OmniDebertaForReplacedTokenDetection`].
    """
)
@dataclass
class OmniDebertaReplacedTokenDetectionOutput(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is given):
        Binary cross entropy over the positions whose label is not -100.
    logits (`torch.FloatTensor` of shape `(batch_size, sequence_length)`):
        Above 0 for a word a generator put there.
    """

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None


@auto_docstring(
    custom_intro="""
    Output of [`OmniDebertaForCTC`].
    """
)
@dataclass
class OmniDebertaCTCOutput(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is given):
        CTC loss (blank = `config.pad_token_id`).
    logits (`torch.FloatTensor` of shape `(batch_size, audio_length, vocab_size)`):
        Logits at the audio positions of every sequence, padded to the longest.
    logits_lengths (`torch.LongTensor` of shape `(batch_size,)`):
        Audio positions of every sequence.
    """

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    logits_lengths: torch.LongTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None


def build_relative_position(positions: torch.Tensor, bucket_size: int = -1, max_position: int = -1) -> torch.Tensor:
    """Relative position (bucket) of every query-key pair, from token positions of shape `(..., length)`."""
    relative = positions[..., :, None] - positions[..., None, :]
    if bucket_size > 0 and max_position > 0:
        relative = make_log_bucket_position(relative, bucket_size, max_position)
    return relative.long()


class OmniDebertaImageStem(nn.Module):
    """Image -> patch tokens: a linear projection of every patch plus a learned row and column embedding."""

    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        self.patch_size = config.patch_size
        self.grid = config.image_size // config.patch_size
        self.patch_proj = nn.Linear(config.num_channels * config.patch_size**2, config.hidden_size, bias=False)
        self.row_embeddings = nn.Embedding(self.grid, config.hidden_size)
        self.column_embeddings = nn.Embedding(self.grid, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """`(images, channels, height, width)` -> `(images, patches, hidden_size)`, patches in row-major order."""
        images, channels = pixel_values.shape[:2]
        grid, patch = self.grid, self.patch_size
        patches = pixel_values.to(self.patch_proj.weight.dtype)
        patches = patches.reshape(images, channels, grid, patch, grid, patch).permute(0, 2, 4, 3, 5, 1)
        patches = self.patch_proj(patches.reshape(images, grid * grid, patch * patch * channels))
        index = torch.arange(grid, device=patches.device)
        position = self.row_embeddings(index)[:, None, :] + self.column_embeddings(index)[None, :, :]
        return self.layer_norm(patches + position.reshape(1, grid * grid, -1).to(patches.dtype))


class OmniDebertaAudioStem(nn.Module):
    """Log-mel frames -> audio tokens: two 3x3 stride-2 convolutions and a projection, four frames per token."""

    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        first, second = config.audio_conv_channels
        self.conv1 = nn.Conv2d(1, first, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = nn.LayerNorm(first, eps=config.layer_norm_eps)
        self.conv2 = nn.Conv2d(first, second, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm2 = nn.LayerNorm(second, eps=config.layer_norm_eps)
        self.proj = nn.Linear(second * (config.num_mel_bins // 4), config.hidden_size, bias=False)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    @staticmethod
    def num_tokens(num_frames: torch.Tensor) -> torch.Tensor:
        """Audio tokens made from `num_frames` mel frames."""
        tokens = (num_frames - 1) // 2 + 1
        return (tokens - 1) // 2 + 1

    def forward(self, input_features: torch.Tensor, input_features_mask: torch.Tensor) -> torch.Tensor:
        """`(clips, frames, mel)` and the frame mask -> the tokens of the real frames, `(tokens, hidden_size)`."""
        mask = input_features_mask.bool()
        hidden = (input_features * mask[..., None]).unsqueeze(1).to(self.conv1.weight.dtype)
        hidden = torch.relu(self.norm1(self.conv1(hidden).permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        hidden = hidden * mask[:, ::2][:, None, :, None]
        hidden = torch.relu(self.norm2(self.conv2(hidden).permute(0, 2, 3, 1)))  # (clips, tokens, mel / 4, channels)
        hidden = self.layer_norm(self.proj(hidden.flatten(2)))
        valid = torch.arange(hidden.shape[1], device=hidden.device)[None, :] < self.num_tokens(mask.sum(1))[:, None]
        return hidden[valid]


class OmniDebertaEmbeddings(nn.Module):
    """Words, image patches and audio frames -> one sequence of `hidden_size` vectors."""

    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.embedding_size, padding_idx=config.pad_token_id)
        # CODEPATH: absolute positions of DeBERTa-v2; released checkpoints use relative positions only.
        self.position_embeddings = (
            nn.Embedding(config.max_position_embeddings, config.embedding_size)
            if config.position_biased_input
            else None
        )
        # CODEPATH: factorized word embeddings (embedding_size < hidden_size), as in all released checkpoints.
        self.embed_proj = (
            nn.Linear(config.embedding_size, config.hidden_size, bias=False)
            if config.embedding_size != config.hidden_size
            else None
        )
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        # CODEPATH: models for one medium (e.g. speech recognition) are built without the other stem.
        self.image_stem = OmniDebertaImageStem(config) if "image" in config.modalities else None
        # CODEPATH: models for one medium (e.g. referring segmentation) are built without the other stem.
        self.audio_stem = OmniDebertaAudioStem(config) if "audio" in config.modalities else None
        self.modality_embeddings = nn.Embedding(len(MODALITIES), config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        modality_ids: torch.LongTensor,
        pixel_values: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embeddings = self.word_embeddings(input_ids)
        if self.position_embeddings is not None:
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            embeddings = embeddings + self.position_embeddings(positions)[None]
        if self.embed_proj is not None:
            embeddings = self.embed_proj(embeddings)
        embeddings = self.LayerNorm(embeddings)

        if pixel_values is not None:
            if self.image_stem is None:
                raise ValueError("This model is built without the image modality.")
            patches = self.image_stem(pixel_values)
            image_mask = modality_ids == IMAGE
            torch_compilable_check(
                image_mask.sum() == patches.shape[0] * patches.shape[1],
                lambda: f"Got {patches.shape[0] * patches.shape[1]} image patches for {int(image_mask.sum())} "
                "image placeholder tokens",
            )
            patches = patches.reshape(-1, patches.shape[-1]).to(embeddings.dtype)
            embeddings = embeddings.masked_scatter(image_mask[..., None], patches)

        if input_features is not None:
            if self.audio_stem is None:
                raise ValueError("This model is built without the audio modality.")
            if input_features_mask is None:
                input_features_mask = torch.ones(input_features.shape[:2], dtype=torch.bool, device=embeddings.device)
            frames = self.audio_stem(input_features, input_features_mask).to(embeddings.dtype)
            audio_mask = modality_ids == AUDIO
            torch_compilable_check(
                audio_mask.sum() == frames.shape[0],
                lambda: f"Got {frames.shape[0]} audio tokens for {int(audio_mask.sum())} audio placeholder tokens",
            )
            embeddings = embeddings.masked_scatter(audio_mask[..., None], frames)

        embeddings = embeddings + self.modality_embeddings(modality_ids).to(embeddings.dtype)
        embeddings = embeddings * attention_mask[..., None].to(embeddings.dtype)
        return self.dropout(embeddings)


class OmniDebertaSelfAttention(nn.Module):
    """DeBERTa-v2 disentangled self-attention; the relative position of every query-key pair is an input."""

    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.is_causal = False
        self.query_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.key_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.value_proj = nn.Linear(config.hidden_size, config.hidden_size)

        # CODEPATH: relative_attention=False is plain content attention, as in DeBERTa-v2.
        self.pos_att_type = config.pos_att_type if config.relative_attention else []
        self.share_att_key = config.share_att_key
        max_relative_positions = config.max_relative_positions
        if max_relative_positions < 1:
            max_relative_positions = config.max_position_embeddings
        self.pos_ebd_size = config.position_buckets if config.position_buckets > 0 else max_relative_positions
        # CODEPATH: released checkpoints share the content projections (share_att_key=True).
        if not config.share_att_key:
            if "c2p" in self.pos_att_type:
                self.pos_key_proj = nn.Linear(config.hidden_size, config.hidden_size)
            if "p2c" in self.pos_att_type:
                self.pos_query_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.pos_dropout = nn.Dropout(config.hidden_dropout_prob)
        self.dropout = config.attention_probs_dropout_prob
        self.scale = math.sqrt(self.attention_head_size * (1 + len(self.pos_att_type)))

    def split_heads(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = (*hidden_states.shape[:-1], self.num_attention_heads, self.attention_head_size)
        return hidden_states.view(shape).transpose(-3, -2)

    def position_bias(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        relative_pos: tuple[torch.Tensor, torch.Tensor],
        rel_embeddings: torch.Tensor,
    ) -> torch.Tensor | None:
        """
        The c2p and p2c terms, divided by the scale: `(batch, heads, length, length)`, or None. `relative_pos` holds
        the gather indices of both terms (`OmniDebertaEncoder.position_index`), shared by all layers.
        """
        if not self.pos_att_type:
            return None
        span = self.pos_ebd_size
        rel_embeddings = self.pos_dropout(rel_embeddings[: 2 * span])[None]
        c2p_index, p2c_index = relative_pos
        shape = (query.shape[0], self.num_attention_heads, query.shape[-2], key.shape[-2])
        bias = None
        # The scale is applied to the `(2 * span)`-row position tables before the gather, not to the
        # `(length, length)` bias, and the indices are views expanded over batch and heads (no copies).
        if "c2p" in self.pos_att_type:
            pos_key = self.split_heads((self.key_proj if self.share_att_key else self.pos_key_proj)(rel_embeddings))
            # Trained c2p terms hold a large constant per query (the query against the mean position key); the
            # softmax ignores it, but in half precision it swallows the part that differs between keys. Centering the
            # position keys removes it exactly.
            pos_key = pos_key - pos_key.mean(-2, keepdim=True)
            c2p = torch.matmul(query, pos_key.transpose(-1, -2) / self.scale)
            bias = torch.gather(c2p, -1, c2p_index.expand(shape))
        if "p2c" in self.pos_att_type:
            pos_query = self.split_heads(
                (self.query_proj if self.share_att_key else self.pos_query_proj)(rel_embeddings)
            )
            p2c = torch.matmul(key, pos_query.transpose(-1, -2) / self.scale)
            p2c = torch.gather(p2c, -1, p2c_index.expand(shape)).transpose(-1, -2)
            bias = p2c if bias is None else bias + p2c
        return bias

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        relative_pos: tuple[torch.Tensor, torch.Tensor] | None = None,
        rel_embeddings: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        query = self.split_heads(self.query_proj(hidden_states))
        key = self.split_heads(self.key_proj(hidden_states))
        value = self.split_heads(self.value_proj(hidden_states))
        position_bias = self.position_bias(query, key, relative_pos, rel_embeddings)
        if position_bias is not None:
            position_bias = position_bias.to(query.dtype)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query,
            key,
            value,
            attention_mask,
            dropout=self.dropout if self.training else 0.0,
            scaling=1 / self.scale,
            position_bias=position_bias,
            **kwargs,
        )
        attn_output = attn_output.reshape(*hidden_states.shape[:-1], -1).contiguous()
        return attn_output, attn_weights


class OmniDebertaSelfOutput(DebertaV2SelfOutput):
    pass


class OmniDebertaAttention(nn.Module):
    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        self.self = OmniDebertaSelfAttention(config)
        self.output = OmniDebertaSelfOutput(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        relative_pos: tuple[torch.Tensor, torch.Tensor] | None = None,
        rel_embeddings: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        self_output, _ = self.self(hidden_states, attention_mask, relative_pos, rel_embeddings, **kwargs)
        return self.output(self_output, hidden_states)


class OmniDebertaIntermediate(DebertaV2Intermediate):
    pass


class OmniDebertaOutput(DebertaV2Output):
    pass


class OmniDebertaExpertRouting(NamedTuple):
    """Tokens grouped by feed-forward expert; built once per forward pass and used by every layer."""

    order: torch.Tensor  # flattened token indices, sorted by expert
    inverse: torch.Tensor  # where every token sits in `order`
    counts: list[int]  # tokens per expert (text, image, audio)


class OmniDebertaLayer(GradientCheckpointingLayer):
    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        self.attention = OmniDebertaAttention(config)
        # the feed-forward block, or with `modal_experts` the text expert
        # CODEPATH: a model built for images or speech alone (`config.modalities` without "text") has no text expert.
        text = "text" in config.modalities or not config.modal_experts
        self.intermediate = OmniDebertaIntermediate(config) if text else None
        self.output = OmniDebertaOutput(config) if text else None
        # CODEPATH: stage-1 checkpoints have one feed-forward block, the released ones one expert per modality.
        if config.modal_experts:
            self.image_intermediate = OmniDebertaIntermediate(config) if "image" in config.modalities else None
            self.image_output = OmniDebertaOutput(config) if "image" in config.modalities else None
            self.audio_intermediate = OmniDebertaIntermediate(config) if "audio" in config.modalities else None
            self.audio_output = OmniDebertaOutput(config) if "audio" in config.modalities else None

    def experts(self) -> list[tuple[nn.Module, nn.Module] | None]:
        """`(intermediate, output)` of the text, image and audio experts (None for a modality not built)."""
        image = (self.image_intermediate, self.image_output) if self.image_intermediate is not None else None
        audio = (self.audio_intermediate, self.audio_output) if self.audio_intermediate is not None else None
        text = (self.intermediate, self.output) if self.intermediate is not None else None
        return [text, image, audio]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        relative_pos: tuple[torch.Tensor, torch.Tensor] | None = None,
        rel_embeddings: torch.Tensor | None = None,
        routing: OmniDebertaExpertRouting | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        attention_output = self.attention(hidden_states, attention_mask, relative_pos, rel_embeddings, **kwargs)
        if routing is None:
            return self.output(self.intermediate(attention_output), attention_output)
        shape = attention_output.shape
        groups = attention_output.reshape(-1, shape[-1])[routing.order].split(routing.counts)
        outputs = []
        for expert, group in zip(self.experts(), groups):
            if expert is not None:
                intermediate, output = expert
                outputs.append(output(intermediate(group), group))
        return torch.cat(outputs)[routing.inverse].view(shape)


class OmniDebertaEncoder(nn.Module):
    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        self.config = config
        self.layer = nn.ModuleList([OmniDebertaLayer(config) for _ in range(config.num_hidden_layers)])
        self.max_relative_positions = config.max_relative_positions
        if self.max_relative_positions < 1:
            self.max_relative_positions = config.max_position_embeddings
        self.position_buckets = config.position_buckets
        size = self.position_buckets if self.position_buckets > 0 else self.max_relative_positions
        # CODEPATH: relative_attention=False has no relative embeddings, as in DeBERTa-v2.
        self.rel_embeddings = nn.Embedding(2 * size, config.hidden_size) if config.relative_attention else None
        norm_rel_ebd = [x.strip() for x in config.norm_rel_ebd.lower().split("|")]
        # CODEPATH: released checkpoints normalize the relative embeddings (norm_rel_ebd="layer_norm").
        self.LayerNorm = (
            nn.LayerNorm(config.hidden_size, config.layer_norm_eps)
            if config.relative_attention and "layer_norm" in norm_rel_ebd
            else None
        )
        self.relative_2d_layers = {int(i) for i in config.relative_2d_layers}
        self.gradient_checkpointing = False

    def get_rel_embedding(self) -> torch.Tensor | None:
        if self.rel_embeddings is None:
            return None
        rel_embeddings = self.rel_embeddings.weight
        if self.LayerNorm is not None:
            rel_embeddings = self.LayerNorm(rel_embeddings)
        return rel_embeddings

    def position_index(self, relative_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        `relative_pos` `(batch, length, length)` -> the gather indices of the c2p and p2c terms, each
        `(batch, 1, length, length)`. Built once per forward and shared by all layers of that kind.
        """
        span = self.position_buckets if self.position_buckets > 0 else self.max_relative_positions
        relative_pos = relative_pos[:, None]
        return (
            torch.clamp(relative_pos + span, 0, 2 * span - 1),
            torch.clamp(-relative_pos + span, 0, 2 * span - 1),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        positions_2d: torch.Tensor | None = None,
        routing: OmniDebertaExpertRouting | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        """
        positions_2d `(batch, length)`: token positions in the layers of `config.relative_2d_layers`; routing: the
        feed-forward expert of every token (`config.modal_experts`).
        """
        rel_embeddings = self.get_rel_embedding()
        sequential = grid = None
        if rel_embeddings is not None:
            order = torch.arange(hidden_states.shape[1], device=hidden_states.device)[None]
            sequential = self.position_index(
                build_relative_position(order, self.position_buckets, self.max_relative_positions)
            )
            if positions_2d is not None:
                grid = self.position_index(
                    build_relative_position(positions_2d, self.position_buckets, self.max_relative_positions)
                )

        for index, layer in enumerate(self.layer, start=1):
            relative_pos = grid if grid is not None and index in self.relative_2d_layers else sequential
            hidden_states = layer(hidden_states, attention_mask, relative_pos, rel_embeddings, routing, **kwargs)
        return hidden_states


@auto_docstring
class OmniDebertaPreTrainedModel(PreTrainedModel):
    config: OmniDebertaConfig
    base_model_prefix = "model"
    main_input_name = "input_ids"
    input_modalities = ("text", "image", "audio")
    supports_gradient_checkpointing = True
    _no_split_modules = ["OmniDebertaLayer"]
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_flash_attn = False  # the relative position terms are an additive bias
    _can_record_outputs = {
        "hidden_states": OmniDebertaLayer,
        "attentions": OmniDebertaSelfAttention,
    }
    # a checkpoint holds the weights of every head and modality; a model loads the ones it has (the weights of a
    # modality it is built without, see `config.modalities`, are only unexpected then)
    _keys_to_ignore_on_load_unexpected = [
        r"^(lm_head|rtd_head)\.",
        r"^segment_(query|key|box)\.",
        r"^model\.pooler\.",
        r"embeddings\.(image|audio)_stem\.",
        r"\.(image|audio)_(intermediate|output)\.",
        r"encoder\.layer\.\d+\.(intermediate|output)\.",
    ]

    def __init__(self, config: OmniDebertaConfig, *inputs, **kwargs):
        # task heads tied to a medium (speech recognition, referring segmentation) build only their modalities
        if set(config.modalities) - set(self.input_modalities):
            config = copy.deepcopy(config)
            config.modalities = [m for m in config.modalities if m in self.input_modalities]
        super().__init__(config, *inputs, **kwargs)

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, OmniDebertaLMHead):
            init.zeros_(module.bias)


@auto_docstring(
    custom_intro="""
    The bare OmniDeBERTa encoder: text, images and audio in one sequence. `pooler_output` is the sequence embedding:
    the L2-normalized projection of the `[EMBED]` state.
    """
)
class OmniDebertaModel(OmniDebertaPreTrainedModel):
    def __init__(self, config: OmniDebertaConfig, add_pooling_layer: bool = True):
        r"""
        add_pooling_layer (`bool`, *optional*, defaults to `True`):
            Whether to build the projection of the sequence embedding (`pooler_output`). The task heads leave it out.
        """
        super().__init__(config)
        self.embeddings = OmniDebertaEmbeddings(config)
        self.encoder = OmniDebertaEncoder(config)
        self.pooler = nn.Linear(config.hidden_size, config.projection_dim) if add_pooling_layer else None
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def get_modality_ids(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        """0 for text, 1 for image patch placeholders, 2 for audio placeholders."""
        modality_ids = torch.zeros_like(input_ids)
        modality_ids = modality_ids.masked_fill(input_ids == self.config.image_token_id, IMAGE)
        return modality_ids.masked_fill(input_ids == self.config.audio_token_id, AUDIO)

    def get_positions_2d(self, modality_ids: torch.LongTensor) -> torch.LongTensor:
        """
        Token positions in the layers with 2-D relative positions. The patch at `(row, column)` of an image sits at
        `first + row * relative_2d_stride + column` (`first`: the position of its first patch); whatever follows an
        image continues after its last patch. Positions are unique inside a sequence.
        """
        grid = self.config.image_size // self.config.patch_size
        extra = self.config.relative_2d_stride - grid
        is_patch = (modality_ids == IMAGE).long()
        index = is_patch.cumsum(1) - is_patch  # patches of the sequence before this token
        finished = index // (grid * grid)  # images completed before this token
        row = torch.where(is_patch.bool(), (index % (grid * grid)) // grid, torch.zeros_like(index))
        shift = extra * ((grid - 1) * finished + row)
        return torch.arange(modality_ids.shape[1], device=modality_ids.device)[None] + shift

    def get_expert_routing(
        self, input_ids: torch.LongTensor, modality_ids: torch.LongTensor
    ) -> OmniDebertaExpertRouting:
        """Feed-forward expert of every token (see `config.modal_experts`), grouped for the layers."""
        medium = torch.where(
            (modality_ids == IMAGE).any(1), IMAGE, torch.where((modality_ids == AUDIO).any(1), AUDIO, TEXT)
        )
        routed = torch.tensor(self.config.expert_routed_token_ids, device=input_ids.device)
        special = (modality_ids == TEXT) & torch.isin(input_ids, routed)
        expert_ids = torch.where(special, medium[:, None], modality_ids).reshape(-1)
        order = torch.argsort(expert_ids, stable=True)
        inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
        counts = torch.bincount(expert_ids, minlength=len(MODALITIES))
        return OmniDebertaExpertRouting(order, inverse, counts.tolist())

    def get_pool_positions(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        """Position of the pooled token of every sequence: the first `[EMBED]` (the first token if a sequence has
        none) with `config.embed_token_pooling`, else `[CLS]` (0)."""
        # CODEPATH: released checkpoints pool at [EMBED]; [CLS] pooling is the DeBERTa-v2 default.
        if not self.config.embed_token_pooling:
            return torch.zeros(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
        return (input_ids == self.config.embed_token_id).int().argmax(1)

    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        r"""
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Token ids made by [`OmniDebertaProcessor`]. An image takes `(image_size / patch_size) ** 2` consecutive
            `config.image_token_id` placeholders, a clip one `config.audio_token_id` placeholder per audio token;
            images and clips fill them in reading order.
        pixel_values (`torch.FloatTensor` of shape `(num_images, num_channels, image_size, image_size)`, *optional*):
            Images, normalized by [`OmniDebertaImageProcessor`].
        input_features (`torch.FloatTensor` of shape `(num_clips, num_frames, num_mel_bins)`, *optional*):
            Log-mel spectrograms made by [`OmniDebertaFeatureExtractor`].
        input_features_mask (`torch.BoolTensor` of shape `(num_clips, num_frames)`, *optional*):
            True for the real mel frames of every clip.
        """
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        modality_ids = self.get_modality_ids(input_ids)
        hidden_states = self.embeddings(
            input_ids, attention_mask, modality_ids, pixel_values, input_features, input_features_mask
        )

        positions_2d = None
        # CODEPATH: released checkpoints give image patches 2-D relative positions in some layers.
        if pixel_values is not None and self.config.relative_2d_layers:
            positions_2d = self.get_positions_2d(modality_ids)
        # CODEPATH: stage-1 checkpoints have one feed-forward block, the released ones one expert per modality.
        routing = self.get_expert_routing(input_ids, modality_ids) if self.config.modal_experts else None
        if routing is not None and routing.counts[TEXT] and "text" not in self.config.modalities:
            raise ValueError("This model is built without the text modality (`config.modalities`), it reads no text.")
        mask = create_bidirectional_mask(
            config=self.config, inputs_embeds=hidden_states, attention_mask=attention_mask
        )
        last_hidden_state = self.encoder(hidden_states, mask, positions_2d, routing, **kwargs)

        pooled = None
        if self.pooler is not None:
            rows = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
            pooled = last_hidden_state[rows, self.get_pool_positions(input_ids).to(rows.device)]
            pooled = self.pooler(pooled)
            pooled = F.normalize(pooled.float(), dim=-1).to(pooled.dtype)
        return BaseModelOutputWithPooling(last_hidden_state=last_hidden_state, pooler_output=pooled)


class OmniDebertaLMHead(nn.Module):
    """Word prediction head; the decoder shares its weight with the word embeddings."""

    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.embedding_size)
        self.transform_act_fn = ACT2FN[config.hidden_act]
        self.LayerNorm = nn.LayerNorm(config.embedding_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.embedding_size, config.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.LayerNorm(self.transform_act_fn(self.dense(hidden_states)))
        return self.decoder(hidden_states) + self.bias


@auto_docstring(
    custom_intro="""
    OmniDeBERTa with the word prediction head: fills `[MASK]` tokens from the text, images and audio around them, and
    generates text (image descriptions, speech transcripts) by mask-predict with [`~OmniDebertaGenerationMixin.generate`].
    """
)
class OmniDebertaForMaskedLM(OmniDebertaPreTrainedModel, OmniDebertaGenerationMixin):
    generation_config_class = OmniDebertaGenerationConfig
    _tied_weights_keys = {"lm_head.decoder.weight": "model.embeddings.word_embeddings.weight"}

    def __init__(self, config: OmniDebertaConfig):
        super().__init__(config)
        self.model = OmniDebertaModel(config, add_pooling_layer=False)
        self.lm_head = OmniDebertaLMHead(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, new_embeddings):
        self.lm_head.decoder = new_embeddings

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MaskedLMOutput:
        r"""
        input_features (`torch.FloatTensor` of shape `(num_clips, num_frames, num_mel_bins)`, *optional*):
            Log-mel spectrograms made by [`OmniDebertaFeatureExtractor`].
        input_features_mask (`torch.BoolTensor` of shape `(num_clips, num_frames)`, *optional*):
            True for the real mel frames of every clip.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Word ids for the masked-language-modeling loss; -100 for the positions without loss.
        """
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            input_features=input_features,
            input_features_mask=input_features_mask,
            **kwargs,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, vocab_size=self.config.vocab_size, **kwargs)
        return MaskedLMOutput(
            loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


class OmniDebertaRtdHead(nn.Module):
    """Replaced token detection: one logit per position."""

    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = ACT2FN[config.hidden_act]
        self.classifier = nn.Linear(config.hidden_size, 1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.activation(self.dense(self.layer_norm(hidden_states)))).squeeze(-1)


@auto_docstring(
    custom_intro="""
    OmniDeBERTa ELECTRA-style discriminator: which words of the text a generator replaced, given the text, images
    and audio.
    """
)
class OmniDebertaForReplacedTokenDetection(OmniDebertaPreTrainedModel):
    def __init__(self, config: OmniDebertaConfig):
        super().__init__(config)
        self.model = OmniDebertaModel(config, add_pooling_layer=False)
        self.rtd_head = OmniDebertaRtdHead(config)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> OmniDebertaReplacedTokenDetectionOutput:
        r"""
        input_features (`torch.FloatTensor` of shape `(num_clips, num_frames, num_mel_bins)`, *optional*):
            Log-mel spectrograms made by [`OmniDebertaFeatureExtractor`].
        input_features_mask (`torch.BoolTensor` of shape `(num_clips, num_frames)`, *optional*):
            True for the real mel frames of every clip.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            1 for a replaced word, 0 for an original one, -100 for the positions without loss.
        """
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            input_features=input_features,
            input_features_mask=input_features_mask,
            **kwargs,
        )
        logits = self.rtd_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            known = labels != -100
            loss = F.binary_cross_entropy_with_logits(logits[known].float(), labels[known].float())
        return OmniDebertaReplacedTokenDetectionOutput(
            loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


class OmniDebertaClassificationHead(nn.Module):
    """Sequence classification from the state of the pooled token (`[EMBED]`, or `[CLS]`)."""

    def __init__(self, config: OmniDebertaConfig):
        super().__init__()
        dropout = config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = ACT2FN[config.hidden_act]
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, pooled_state: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.dropout(self.activation(self.dense(self.dropout(pooled_state)))))


@auto_docstring(
    custom_intro="""
    OmniDeBERTa for classification or regression of a whole sequence: a text, an image, a clip or any mix of them.
    """
)
class OmniDebertaForSequenceClassification(OmniDebertaPreTrainedModel):
    def __init__(self, config: OmniDebertaConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = OmniDebertaModel(config, add_pooling_layer=False)
        self.classifier = OmniDebertaClassificationHead(config)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> SequenceClassifierOutput:
        r"""
        input_features (`torch.FloatTensor` of shape `(num_clips, num_frames, num_mel_bins)`, *optional*):
            Log-mel spectrograms made by [`OmniDebertaFeatureExtractor`].
        input_features_mask (`torch.BoolTensor` of shape `(num_clips, num_frames)`, *optional*):
            True for the real mel frames of every clip.
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in
            `[0, ..., config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square
            loss), if `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            input_features=input_features,
            input_features_mask=input_features_mask,
            **kwargs,
        )
        last_hidden_state = outputs.last_hidden_state
        rows = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
        logits = self.classifier(last_hidden_state[rows, self.model.get_pool_positions(input_ids).to(rows.device)])
        loss = None
        if labels is not None:
            loss = self.loss_function(labels, logits, self.config, **kwargs)
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


@auto_docstring(
    custom_intro="""
    OmniDeBERTa with one label per position: words, image patches or audio positions.
    """
)
class OmniDebertaForTokenClassification(OmniDebertaPreTrainedModel):
    def __init__(self, config: OmniDebertaConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = OmniDebertaModel(config, add_pooling_layer=False)
        dropout = config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> TokenClassifierOutput:
        r"""
        input_features (`torch.FloatTensor` of shape `(num_clips, num_frames, num_mel_bins)`, *optional*):
            Log-mel spectrograms made by [`OmniDebertaFeatureExtractor`].
        input_features_mask (`torch.BoolTensor` of shape `(num_clips, num_frames)`, *optional*):
            True for the real mel frames of every clip.
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the token classification loss. Indices should be in `[0, ..., config.num_labels - 1]`.
        """
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            input_features=input_features,
            input_features_mask=input_features_mask,
            **kwargs,
        )
        logits = self.classifier(self.dropout(outputs.last_hidden_state))
        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.config, **kwargs)
        return TokenClassifierOutput(
            loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


@auto_docstring(
    custom_intro="""
    OmniDeBERTa for extractive question answering: start and end logits of the answer span, with the question and
    context in any modality.
    """
)
class OmniDebertaForQuestionAnswering(OmniDebertaPreTrainedModel):
    def __init__(self, config: OmniDebertaConfig):
        super().__init__(config)
        self.model = OmniDebertaModel(config, add_pooling_layer=False)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        start_positions: torch.LongTensor | None = None,
        end_positions: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> QuestionAnsweringModelOutput:
        r"""
        input_features (`torch.FloatTensor` of shape `(num_clips, num_frames, num_mel_bins)`, *optional*):
            Log-mel spectrograms made by [`OmniDebertaFeatureExtractor`].
        input_features_mask (`torch.BoolTensor` of shape `(num_clips, num_frames)`, *optional*):
            True for the real mel frames of every clip.
        """
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            input_features=input_features,
            input_features_mask=input_features_mask,
            **kwargs,
        )
        start_logits, end_logits = self.qa_outputs(outputs.last_hidden_state).split(1, dim=-1)
        start_logits, end_logits = start_logits.squeeze(-1).contiguous(), end_logits.squeeze(-1).contiguous()
        loss = None
        if start_positions is not None and end_positions is not None:
            loss = self.loss_function(start_logits, end_logits, start_positions, end_positions, **kwargs)
        return QuestionAnsweringModelOutput(
            loss=loss,
            start_logits=start_logits,
            end_logits=end_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


@auto_docstring(
    custom_intro="""
    OmniDeBERTa for speech recognition: CTC over the audio positions with the word vocabulary (blank =
    `config.pad_token_id`). The head is the word prediction head, tied to the word embeddings, so fine-tuning starts
    from the pre-trained one. Built for text and audio only.
    """
)
class OmniDebertaForCTC(OmniDebertaPreTrainedModel):
    input_modalities = ("text", "audio")
    _tied_weights_keys = {"lm_head.decoder.weight": "model.embeddings.word_embeddings.weight"}

    def __init__(self, config: OmniDebertaConfig):
        super().__init__(config)
        self.model = OmniDebertaModel(self.config, add_pooling_layer=False)
        self.lm_head = OmniDebertaLMHead(self.config)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, new_embeddings):
        self.lm_head.decoder = new_embeddings

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        input_features: torch.FloatTensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> OmniDebertaCTCOutput:
        r"""
        input_features (`torch.FloatTensor` of shape `(num_clips, num_frames, num_mel_bins)`, *optional*):
            Log-mel spectrograms made by [`OmniDebertaFeatureExtractor`].
        input_features_mask (`torch.BoolTensor` of shape `(num_clips, num_frames)`, *optional*):
            True for the real mel frames of every clip.
        labels (`torch.LongTensor` of shape `(batch_size, target_length)`, *optional*):
            Transcript word ids, padded with -100.
        """
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            input_features=input_features,
            input_features_mask=input_features_mask,
            **kwargs,
        )
        is_audio = (input_ids == self.config.audio_token_id).to(outputs.last_hidden_state.device)
        lengths = is_audio.sum(1)
        states = torch.split(outputs.last_hidden_state[is_audio], lengths.tolist())
        logits = self.lm_head(nn.utils.rnn.pad_sequence(list(states), batch_first=True))

        loss = None
        if labels is not None:
            known = labels >= 0
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            with torch.backends.cudnn.flags(enabled=False):
                loss = F.ctc_loss(
                    log_probs,
                    labels.masked_select(known),
                    lengths,
                    known.sum(-1),
                    blank=self.config.pad_token_id,
                    reduction="mean",
                    zero_infinity=True,
                )
        return OmniDebertaCTCOutput(
            loss=loss,
            logits=logits,
            logits_lengths=lengths,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class OmniDebertaSegmentMLP(nn.Module):
    def __init__(self, config: OmniDebertaConfig, output_size: int | None = None):
        super().__init__()
        width = config.segment_head_dim or 256
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.fc1 = nn.Linear(config.hidden_size, width)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(width, output_size or width)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation(self.fc1(self.layer_norm(hidden_states))))


def segment_dice_loss(logits: torch.Tensor, target: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """1 - soft Dice over the known patches of each row that shows the object, mean over those rows."""
    target = ((target > 0.5) & known).float()
    prob = torch.sigmoid(logits) * known
    present = (target.sum(1) > 0).float()
    dice = 1 - (2 * (prob * target).sum(1) + 1) / (prob.sum(1) + target.sum(1) + 1)
    return (dice * present).sum() / present.sum().clamp(min=1)


def box_giou(boxes: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """GIoU of `(..., 4)` boxes `(x0, y0, x1, y1)`."""

    def area(box):
        return (box[..., 2] - box[..., 0]).clamp(min=0) * (box[..., 3] - box[..., 1]).clamp(min=0)

    low, high = torch.maximum(boxes[..., :2], target[..., :2]), torch.minimum(boxes[..., 2:], target[..., 2:])
    intersection = (high - low).clamp(min=0).prod(-1)
    union = area(boxes) + area(target) - intersection
    iou = intersection / union.clamp(min=1e-6)
    hull = (torch.maximum(boxes[..., 2:], target[..., 2:]) - torch.minimum(boxes[..., :2], target[..., :2])).prod(-1)
    return iou - (hull - union) / hull.clamp(min=1e-6)


@auto_docstring(
    custom_intro="""
    OmniDeBERTa for referring segmentation: from `[CLS] [SEGMENT] [IMG] patches [/IMG] phrase [SEP]`, whether every
    patch shows what the phrase names, and the box of its instance. The query is the `[SEGMENT]` state. Built for
    text and images only; one image per sequence.
    """
)
class OmniDebertaForImageSegmentation(OmniDebertaPreTrainedModel):
    input_modalities = ("text", "image")

    def __init__(self, config: OmniDebertaConfig):
        super().__init__(config)
        self.model = OmniDebertaModel(self.config, add_pooling_layer=False)
        # CODEPATH: released checkpoints project the query and the patches with MLPs (segment_head_dim=256).
        self.segment_query = OmniDebertaSegmentMLP(self.config) if self.config.segment_head_dim else None
        self.segment_key = OmniDebertaSegmentMLP(self.config) if self.config.segment_head_dim else None
        # CODEPATH: released checkpoints also predict instance boxes.
        self.segment_box = OmniDebertaSegmentMLP(self.config, output_size=4) if self.config.segment_box_head else None
        self.post_init()

    def get_segment_logits(self, query: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        """query `(..., hidden)`, patches `(..., patches, hidden)` -> `(..., patches)` logits."""
        if self.segment_query is not None:
            query, patches = self.segment_query(query), self.segment_key(patches)
        return (patches.float() @ query.float()[..., None])[..., 0] / math.sqrt(query.shape[-1])

    def get_patch_centers(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """x and y in pixels of the center of every patch, row-major."""
        grid, patch = self.config.image_size // self.config.patch_size, self.config.patch_size
        index = torch.arange(grid * grid, device=device)
        return (index % grid + 0.5) * patch, (index // grid + 0.5) * patch

    def get_segment_boxes(self, patches: torch.Tensor) -> torch.Tensor:
        """patches `(..., num_patches, hidden)` -> boxes `(..., num_patches, 4)` `(x0, y0, x1, y1)` in pixels of the
        instance every patch belongs to, predicted as distances from the patch center (exp of the head, in patches)."""
        distance = (self.segment_box(patches).float() + math.log(2.0)).exp() * self.config.patch_size
        cx, cy = self.get_patch_centers(patches.device)
        return torch.stack(
            [cx - distance[..., 0], cy - distance[..., 1], cx + distance[..., 2], cy + distance[..., 3]], -1
        )

    def get_box_loss(self, pred_boxes: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """L1 of the log distances from the patch center to the four sides (in patches) + (1 - GIoU), over the patches
        of an annotated instance."""
        valid = boxes[..., 0] >= 0
        cx, cy = self.get_patch_centers(boxes.device)
        center = torch.stack([cx, cy, cx, cy], -1).expand_as(boxes)[valid]
        sign = torch.tensor([-1.0, -1.0, 1.0, 1.0], device=boxes.device)
        pred, target = pred_boxes[valid], boxes[valid].float()
        patch = self.config.patch_size
        pred_distance = ((pred - center) * sign).clamp(min=1e-3) / patch
        target_distance = ((target - center) * sign).clamp(min=1.0) / patch  # a center may lie just outside its box
        l1 = (pred_distance.log() - target_distance.log()).abs().mean()
        return l1 + (1 - box_giou(pred, target)).mean()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        labels: torch.FloatTensor | None = None,
        boxes: torch.FloatTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> OmniDebertaImageSegmentationOutput:
        r"""
        labels (`torch.FloatTensor` of shape `(batch_size, num_patches)`, *optional*):
            1 for a patch that shows the object, 0 for one that does not, -1 for a patch without loss.
        boxes (`torch.FloatTensor` of shape `(batch_size, num_patches, 4)`, *optional*):
            Box `(x0, y0, x1, y1)` in pixels of the instance on every patch of one, -1 on the other patches.
        """
        outputs = self.model(input_ids, attention_mask=attention_mask, pixel_values=pixel_values, **kwargs)
        last_hidden_state = outputs.last_hidden_state
        rows = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
        input_ids = input_ids.to(last_hidden_state.device)
        is_patch = input_ids == self.config.image_token_id
        num_patches = (self.config.image_size // self.config.patch_size) ** 2
        torch_compilable_check(
            (is_patch.sum(1) == num_patches).all(),
            "Every sequence must hold exactly one image for referring segmentation.",
        )
        query = last_hidden_state[rows, (input_ids == self.config.segment_token_id).int().argmax(1)]
        patches = last_hidden_state[is_patch]
        patches = patches.view(last_hidden_state.shape[0], -1, last_hidden_state.shape[-1])
        logits = self.get_segment_logits(query, patches)
        pred_boxes = self.get_segment_boxes(patches) if self.segment_box is not None else None

        loss = None
        if labels is not None:
            known = labels >= 0
            loss = F.binary_cross_entropy_with_logits(logits[known], labels[known].float())
            loss = loss + self.config.segment_dice_weight * segment_dice_loss(logits, labels, known)
            if boxes is not None and pred_boxes is not None:
                loss = loss + self.config.segment_box_loss_weight * self.get_box_loss(pred_boxes, boxes)
        return OmniDebertaImageSegmentationOutput(
            loss=loss,
            logits=logits,
            pred_boxes=pred_boxes,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "OmniDebertaConfig",
    "OmniDebertaForCTC",
    "OmniDebertaForImageSegmentation",
    "OmniDebertaForMaskedLM",
    "OmniDebertaForQuestionAnswering",
    "OmniDebertaForReplacedTokenDetection",
    "OmniDebertaForSequenceClassification",
    "OmniDebertaForTokenClassification",
    "OmniDebertaModel",
    "OmniDebertaPreTrainedModel",
]
