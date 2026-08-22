"""Native slime/Megatron training support for Qwen3-VL dense models (e.g. Qwen3-VL-8B).

slime upstream ships full native training only for Qwen3.5-VL
(third_party/slime/slime_plugins/models/qwen3_5_vl.py) plus a megatron->HF
export mapping for Qwen3-VL (megatron_to_hf/qwen3_vl.py, dispatched on
"qwen3vl" in the hf-config class name — which matches automatically).
This module supplies the missing pieces, entirely outside the slime tree:

  1. an hf->megatron weight loader for model_type "qwen3_vl", registered into
     slime's loader table at import time;
  2. a model provider: Megatron dense Qwen3 language tower + replicated HF
     Qwen3VLVisionModel, with Qwen3-VL's interleaved MRoPE (identical layout
     to Qwen3.5's, so the plugin's rotary class is reused) and DEEPSTACK
     feature injection (vision features added to the outputs of the first
     len(deepstack_visual_indexes) decoder layers at visual-token positions —
     mirrors transformers' Qwen3VLTextModel.forward).

Wire with (in the launch script, after sourcing scripts/models/qwen3-8B.sh):
    MODEL_ARGS+=(--spec codemimic.slime_ext.qwen3_vl get_qwen3_vl_model_provider)

Constraints: packed sequences required (like the qwen3.5 plugin); deepstack
injection requires context-parallel-size 1 and no sequence-parallel (run TP=1
for the 8B — it fits comfortably).
"""

from __future__ import annotations

import torch
from megatron.core import mpu, tensor_parallel
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.module import MegatronModule
from transformers import AutoConfig

from slime_plugins.models.qwen3_5_vl import Qwen3_5MultimodalRotaryEmbedding
from slime_plugins.models.qwen3_5_vl_utils import (
    build_packed_mrope_position_ids,
    gather_packed_input_ids,
    get_packed_cp_local_indices,
)

# --------------------------------------------------------------------------- #
# hf -> megatron weight loading
# --------------------------------------------------------------------------- #


def qwen3_vl_hf_tensor(name: str, reader, hf_config) -> torch.Tensor:
    """Map a Megatron parameter/buffer name to the HF checkpoint tensor.

    Megatron names (after slime strips `module.` wrappers and the
    `language_model.` prefix): `embedding.*`, `decoder.layers.N.*`,
    `output_layer.weight`, and `vision_model.*` for the replicated ViT.
    HF names: `model.language_model.*`, `lm_head.weight`, `model.visual.*`.
    """
    from slime.backends.megatron_utils.hf_to_megatron.common import strip_mcore_wrappers
    from slime.backends.megatron_utils.hf_to_megatron.qwen import qwen_hf_tensor

    name = strip_mcore_wrappers(name)
    if name.startswith("vision_model."):
        return reader.get_tensor("model.visual." + name.removeprefix("vision_model."))

    text_config = getattr(hf_config, "text_config", hf_config)
    return qwen_hf_tensor(name, _LanguageReaderAdapter(reader), text_config)


class _LanguageReaderAdapter:
    """Redirect the plain-Qwen reader names into the VL checkpoint layout."""

    def __init__(self, reader):
        self._reader = reader

    def _translate(self, name: str) -> str:
        if name.startswith("model."):
            return "model.language_model." + name.removeprefix("model.")
        return name  # lm_head.weight

    def __contains__(self, name: str) -> bool:
        return self._translate(name) in self._reader

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._reader.get_tensor(self._translate(name))


def register() -> None:
    """Install the qwen3_vl loader into slime's hf->megatron table and fix the
    export-side vocab unpadder for `language_model.`-prefixed param names."""
    from slime.backends.megatron_utils import hf_to_megatron, megatron_to_hf

    hf_to_megatron._LOADERS.setdefault("qwen3_vl", qwen3_vl_hf_tensor)

    # slime's remove_padding() matches {"embedding.word_embeddings.weight",
    # "output_layer.weight"} after stripping only "module." prefixes. Our VL
    # model nests the LM under `language_model.`, so at TP>1 the vocab-padded
    # embedding (151936 -> 152064) would reach sglang unsliced and crash its
    # weight loader. Patch the module-level binding convert_to_hf() uses.
    if not getattr(megatron_to_hf, "_codemimic_vocab_unpad_patched", False):
        def _remove_padding_vl(name, param, vocab_size):
            stripped = name
            while stripped.startswith("module."):
                stripped = stripped.removeprefix("module.")
            stripped = stripped.removeprefix("language_model.")
            if stripped in {"embedding.word_embeddings.weight", "output_layer.weight"}:
                return param[:vocab_size]
            return param

        megatron_to_hf.remove_padding = _remove_padding_vl
        megatron_to_hf._codemimic_vocab_unpad_patched = True


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #


def _load_vision_model(hf_config, dtype: torch.dtype, use_cpu_initialization: bool):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    device = torch.device("cpu") if use_cpu_initialization else torch.device("cuda", torch.cuda.current_device())
    with device:
        vision_model = Qwen3VLVisionModel._from_config(hf_config.vision_config)
    vision_model.to(dtype=dtype)

    # Replicated across TP ranks: mark so slime's exporter does not all-gather.
    for parameter in vision_model.parameters():
        parameter.tensor_model_parallel = False
        parameter.partition_dim = -1
        parameter.partition_stride = 1
    return vision_model


def _mrope_section(text_config) -> list[int]:
    rope = getattr(text_config, "rope_parameters", None) or getattr(text_config, "rope_scaling", None)
    if not rope or "mrope_section" not in rope:
        raise ValueError("Qwen3-VL text config lacks mrope_section")
    if not rope.get("mrope_interleaved", False):
        raise ValueError("expected interleaved mrope (Qwen3-VL); got a non-interleaved layout")
    return list(rope["mrope_section"])


class Qwen3VLModel(MegatronModule):
    """Megatron dense Qwen3 language model + replicated HF ViT with deepstack."""

    def __init__(
        self,
        config,
        language_layer_spec,
        hf_config,
        args,
        *,
        pre_process: bool,
        post_process: bool,
        vp_stage: int | None,
    ) -> None:
        super().__init__(config=config)
        self.pre_process = pre_process
        self.post_process = post_process
        self.image_token_id = hf_config.image_token_id
        self.video_token_id = hf_config.video_token_id
        self.vision_start_token_id = hf_config.vision_start_token_id
        self.spatial_merge_size = hf_config.vision_config.spatial_merge_size
        self.num_deepstack_layers = len(hf_config.vision_config.deepstack_visual_indexes)

        config.mrope_section = _mrope_section(hf_config.text_config)
        config.apply_rope_fusion = False

        self.language_model = GPTModel(
            config=config,
            transformer_layer_spec=language_layer_spec,
            vocab_size=args.padded_vocab_size,
            max_sequence_length=args.max_position_embeddings,
            pre_process=pre_process,
            post_process=post_process,
            fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
            parallel_output=True,
            share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
            position_embedding_type="mrope",
            rotary_percent=args.rotary_percent,
            rotary_base=args.rotary_base,
            rope_scaling=args.use_rope_scaling,
            scatter_embedding_sequence_parallel=False,
            **({"vp_stage": vp_stage} if vp_stage is not None else {}),
        )
        # Qwen3-VL uses the same interleaved T/H/W MRoPE layout as Qwen3.5.
        self.language_model.rotary_pos_emb = Qwen3_5MultimodalRotaryEmbedding(
            kv_channels=config.kv_channels,
            rotary_percent=args.rotary_percent,
            rotary_interleaved=config.rotary_interleaved,
            rotary_base=args.rotary_base,
        )

        self.vision_model = (
            _load_vision_model(hf_config, config.params_dtype, config.use_cpu_initialization)
            if pre_process
            else None
        )
        if self.vision_model is not None and getattr(config, "recompute_granularity", None):
            # activation checkpointing on the ViT — its activations are the
            # largest single contributor to train-step memory with 7 images/sample
            self.vision_model.gradient_checkpointing_enable()
        self.share_embeddings_and_output_weights = self.language_model.share_embeddings_and_output_weights

        # transient per-forward deepstack payload consumed by layer hooks
        self._deepstack_embeds: list[torch.Tensor] | None = None
        self._deepstack_mask: torch.Tensor | None = None
        if pre_process:
            self._install_deepstack_hooks()

    @property
    def decoder(self):
        return self.language_model.decoder

    def shared_embedding_or_output_weight(self):
        return self.language_model.shared_embedding_or_output_weight()

    def set_input_tensor(self, input_tensor) -> None:
        self.language_model.set_input_tensor(input_tensor)

    # ---------------- deepstack ---------------- #

    def _install_deepstack_hooks(self) -> None:
        """Add vision features to the outputs of the first N decoder layers at
        visual-token positions — mirrors Qwen3VLTextModel.forward."""
        layers = self.language_model.decoder.layers
        for local_idx, layer in enumerate(layers):
            global_idx = getattr(layer, "layer_number", local_idx + 1) - 1
            if global_idx >= self.num_deepstack_layers:
                continue

            def hook(module, inputs, output, _idx=global_idx):  # noqa: ARG001
                if self._deepstack_embeds is None:
                    return output
                hidden, context = output if isinstance(output, tuple) else (output, None)
                embeds = self._deepstack_embeds[_idx].to(device=hidden.device, dtype=hidden.dtype)
                hidden = hidden.clone()
                # packed layout: [seq, 1, hidden]
                hidden[self._deepstack_mask, 0, :] += embeds
                return (hidden, context) if isinstance(output, tuple) else hidden

            layer.register_forward_hook(hook)

    # ---------------- vision ---------------- #

    def _inject_vision_embeddings(
        self,
        input_ids: torch.Tensor,
        full_input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cp_group,
        pixel_values: torch.Tensor | None,
        pixel_values_videos: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        video_grid_thw: torch.Tensor | None,
    ) -> torch.Tensor:
        embeddings = self.language_model.embedding(input_ids=input_ids, position_ids=None).clone()
        embeddings_bsh = embeddings.transpose(0, 1).contiguous()
        if cp_group is None or cp_group.size() == 1:
            # identity mapping; the CP util would demand even per-sequence
            # lengths even at cp=1, which unpadded packed batches violate
            local_indices = torch.arange(input_ids.shape[1], device=input_ids.device)
        else:
            local_indices = get_packed_cp_local_indices(
                cu_seqlens,
                cp_group.size(),
                cp_group.rank(),
                input_ids.device,
            )

        deepstack_embeds: list[torch.Tensor] | None = None
        deepstack_mask: torch.Tensor | None = None

        for values, grids, token_id in (
            (pixel_values, image_grid_thw, self.image_token_id),
            (pixel_values_videos, video_grid_thw, self.video_token_id),
        ):
            if values is None:
                continue
            if grids is None:
                raise ValueError("Qwen3-VL pixel values require matching grid_thw")
            vision_output = self.vision_model(values.to(dtype=self.vision_model.dtype), grid_thw=grids)
            vision_embeddings = vision_output.pooler_output.to(device=embeddings.device, dtype=embeddings.dtype)
            full_vision_positions = (full_input_ids[0] == token_id).nonzero(as_tuple=False).flatten()
            if full_vision_positions.numel() != vision_embeddings.shape[0]:
                raise ValueError(
                    f"Qwen3-VL token/features mismatch: {full_vision_positions.numel()} tokens, "
                    f"{vision_embeddings.shape[0]} features"
                )

            feature_indices = torch.full(
                (full_input_ids.shape[1],), -1, dtype=torch.long, device=input_ids.device
            )
            feature_indices[full_vision_positions] = torch.arange(
                vision_embeddings.shape[0], device=input_ids.device
            )
            local_feature_indices = feature_indices[local_indices]
            local_vision_mask = local_feature_indices >= 0
            if not torch.equal(local_vision_mask, input_ids[0] == token_id):
                raise ValueError("Qwen3-VL CP token layout does not match its full packed sequence")
            embeddings_bsh[0, local_vision_mask] = vision_embeddings[local_feature_indices[local_vision_mask]]

            ds_features = getattr(vision_output, "deepstack_features", None)
            if ds_features:
                if cp_group is not None and cp_group.size() > 1:
                    raise ValueError("Qwen3-VL deepstack requires context-parallel-size 1")
                if self.config.sequence_parallel:
                    raise ValueError("Qwen3-VL deepstack requires --no sequence-parallel (use TP=1)")
                order = local_feature_indices[local_vision_mask]
                deepstack_embeds = [f[order] for f in ds_features]
                deepstack_mask = local_vision_mask

        self._deepstack_embeds = deepstack_embeds
        self._deepstack_mask = deepstack_mask

        embeddings = embeddings_bsh.transpose(0, 1).contiguous()
        if self.config.sequence_parallel:
            embeddings = tensor_parallel.scatter_to_sequence_parallel_region(embeddings).contiguous()
        return embeddings

    # ---------------- forward ---------------- #

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        loss_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if packed_seq_params is None:
            raise ValueError("Qwen3-VL native training currently requires packed sequences")

        cp_group = mpu.get_context_parallel_group()
        full_input_ids = gather_packed_input_ids(input_ids, packed_seq_params.cu_seqlens_q, cp_group)

        decoder_input = None
        self._deepstack_embeds = None
        self._deepstack_mask = None
        if self.pre_process:
            decoder_input = self._inject_vision_embeddings(
                input_ids,
                full_input_ids,
                packed_seq_params.cu_seqlens_q,
                cp_group,
                pixel_values,
                pixel_values_videos,
                image_grid_thw,
                video_grid_thw,
            )

        if position_ids is None:
            position_ids = build_packed_mrope_position_ids(
                full_input_ids,
                packed_seq_params.cu_seqlens_q,
                image_grid_thw,
                video_grid_thw,
                image_token_id=self.image_token_id,
                video_token_id=self.video_token_id,
                vision_start_token_id=self.vision_start_token_id,
                spatial_merge_size=self.spatial_merge_size,
            )

        try:
            return self.language_model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                decoder_input=decoder_input,
                labels=labels,
                packed_seq_params=packed_seq_params,
                loss_mask=loss_mask,
                **kwargs,
            )
        finally:
            self._deepstack_embeds = None
            self._deepstack_mask = None


def get_qwen3_vl_model_provider(args, config, vp_stage):
    """--spec entry point: return a model provider for Qwen3-VL dense models."""
    register()

    hf_config = AutoConfig.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    if getattr(hf_config, "model_type", None) != "qwen3_vl":
        raise ValueError(f"{args.hf_checkpoint} is not a Qwen3-VL checkpoint")

    language_layer_spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=args.num_experts,
        moe_grouped_gemm=args.moe_grouped_gemm,
        qk_layernorm=args.qk_layernorm,
        multi_latent_attention=args.multi_latent_attention,
        moe_use_legacy_grouped_gemm=args.moe_use_legacy_grouped_gemm,
    )

    def model_provider(
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: int | None = None,
    ) -> Qwen3VLModel:
        return Qwen3VLModel(
            config,
            language_layer_spec,
            hf_config,
            args,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
        )

    return model_provider


register_on_import = register  # explicit alias; importing this module is side-effect free otherwise
