"""Fast-AR-only LoRA adapter for Fish Audio S2-Pro.

This file is copied over the upstream Fish-Speech LoRA module during
speaker-specific fine-tuning. It implements the project-specific Fast-AR-only
LoRA strategy based on Enucatl's public Fish-Speech report: only the fast AR
acoustic-codec decoder components are adapted, while the slow AR
text-to-semantic layers remain frozen. See ``docs/model_sources_and_citations.md``
for source provenance.
"""

from dataclasses import dataclass

import loralib as lora


@dataclass
class LoraConfig:
    """Minimal LoRA hyperparameter container expected by Fish-Speech."""

    r: int
    lora_alpha: float
    lora_dropout: float = 0.0


def setup_lora(model, lora_config):
    """Attach LoRA modules to Fish S2-Pro fast AR layers only."""
    # Modify the loaded Fish S2-Pro model in place so only fast AR acoustic
    # modules receive trainable LoRA parameters.
    # Fish S2-Pro exposes slow AR semantic modules and fast AR acoustic modules.
    # The final study condition adapts only the fast AR side, so this list
    # deliberately avoids model.embeddings, codebook_embeddings, and model.layers.
    linears = []

    if hasattr(model, "fast_layers"):
        # Replace the fast AR input embedding with a LoRA embedding while keeping
        # the pretrained base embedding weights.
        old_weight = model.fast_embeddings.weight.data.clone()
        model.fast_embeddings = lora.Embedding(
            num_embeddings=model.fast_embeddings.num_embeddings,
            embedding_dim=model.fast_embeddings.embedding_dim,
            padding_idx=model.fast_embeddings.padding_idx,
            r=lora_config.r,
            lora_alpha=lora_config.lora_alpha,
        )
        model.fast_embeddings.weight.data.copy_(old_weight)

        # The fast AR output projection and each fast AR transformer block get
        # LoRA adapters. These are the only trainable modules after
        # mark_only_lora_as_trainable is called.
        linears.append((model, "fast_output"))
        for layer in model.fast_layers:
            linears.extend([(layer.attention, "wqkv"), (layer.attention, "wo")])
            linears.extend(
                [
                    (layer.feed_forward, "w1"),
                    (layer.feed_forward, "w2"),
                    (layer.feed_forward, "w3"),
                ]
            )

    for module, layer_name in linears:
        # Preserve the pretrained dense layer and insert a loralib wrapper with
        # the selected rank, alpha, and dropout.
        old_linear = getattr(module, layer_name)
        old_weight = old_linear.weight.data.clone()
        old_bias = old_linear.bias.data.clone() if old_linear.bias is not None else None
        new_linear = lora.Linear(
            in_features=old_linear.in_features,
            out_features=old_linear.out_features,
            bias=old_linear.bias is not None,
            r=lora_config.r,
            lora_alpha=lora_config.lora_alpha,
            lora_dropout=lora_config.lora_dropout,
        )
        new_linear.weight.data.copy_(old_weight)
        if old_bias is not None:
            new_linear.bias.data.copy_(old_bias)
        setattr(module, layer_name, new_linear)

    # Freeze every non-LoRA parameter, including the slow AR semantic backbone.
    lora.mark_only_lora_as_trainable(model, bias="none")


def get_merged_state_dict(model):
    """Merge LoRA deltas into base weights and remove LoRA-only tensors."""
    # Convert a LoRA-adapted model back into ordinary weights so inference can use
    # a standalone merged checkpoint directory.
    import loralib as lora_lib

    model.eval()
    for module in model.modules():
        if isinstance(module, lora_lib.Linear) and module.r > 0 and not module.merged:
            # Linear LoRA delta has shape out_features x in_features.
            module.weight.data += (module.lora_B @ module.lora_A) * module.scaling
            module.merged = True
        elif isinstance(module, lora_lib.Embedding) and module.r > 0 and not module.merged:
            # Embedding LoRA delta has shape num_embeddings x embedding_dim.
            module.weight.data += (
                module.lora_A.transpose(0, 1) @ module.lora_B.transpose(0, 1)
            ) * module.scaling
            module.merged = True

    state_dict = model.state_dict()
    for name in list(state_dict.keys()):
        if "lora" in name:
            state_dict.pop(name)
    return state_dict
