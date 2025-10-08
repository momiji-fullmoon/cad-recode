import json
import os
from typing import Any, Optional

import torch
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

class FourierPointEncoder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        frequencies = 2.0 ** torch.arange(8, dtype=torch.float32)
        self.register_buffer('frequencies', frequencies, persistent=False)
        self.projection = nn.Linear(51, hidden_size)

    def forward(self, points):
        x = points
        x = (x.unsqueeze(-1) * self.frequencies).view(*x.shape[:-1], -1)
        x = torch.cat((points, x.sin(), x.cos()), dim=-1)
        x = self.projection(x)
        return x

def _past_is_empty(past_key_values: Optional[Any]) -> bool:
    if past_key_values is None:
        return True
    if hasattr(past_key_values, 'get_seq_length'):
        return past_key_values.get_seq_length() == 0
    if isinstance(past_key_values, tuple):
        return len(past_key_values) == 0
    return False


def _embedding_dimension(model: AutoModelForCausalLM) -> int:
    embeddings = model.get_input_embeddings()
    if hasattr(embeddings, 'embedding_dim'):
        return embeddings.embedding_dim
    return embeddings.weight.shape[1]


class CADRecode(nn.Module):
    def __init__(self, base_model, base_model_name: Optional[str] = None):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.base_model_name = base_model_name or getattr(self.config, '_name_or_path', None)
        if self.base_model_name is not None:
            setattr(self.config, 'cad_recode_base_model', self.base_model_name)

        hidden_size = _embedding_dimension(base_model)
        torch.set_default_dtype(torch.float32)
        self.point_encoder = FourierPointEncoder(hidden_size)
        torch.set_default_dtype(torch.bfloat16)

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, torch_dtype=None, device_map=None, **kwargs):
        config_path = os.path.join(model_name_or_path, 'cad_recode_config.json')
        if os.path.isdir(model_name_or_path) and os.path.exists(config_path):
            with open(config_path) as f:
                meta = json.load(f)
            base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch_dtype, device_map=device_map, **kwargs)
            model = cls(base_model, base_model_name=meta.get('base_model_name'))
            point_weights = os.path.join(model_name_or_path, 'point_encoder.bin')
            if os.path.exists(point_weights):
                state = torch.load(point_weights, map_location='cpu')
                model.point_encoder.load_state_dict(state)
            return model

        base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch_dtype, device_map=device_map, **kwargs)
        model = cls(base_model)
        config_name = getattr(model.config, 'cad_recode_base_model', None)
        if config_name and model.base_model_name is None:
            model.base_model_name = config_name
        return model

    def save_pretrained(self, save_directory: str):
        os.makedirs(save_directory, exist_ok=True)
        self.base_model.save_pretrained(save_directory)
        torch.save(self.point_encoder.state_dict(), os.path.join(save_directory, 'point_encoder.bin'))
        config_path = os.path.join(save_directory, 'cad_recode_config.json')
        with open(config_path, 'w') as f:
            json.dump({'base_model_name': self.base_model_name}, f)

    def resize_token_embeddings(self, *args, **kwargs):
        return self.base_model.resize_token_embeddings(*args, **kwargs)

    def get_input_embeddings(self):
        return self.base_model.get_input_embeddings()

    def set_input_embeddings(self, embeddings):
        return self.base_model.set_input_embeddings(embeddings)

    def gradient_checkpointing_enable(self, *args, **kwargs):
        return self.base_model.gradient_checkpointing_enable(*args, **kwargs)

    def forward(self,
                input_ids=None,
                attention_mask=None,
                point_cloud=None,
                position_ids=None,
                past_key_values=None,
                inputs_embeds=None,
                labels=None,
                use_cache=None,
                output_attentions=None,
                output_hidden_states=None,
                return_dict=None,
                **model_kwargs):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if _past_is_empty(past_key_values):
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            if point_cloud is not None:
                mask = attention_mask == -1
                if mask.any():
                    point_embeds = self.point_encoder(point_cloud).to(inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.clone()
                    inputs_embeds[mask] = point_embeds.reshape(-1, point_embeds.shape[-1])
                    attention_mask = attention_mask.masked_fill(mask, 1)
            input_ids = None
            position_ids = None

        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **model_kwargs)

        if not return_dict:
            return outputs

        return CausalLMOutputWithPast(
            loss=outputs.loss,
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        kwargs = dict(kwargs)
        point_cloud = kwargs.pop('point_cloud', None)
        if hasattr(self.base_model, 'prepare_inputs_for_generation'):
            model_inputs = self.base_model.prepare_inputs_for_generation(*args, **kwargs)
        else:
            model_inputs = kwargs
            if args:
                model_inputs['input_ids'] = args[0]
        if point_cloud is not None:
            model_inputs['point_cloud'] = point_cloud
        return model_inputs
