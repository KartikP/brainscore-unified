"""Pinned Qwen3-VL inference with complete history and JSON-constrained output."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re

from brainscore.harnesses.eml import ProtocolError
from brainscore.model_helpers.eml_subject import EMLSubject


MODEL_ID = 'Qwen/Qwen3-VL-8B-Instruct'
REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'


@dataclass(frozen=True)
class InferenceConfig:
    revision: str = REVISION
    max_new_tokens: int = 512
    max_context_tokens: int = 65536
    image_max_pixels: int = 512 * 512
    video_max_pixels: int = 256 * 256
    video_min_pixels: int = 4 * 32 * 32
    video_fps: float = 8.0
    dtype: str = 'bfloat16'
    decoding: str = 'greedy-typed-json-grammar'


# Whitespace between JSON tokens is bounded. An unbounded run can consume the
# whole output budget before the answer terminates, which would discard an
# otherwise valid condition; the bound constrains layout only, never a value.
MAX_SPACE_RUN = 8


def response_regex(schema: dict) -> str:
    """Compile the finite Mental Jenga response schema into a JSON grammar.

    LMFE 0.11.3's JsonSchemaParser prematurely closes arrays of numeric enums.
    RegexParser preserves binary values and exact lengths. Object keys use their
    displayed order. Index/label pairs are emitted as consistent alternatives, so
    a formatting slip cannot invalidate a condition; which pair is correct is
    still never revealed. Unsupported open-ended schemas fail explicitly instead
    of weakening bounds.
    """
    space = r'[ \t\n\r]{0,%d}' % MAX_SPACE_RUN
    literal = lambda value: re.escape(json.dumps(value, ensure_ascii=False))
    def compile_spec(spec):
        if 'anyOf' in spec:
            return '(' + '|'.join(compile_spec(s) for s in spec['anyOf']) + ')'
        if 'enum' in spec:
            return '(' + '|'.join(literal(v) for v in spec['enum']) + ')'
        kind = spec['type']
        if kind == 'null':
            return 'null'
        if kind == 'integer':
            low, high = spec['minimum'], spec['maximum']
            if high - low > 10000:
                raise ProtocolError('Typed grammar integer range is too large')
            return '(' + '|'.join(str(i) for i in range(low, high + 1)) + ')'
        if kind == 'object':
            labels = _paired_labels(spec)
            if labels:
                return '(' + '|'.join(compile_object(spec, pair) for pair in labels) + ')'
            return compile_object(spec, None)
        if kind == 'array' and spec['minItems'] == spec['maxItems']:
            count = spec['minItems']
            item = compile_spec(spec['items'])
            body = item + '(' + space + ',' + space + item + '){' + str(count - 1) + '}' if count else ''
            return r'\[' + space + body + space + r'\]'
        raise ProtocolError(f'Qwen Mental Jenga grammar cannot express schema type {kind}')
    def compile_object(spec, pair):
        fields = []
        for key, value in spec['properties'].items():
            rendered = (literal(pair[key]) if pair is not None and key in pair
                        else compile_spec(value))
            fields.append(literal(key) + space + ':' + space + rendered)
        return r'\{' + space + (space + ',' + space).join(fields) + space + r'\}'
    return space + compile_spec(schema) + space


def _paired_labels(spec: dict) -> list[dict]:
    """Enumerate the consistent (index, label) pairs of an EML choice object.

    ``decode_response`` rejects a choice whose index and text disagree, which
    would cost the whole condition its score. The options are finite and their
    order is already displayed, so the grammar can rule the disagreement out
    without saying which option is correct.
    """
    properties = spec.get('properties', {})
    index, label = properties.get('idx'), properties.get('option_text')
    if not index or not label or 'enum' not in label:
        return []
    options = label['enum']
    if index.get('type') != 'integer' or index.get('minimum') != 0 or \
            index.get('maximum') != len(options) - 1:
        return []
    return [{'idx': i, 'option_text': option} for i, option in enumerate(options)]


def prepare_inputs(messages: list[dict], processor, vision_loader, config: InferenceConfig):
    """Use Qwen's documented video metadata path; no implicit history truncation."""
    messages = deepcopy(messages)
    for message in messages:
        for part in message['content']:
            if part['type'] == 'image':
                part['max_pixels'] = config.image_max_pixels
            elif part['type'] == 'video':
                part.update({'fps': config.video_fps, 'min_frames': 2,
                             'max_frames': 1000000,
                             'min_pixels': config.video_min_pixels,
                             'max_pixels': config.video_max_pixels,
                             'total_pixels': 1000000 * config.video_max_pixels})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos, kwargs = vision_loader(messages, image_patch_size=16,
                                           return_video_kwargs=True, return_video_metadata=True)
    metadata = None
    if videos is not None:
        videos, metadata = map(list, zip(*videos))
    inputs = processor(text=[text], images=images, videos=videos, video_metadata=metadata,
                       return_tensors='pt', do_resize=False, **kwargs)
    tokens = inputs['input_ids'].shape[-1]
    if tokens + config.max_new_tokens > config.max_context_tokens:
        raise ProtocolError(f'Context requires {tokens} input tokens plus '
                            f'{config.max_new_tokens} output tokens; limit is '
                            f'{config.max_context_tokens}. No history was truncated.')
    return inputs


def get_model(*, config: InferenceConfig | None = None,
              cache_dir: Path | None = None, on_response=None) -> EMLSubject:
    from brainscore.models._downloads import hf_preflight
    config = config or InferenceConfig()
    if config.dtype != 'bfloat16' or config.decoding != 'greedy-typed-json-grammar':
        raise ValueError('This registration is the BF16 greedy constrained variant')
    if config.video_fps <= 0 or config.max_new_tokens < 1 or config.max_context_tokens < 1:
        raise ValueError('Invalid inference configuration')
    if not 4096 <= config.video_min_pixels <= config.video_max_pixels or config.image_max_pixels < 4096:
        raise ValueError('Invalid visual pixel limits')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Run the full Qwen EML model on an AWS CUDA GPU; use eml-random locally')
    # Preflight runs before loading weights. A pinned snapshot is resolved even
    # when another revision of this model is already cached.
    download = hf_preflight('qwen3-vl-8b-instruct-eml', MODEL_ID, 17, revision=config.revision)
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download(MODEL_ID, revision=config.revision,
                                 allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'],
                                 **download)
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    from qwen_vl_utils.vision_process import get_video_reader_backend
    from lmformatenforcer import RegexParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, device_map='auto',
        attn_implementation='sdpa', local_files_only=True).eval()

    # Scanning the whole vocabulary costs seconds and does not depend on the
    # question, so it is done once rather than once per presented trial.
    tokenizer_data = build_token_enforcer_tokenizer_data(processor.tokenizer)

    def generate(messages, schema):
        torch.cuda.reset_peak_memory_stats()
        inputs = prepare_inputs(messages, processor, process_vision_info, config).to(model.device)
        prefix = build_transformers_prefix_allowed_tokens_fn(
            tokenizer_data, RegexParser(response_regex(schema)))
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=config.max_new_tokens,
                                    do_sample=False, prefix_allowed_tokens_fn=prefix)
        subject.inference_metadata = {
            'input_tokens': int(inputs['input_ids'].shape[-1]),
            'output_tokens': int(output.shape[-1] - inputs['input_ids'].shape[-1]),
            'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
            # Allocated bytes are roughly half of what the card actually holds,
            # so sizing a GPU from them alone picks one that is too small.
            'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved(),
        }
        return processor.tokenizer.decode(output[0, inputs['input_ids'].shape[-1]:],
                                           skip_special_tokens=True)

    # qwen-vl-utils picks a video decoder from whatever is installed and can
    # fall back silently. Different decoders sample different frames, so the
    # resolved backend belongs in the run identity rather than in a log line.
    configuration = {**asdict(config), 'model_id': MODEL_ID, 'torch': torch.__version__,
                     'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
                     'video_reader_backend': get_video_reader_backend()}
    from importlib.metadata import version
    for dependency in ('transformers', 'qwen-vl-utils', 'lm-format-enforcer'):
        configuration[dependency] = version(dependency)
    configured_cache = os.environ.get('BRAINSCORE_EML_CACHE')
    subject = EMLSubject('qwen3-vl-8b-instruct-eml', generate,
                      configuration=configuration,
                      cache_dir=cache_dir or (Path(configured_cache) if configured_cache else None),
                      on_response=on_response)
    subject.response_types = frozenset({'multi-select', 'multi-choice', 'single-slider'})
    return subject
