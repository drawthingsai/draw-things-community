#!/usr/bin/env python3
"""FP32 reference activations for Qwen4-35B-A3B.

Runs transformers' own `Qwen4MoeForCausalLM` (qwen4_moe on transformers main, commit cff9901bbfb5)
on a prefix of the decoder layers, in FP32, on the BF16 release. Writes `tokens.json`,
`layer_<i>.f32` ([T, hc_count * hidden], the four hyper-connection streams after each layer) and
`logits.f32` ([T, vocab]: the final hyper-connection mixer and lm_head applied after the last
converted layer, as the truncated model does). With `--capture-indices`, each Qwen Sparse
Attention layer also writes `indices_<i>.i32` ([T, budget + compress_ratio - 1]: the token rows
its indexer selects, -1 where none).

The 20B-parameter n-gram table stays BF16 (its 128 checkpoint shards concatenate in index order,
as transformers' `Concatenate` does); looked-up rows convert to FP32, which is exact. Everything
else loads as FP32.

`--emulate-q8` rounds each routed expert matrix as s4nnc's rowwise Q8_0 (i8x without an imatrix)
does, so a store converted with `--expert-codec i8x` compares without its quantization error.

Tokens come from `--tokens` (a JSON list of ids), or `--prompt` / `--prompt-file` encoded with the
compatibility tokenizer (`tokenizer-compat/tokenizer.json`, plain text, no special tokens).

With `--image`, the prompt is a user message rendered with the chat template, the image first (as
the template places image content): the image processor's pixel values (`pixel_values.f32`,
[patches, 1536]; Qwen2VLImageProcessorPil, as torchvision is not installed), the FP32 vision
tower's rows (`vision.f32`, [rows, 2048]), and the decoded image before resizing (`image_rgb.f32`,
[height, width, 3] in [-1, 1]). `tokens.json` then holds the ids with the placeholder expanded to
the image's rows, the image's size, grid and rows, and transformers' 3-D M-RoPE positions
(`get_rope_index`); the text model runs on the embeddings with the image rows scattered in, and
the PLE n-grams read the ids, placeholders included, as Qwen4MoeModel does. `--vision-only` stops
after the vision tower.

Requires torch, safetensors, tokenizers and transformers with qwen4_moe.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn


class Checkpoint:
    def __init__(self, directory: Path):
        self.directory = directory
        self.weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def tensor(self, name: str) -> torch.Tensor:
        filename = self.weight_map[name]
        if filename not in self.files:
            self.files[filename] = safe_open(self.directory / filename, framework="pt")
        return self.files[filename].get_tensor(name)


def quantize_q8(matrix: torch.Tensor) -> torch.Tensor:
    """ccv_nnc_quantize_8i_rowwise in FP32: per row, int8 values in [-127, 127] (lrint) with an FP32
    scale refit by least squares from absmax / 127, keeping the scale of least squared error."""
    v = matrix.double()
    scale = v.abs().amax(1) / 127
    best_scale = torch.zeros_like(scale)
    best_sse = torch.full_like(scale, float("inf"))
    done = ~(scale > 0)
    for _ in range(8):
        stored = scale.float().double()
        done |= ~(stored > 0)
        q = torch.round(v / stored[:, None]).clamp(-127, 127)
        d = v - stored[:, None] * q
        sse = (d * d).sum(1)
        better = ~done & (sse < best_sse)
        best_sse = torch.where(better, sse, best_sse)
        best_scale = torch.where(better, stored, best_scale)
        sum_qx = (q * v).sum(1)
        sum_qq = (q * q).sum(1)
        following = sum_qx / sum_qq
        done |= ~(sum_qq > 0) | ~(sum_qx > 0) | (following.float() == stored.float())
        scale = torch.where(done, scale, following)
    best = best_scale.float()
    q = torch.round(v / best.double()[:, None]).clamp(-127, 127)
    return torch.where(best[:, None] > 0, q.float() * best[:, None], torch.zeros_like(matrix))


class BFloat16Table(nn.Module):
    """The n-gram embedding table kept in BF16; looked-up rows come back as FP32."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.weight).float()


def vision_reference(args, checkpoint, full_config, qwen4):
    """Runs the FP32 vision tower on the image processor's pixel values; writes pixel_values.f32,
    vision.f32 and image_rgb.f32 and returns the image's path, size, grid and rows."""
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig

    preprocessor = json.loads((args.checkpoint / "preprocessor_config.json").read_text())
    processor = Qwen2VLImageProcessorPil(**{key: preprocessor[key] for key in (
        "size", "patch_size", "temporal_patch_size", "merge_size", "image_mean", "image_std")})
    picture = Image.open(args.image).convert("RGB")
    (np.asarray(picture, dtype=np.float32) / 127.5 - 1).tofile(args.output / "image_rgb.f32")
    processed = processor(images=[picture], return_tensors="pt")
    pixel_values = processed["pixel_values"].float()
    grid = processed["image_grid_thw"]
    pixel_values.contiguous().numpy().tofile(args.output / "pixel_values.f32")
    config = Qwen4MoeVisionConfig(**full_config["vision_config"])
    with torch.device("meta"):
        visual = qwen4.Qwen4MoeVisionModel(config)
    state = {}
    for name, value in visual.state_dict().items():
        tensor = checkpoint.tensor("model.visual." + name).float()
        assert tensor.shape == value.shape, (name, tensor.shape, value.shape)
        state[name] = tensor
    visual.load_state_dict(state, strict=True, assign=True)
    # The inverse frequencies are a non-persistent buffer, so build the rotary embedding for real.
    visual.rotary_emb = qwen4.Qwen4MoeVisionRotaryEmbedding(config)
    visual.eval()
    embeddings = visual(pixel_values, grid_thw=grid).pooler_output.float()
    embeddings.contiguous().numpy().tofile(args.output / "vision.f32")
    print(f"image {picture.height}x{picture.width} -> grid {grid[0].tolist()}, {embeddings.shape[0]} rows, "
          f"rms={embeddings.square().mean().sqrt():.4f}")
    record = dict(path=str(args.image), size=[picture.height, picture.width], grid=grid[0].tolist(),
                  rows=embeddings.shape[0])
    (args.output / "vision.json").write_text(json.dumps(record))
    return dict(path=str(args.image), size=[picture.height, picture.width], grid=grid, embeddings=embeddings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="The capital of France is Paris. The capital of Germany is")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--tokens", type=Path, help="JSON list of token ids; overrides --prompt.")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--layers", type=int, default=4, help="Number of prefix decoder layers.")
    parser.add_argument("--emulate-q8", action="store_true")
    parser.add_argument("--capture-indices", action="store_true")
    parser.add_argument("--capture-experts", type=Path,
                        help="Instead of layer streams and logits, write each layer's routed-expert inputs into "
                             "this directory as layer_<i>.npz: x [T, hidden] (the input of the router and the "
                             "experts), indices [T, top_k] and routing [T, top_k] (the weights as applied).")
    parser.add_argument("--logits-only", action="store_true",
                        help="Write tokens.json and logits.f32 without the layer streams (Qwen4Probe then skips "
                             "its layer comparisons).")
    parser.add_argument("--stream-layers", action="store_true",
                        help="Load each decoder layer's weights just before it runs and free them after, "
                             "so the whole model (about 180 GB in FP32 with the n-gram table) never sits in "
                             "memory at once.")
    parser.add_argument("--image", type=Path, help="An image before the message text (see above).")
    parser.add_argument("--reasoning-effort", default="high", help="With --image, as the template writes it.")
    parser.add_argument("--vision-only", action="store_true", help="With --image, only the vision tower.")
    parser.add_argument("--append-tokens", type=Path,
                        help="With --image, a JSON list of ids after the rendered prompt (a response to teacher force).")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)

    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    checkpoint = Checkpoint(args.checkpoint)
    full_config = json.loads((args.checkpoint / "config.json").read_text())
    image = None
    if args.image:
        image = vision_reference(args, checkpoint, full_config, qwen4)
        if args.vision_only:
            return
        from tokenizers import Tokenizer

        message = args.prompt_file.read_text() if args.prompt_file else args.prompt
        prompt = (f"<|im_start|>system\nReasoning effort is set to {args.reasoning_effort}.<|im_end|>\n"
                  f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{message}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>" + ("</think>" if args.reasoning_effort == "off" else ""))
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer-compat" / "tokenizer.json"))
        tokens = []
        for token in tokenizer.encode(prompt, add_special_tokens=False).ids:
            if token == full_config["image_token_id"]:
                image["rows"] = [len(tokens), len(tokens) + image["embeddings"].shape[0]]
                tokens += [token] * image["embeddings"].shape[0]
            else:
                tokens.append(token)
        assert "rows" in image, "the template's image placeholder"
        if args.append_tokens:
            tokens += json.loads(args.append_tokens.read_text())
    elif args.tokens:
        tokens = json.loads(args.tokens.read_text())
        prompt = None
    else:
        from tokenizers import Tokenizer

        prompt = args.prompt_file.read_text() if args.prompt_file else args.prompt
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer-compat" / "tokenizer.json"))
        tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
    if args.max_tokens:
        assert image is None, "--max-tokens with --image"
        tokens = tokens[: args.max_tokens]
    record = {"prompt": prompt, "tokens": tokens}
    position_ids = None
    if image is not None:
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

        # Qwen4MoeModel's own 3-D positions; its weights stay on the meta device.
        with torch.device("meta"):
            multimodal = qwen4.Qwen4MoeModel(Qwen4MoeConfig(**full_config))
        ids = torch.tensor([tokens])
        position_ids, delta = multimodal.get_rope_index(
            ids, mm_token_type_ids=(ids == full_config["image_token_id"]).int(),
            image_grid_thw=image["grid"])
        record.update(image={key: value for key, value in image.items() if key in ("path", "size", "rows")},
                      grid=image["grid"][0].tolist(), positions=position_ids[:, 0].tolist(),
                      rope_delta=int(delta))
    (args.output / "tokens.json").write_text(json.dumps(record))

    text = dict(full_config["text_config"])
    text["num_hidden_layers"] = args.layers
    text["layer_types"] = text["layer_types"][: args.layers]
    text["ple_layer_ids"] = [i for i in text["ple_layer_ids"] if i <= args.layers]
    config = Qwen4MoeTextConfig(**{key: value for key, value in text.items() if key != "model_type"})
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = qwen4.Qwen4MoeForCausalLM(config)

    def load(module, prefix=""):
        """Loads the module's parameters and buffers from the release, where model.X is
        model.language_model.X. The top level leaves the decoder layers to load_layer."""
        state = {}
        for name, value in list(module.state_dict().items()):
            full = prefix + name
            if full.endswith("ple_embedding.ngram_embedding.weight"):
                continue
            if not prefix and full.startswith("model.layers."):
                continue
            source = "lm_head.weight" if full == "lm_head.weight" else "model.language_model." + full[len("model."):]
            tensor = checkpoint.tensor(source)
            assert tensor.shape == value.shape, (full, tensor.shape, value.shape)
            if tensor.is_floating_point():
                tensor = tensor.float()
                if args.emulate_q8 and ".mlp.experts." in full:
                    tensor = torch.stack([quantize_q8(matrix) for matrix in tensor])
            state[name] = tensor
        module.load_state_dict(state, strict=False, assign=True)

    def load_table(index, layer):
        embedding = layer.ple.ple_embedding
        prefix = f"model.language_model.layers.{index}.ple.ple_embedding.ngram_embedding"
        shards = sorted(
            (name for name in checkpoint.weight_map if name.startswith(prefix + ".shard_")),
            key=lambda name: int(name[len(prefix + ".shard_"):].split(".")[0]))
        assert len(shards) == config.split_ngram_parts, len(shards)
        rows, dim = embedding.ngram_embedding.weight.shape
        table = torch.empty(rows, dim, dtype=torch.bfloat16)
        start = 0
        for name in shards:
            shard = checkpoint.tensor(name)
            table[start:start + shard.shape[0]] = shard
            start += shard.shape[0]
        assert start == rows, (start, rows)
        embedding.ngram_embedding = BFloat16Table(table)
        # The stored hashing constants match the ones the module derives from the config.
        assert torch.equal(embedding.layer_multipliers, qwen4._build_layer_multipliers(
            embedding.unigram_vocab_size, embedding.ngram_size, embedding.ple_layer_index, embedding.seed))
        assert embedding.ngram_heads_vocab_sizes.tolist() == embedding.head_vocab_sizes
        assert embedding.ngram_heads_offsets.tolist() == embedding.head_offsets

    def load_layer(index, layer):
        load(layer, f"model.layers.{index}.")
        if layer.ple is not None:
            load_table(index, layer)
        for name, tensor in list(layer.named_parameters()) + list(layer.named_buffers()):
            if tensor.is_meta:
                raise RuntimeError(f"unloaded tensor model.layers.{index}.{name}")

    load(model)
    # The inverse frequencies are a non-persistent buffer, so build the rotary embedding for real.
    model.model.rotary_emb = qwen4.Qwen4MoeTextRotaryEmbedding(config)
    def unload(module, inputs, output):
        # Moving the layer to meta frees its weights; returning None keeps its output.
        module.to("meta")

    for index, layer in enumerate(model.model.layers):
        if args.stream_layers:
            layer.register_forward_pre_hook(lambda module, inputs, index=index: load_layer(index, module))
            layer.register_forward_hook(unload)
        else:
            load_layer(index, layer)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta and not (args.stream_layers and name.startswith("model.layers.")):
            raise RuntimeError(f"unloaded tensor {name}")
    model.eval()

    if args.capture_experts:
        args.capture_experts.mkdir(parents=True, exist_ok=True)

        def capture(module, inputs, index):
            x, indices, routing = inputs
            np.savez(args.capture_experts / f"layer_{index}.npz", x=x.float().numpy(),
                     indices=indices.to(torch.int32).numpy(), routing=routing.float().numpy())

        for index, layer in enumerate(model.model.layers):
            layer.mlp.experts.register_forward_pre_hook(
                lambda module, inputs, index=index: capture(module, inputs, index))
        model.model(input_ids=torch.tensor([tokens]), use_cache=False)
        print(f"{len(tokens)} tokens, captured {args.layers} layers")
        return

    outputs = {}
    hooks = []
    for index, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(
            lambda module, inputs, output, index=index: outputs.__setitem__(index, output[0].float())))
        if args.capture_indices and layer.layer_type != "linear_attention":
            hooks.append(layer.self_attn.indexer.register_forward_hook(
                lambda module, inputs, output, index=index: outputs.__setitem__(f"indices_{index}", output[0])))
    input_ids = torch.tensor([tokens])
    if image is None:
        logits = model(input_ids=input_ids, use_cache=False).logits[0].float()
    else:
        embeddings = model.model.embed_tokens(input_ids).float()
        embeddings[0, image["rows"][0]:image["rows"][1]] = image["embeddings"]
        logits = model(inputs_embeds=embeddings, position_ids=position_ids, ple_input_ids=input_ids,
                       use_cache=False).logits[0].float()
    for index in range(args.layers):
        value = outputs[index]
        if not args.logits_only:
            value.contiguous().numpy().tofile(args.output / f"layer_{index}.f32")
        print(f"layer {index}: rms={value.square().mean().sqrt():.4f} max={value.abs().max():.2f}")
        if f"indices_{index}" in outputs:
            outputs[f"indices_{index}"].to(torch.int32).contiguous().numpy().tofile(
                args.output / f"indices_{index}.i32")
    logits.contiguous().numpy().tofile(args.output / "logits.f32")
    top = logits.argmax(-1).tolist()
    print(f"{len(tokens)} tokens, logits {tuple(logits.shape)}, last top-1 {top[-1]}")


if __name__ == "__main__":
    main()
