from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from string import Template
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class PromptSpec:
    schema_version: str
    system: str
    user_template: str


def _sha256(text: str) -> str:  
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _default_prompt() -> PromptSpec:
    schema_version = "hoar_scanrefer_v2"
    system = (
        "You extract structured facts from indoor 3D scene descriptions. "
        "Return exactly one complete valid JSON object and nothing else. "
        "Do not write markdown, comments, placeholders, ellipses, or another chat turn."
    )
    user_template = (
        "Target object name: $target_object_name\n"
        "Description: $description\n"
        "\n"
        "Extract global scene type if mentioned, object noun phrases with attributes, "
        "and spatial relations.\n"
        "\n"
        "Example output:\n"
        "{\n"
        '  "global": null,\n'
        '  "objects": [\n'
        '    {"id": "t0", "phrase": "dark brown wooden chair", "attrs": ["dark", "brown", "wooden"]},\n'
        '    {"id": "t1", "phrase": "kitchen table", "attrs": []}\n'
        "  ],\n"
        '  "relations": [\n'
        '    {"subj": "t0", "rel": "on", "obj": "t1"}\n'
        "  ]\n"
        "}\n"
        "\n"
        "Rules:\n"
        "- Output JSON only. Start with { and end with }.\n"
        "- Do not continue the conversation or write user/assistant turns.\n"
        "- Do not output placeholders, ellipses, schema text, or code fences.\n"
        "- Use complete noun phrases, not single adjectives.\n"
        "- Each object id must be unique and use t0, t1, t2 order.\n"
        "- attrs must always be a list of strings. Use [] when none are mentioned.\n"
        "- relations must always be a list. Use [] when none are mentioned.\n"
        "- Relations must reference existing object ids.\n"
        "- Relation labels must be one of: near, left_of, right_of, front_of, behind, above, below, inside, on, overlapping, supporting.\n"
        "- If no global scene type is mentioned, set global to null.\n"
        "- If uncertain, omit the relation rather than hallucinating.\n"
    )
    return PromptSpec(schema_version=schema_version, system=system, user_template=user_template)


def _minimal_object_fallback_prompt() -> PromptSpec:
    schema_version = "hoar_scanrefer_v2_minimal_object"
    system = (
        "Return exactly one minimal JSON object. No markdown, no explanation, "
        "no relation list, no extra text."
    )
    user_template = (
        "Description: $description\n"
        "Target object: $target_object_name\n"
        "Return only this shape with the best target object phrase you can extract:\n"
        "{\"global\": null, \"objects\": [{\"id\": \"t0\", \"phrase\": \"target object\", \"attrs\": []}], \"relations\": []}\n"
        "Start with { and end with }."
    )
    return PromptSpec(schema_version=schema_version, system=system, user_template=user_template)


def _fallback_prompt() -> PromptSpec:
    schema_version = "hoar_scanrefer_v2_fallback"
    system = (
        "Return compact JSON only. No markdown, no explanation, no placeholders, "
        "no ellipses, no user or assistant turns."
    )
    user_template = (
        "Description: $description\n"
        "Target object: $target_object_name\n"
        "Return one compact JSON object with keys global, objects, relations.\n"
        "Use exactly this shape with real values from the description:\n"
        "{\"global\": null, \"objects\": [{\"id\": \"t0\", \"phrase\": \"object phrase\", \"attrs\": []}], \"relations\": []}\n"
        "Rules: attrs is always a list of strings. relations is always a list. "
        "Allowed rel values are near, left_of, right_of, front_of, behind, above, below, inside, on, overlapping, supporting. "
        "Every relation subj and obj must reference existing object ids. "
        "Start with { and end with }."
    )
    return PromptSpec(schema_version=schema_version, system=system, user_template=user_template)


def _focal_object_prompt() -> PromptSpec:
    schema_version = "r3bridge_focal_object_v1"
    system = (
        "Extract one focal physical object phrase from an indoor scene description. "
        "Return exactly one complete JSON object and nothing else."
    )
    user_template = (
        "Description: $description\n\n"
        "Choose the single most retrieval-discriminative concrete object mentioned in "
        "the description. Copy its shortest complete noun phrase exactly as a contiguous "
        "span from the description, preserving useful color, material, size, or shape "
        "attributes. Do not paraphrase and do not return a room or abstract relation.\n"
        "Return only:\n"
        '{"global": null, "objects": [{"id": "t0", "phrase": "exact phrase", "attrs": []}], "relations": []}'
    )
    return PromptSpec(schema_version=schema_version, system=system, user_template=user_template)


def _focal_object_fallback_prompt() -> PromptSpec:
    schema_version = "r3bridge_focal_object_v1_retry"
    system = "Return one compact JSON object only. Do not explain or paraphrase."
    user_template = (
        "Description: $description\n"
        "Copy one concrete object noun phrase exactly from the description. "
        "Return exactly one object and no relations:\n"
        '{"global": null, "objects": [{"id": "t0", "phrase": "exact phrase from description", "attrs": []}], "relations": []}'
    )
    return PromptSpec(schema_version=schema_version, system=system, user_template=user_template)


def _extract_first_json_object(text: str) -> Optional[str]:
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if escape:
                escape = False
                continue
            if c == "\\":
                escape = True
                continue
            if c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _clean_recovered_phrase(text: str) -> str:
    phrase = str(text or "").strip()
    phrase = re.split(r"<\|im_start\|>|<\|im_end\|>|\buser\b|\bassistant\b|\bcontinue\b", phrase, maxsplit=1, flags=re.IGNORECASE)[0]
    phrase = phrase.strip(" \t\n\r\"'`{}[],:")
    phrase = re.sub(r"\s+", " ", phrase).strip()
    phrase = re.sub(r"\b(and|with|of|the|a|an|to|in|on)$", "", phrase, flags=re.IGNORECASE).strip()
    return phrase


def _minimal_object_parse(phrase: str) -> Dict[str, Any]:
    return {
        "global": None,
        "objects": [{"id": "t0", "phrase": phrase, "attrs": []}],
        "relations": [],
    }


def _recover_minimal_object_from_prefix(
    raw_output: Optional[str], target_object_name: str
) -> Optional[Dict[str, Any]]:
    fallback = _clean_recovered_phrase(target_object_name)
    if not fallback:
        return None

    phrase = ""
    raw = raw_output or ""
    if "objects" in raw or "phrase" in raw or raw.lstrip().startswith("{"):
        match = re.search(r'"phrase"\s*:\s*"([^"\n\r]*)', raw)
        if match is not None:
            phrase = _clean_recovered_phrase(match.group(1))

    if len(phrase) < 3 or not re.search(r"[A-Za-z]", phrase):
        phrase = fallback
    if phrase.lower() in {"null", "none", "user", "assistant", "continue"}:
        phrase = fallback
    return _minimal_object_parse(phrase)


def _normalize_rel(rel: Optional[str]) -> Optional[str]:
    if rel is None:
        return rel
    r = str(rel).strip().lower()
    r = r.replace("-", "_").replace(" ", "_")
    aliases = {
        "leftof": "left_of",
        "rightof": "right_of",
        "infrontof": "front_of",
        "in_front_of": "front_of",
        "frontof": "front_of",
        "behindof": "behind",
        "beside": "near",
        "next_to": "near",
        "nextto": "near",
        "close_to": "near",
        "close": "near",
        "on_top_of": "on",
        "ontopof": "on",
        "under": "below",
        "belowof": "below",
        "aboveof": "above",
        "insideof": "inside",
        "in": "inside",
        "support": "supporting",
        "supports": "supporting",
        "overlap": "overlapping",
        "overlaps": "overlapping",
    }
    r = aliases.get(r, r)
    allowed = {
        "near",
        "left_of",
        "right_of",
        "front_of",
        "behind",
        "above",
        "below",
        "inside",
        "on",
        "overlapping",
        "supporting",
    }
    return r if r in allowed else None


def _coerce_parsed(obj: Dict[str, Any]) -> Dict[str, Any]:
    global_v = obj.get("global", None)
    if global_v is not None:
        if not isinstance(global_v, str):
            global_v = str(global_v)
        global_v = global_v.strip() or None

    objects = obj.get("objects", [])
    if not isinstance(objects, list):
        objects = []
    new_objects = []
    for it in objects:
        if not isinstance(it, dict):
            continue
        oid = it.get("id", None)
        phrase = it.get("phrase", None)
        attrs = it.get("attrs", [])
        if oid is None or phrase is None:
            continue
        oid = str(oid).strip()
        phrase = str(phrase).strip()
        if not oid or not phrase:
            continue
        if not isinstance(attrs, list):
            attrs = []
        attrs2 = []
        for a in attrs:
            if a is None:
                continue
            s = str(a).strip()
            if s:
                attrs2.append(s)
        new_objects.append({"id": oid, "phrase": phrase, "attrs": attrs2})

    relations = obj.get("relations", [])
    if not isinstance(relations, list):
        relations = []
    new_rel = []
    valid_ids = {o["id"] for o in new_objects}
    for it in relations:
        if not isinstance(it, dict):
            continue
        subj = it.get("subj", it.get("subj_id", None))
        rel = it.get("rel", None)
        ob = it.get("obj", it.get("obj_id", None))
        if subj is None or rel is None or ob is None:
            continue
        subj = str(subj).strip()
        ob = str(ob).strip()
        rel = _normalize_rel(rel)
        if not subj or not ob or not rel:
            continue
        if subj not in valid_ids or ob not in valid_ids:
            continue
        new_rel.append({"subj": subj, "rel": rel, "obj": ob})

    return {"global": global_v, "objects": new_objects, "relations": new_rel}


def _coerce_focal_object(parsed: Dict[str, Any], description: str) -> Dict[str, Any]:
    objects = parsed.get("objects", [])
    if len(objects) != 1:
        raise ValueError("focal object output must contain exactly one object")
    phrase = re.sub(r"\s+", " ", str(objects[0].get("phrase") or "")).strip()
    normalized_description = re.sub(r"\s+", " ", str(description or "")).strip()
    if not phrase or phrase.casefold() not in normalized_description.casefold():
        raise ValueError("focal object phrase is not an exact span of the description")
    return _minimal_object_parse(phrase)


def _load_scanrefer_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"expected a list in {path}")
    return data


def _iter_existing_keys(jsonl_path: str, statuses: Optional[Set[str]] = None) -> Set[str]:
    seen = set()
    if not os.path.exists(jsonl_path):
        return seen
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if statuses is not None and obj.get("status") not in statuses:
                continue
            k = obj.get("key", None)
            if isinstance(k, str) and k:
                seen.add(k)
    return seen


def _looks_like_filesystem_path(path: str) -> bool:
    return (
        os.path.isabs(path)
        or path.startswith((".", "~"))
        or os.path.isdir(os.path.expanduser(path))
    )


def _validate_input_path(path: str) -> str:
    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(
            "[LLM Parse] error: input file does not exist: "
            f"{abs_path}\n"
            "[LLM Parse] hint: check --split default dataset path, or pass --input explicitly."
        )
    return abs_path


def _validate_model_path(model_path: str) -> str:
    if not model_path or not str(model_path).strip():
        raise ValueError("[LLM Parse] error: --model-path must not be empty.")
    model_path = str(model_path).strip()
    if _looks_like_filesystem_path(model_path):
        abs_path = os.path.abspath(os.path.expanduser(model_path))
        if not os.path.isdir(abs_path):
            raise FileNotFoundError(
                "[LLM Parse] error: model path does not exist: "
                f"{abs_path}\n"
                "[LLM Parse] hint: pass an existing local model directory or a Hugging Face model ID."
            )
        config_path = os.path.join(abs_path, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                "[LLM Parse] error: local model directory is incomplete: "
                f"{config_path} is missing.\n"
                "[LLM Parse] hint: finish downloading the model checkpoint before starting M2 parsing."
            )
        return abs_path
    return model_path


def _model_slug(model_path: str, model_name: Optional[str] = None) -> str:
    """Return a stable filename component for a local path or Hugging Face ID."""
    source = str(model_name or model_path).strip().rstrip("/\\")
    basename = re.split(r"[/\\]", source)[-1]
    slug = re.sub(r"[^A-Za-z0-9]+", "_", basename).strip("_").lower()
    if not slug:
        raise ValueError("[LLM Parse] error: could not derive a model name for the output filename.")
    return slug


def _append_path_suffix(path: str, suffix: str) -> str:
    if not suffix:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.{suffix}{ext}"


def _extract_scene_num(scene_id: Any) -> Optional[int]:
    if scene_id is None:
        return None
    match = re.match(r"^scene(\d+)_\d+$", str(scene_id).strip())
    if match is None:
        return None
    return int(match.group(1))


def _validate_scene_and_shard_args(args) -> None:
    if args.scene_num_start is not None and args.scene_num_start < 0:
        raise ValueError("[LLM Parse] error: --scene-num-start must be >= 0.")
    if args.scene_num_end is not None and args.scene_num_end < 0:
        raise ValueError("[LLM Parse] error: --scene-num-end must be >= 0.")
    if (
        args.scene_num_start is not None
        and args.scene_num_end is not None
        and args.scene_num_start > args.scene_num_end
    ):
        raise ValueError(
            "[LLM Parse] error: --scene-num-start must be <= --scene-num-end."
        )
    if args.num_shards < 1:
        raise ValueError("[LLM Parse] error: --num-shards must be >= 1.")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(
            "[LLM Parse] error: --shard-index must satisfy 0 <= shard-index < num-shards."
        )
    if args.gpu_id is not None and args.gpu_id < 0:
        raise ValueError("[LLM Parse] error: --gpu-id must be >= 0.")
    if args.gpu_id is not None and not str(args.device).startswith("cuda"):
        raise ValueError("[LLM Parse] error: --gpu-id requires a CUDA device.")


def _normalize_device_args(args) -> None:
    device = str(args.device).strip()
    cuda_match = re.fullmatch(r"cuda:(\d+)", device)
    if cuda_match is None:
        args.device = device
        return
    parsed_gpu_id = int(cuda_match.group(1))
    if args.gpu_id is not None and args.gpu_id != parsed_gpu_id:
        raise ValueError(
            "[LLM Parse] error: --gpu-id conflicts with --device cuda:<id>."
        )
    args.device = "cuda"
    args.gpu_id = parsed_gpu_id


def _build_output_suffix(args) -> str:
    suffixes = []
    if args.scene_num_start is not None or args.scene_num_end is not None:
        start = "min" if args.scene_num_start is None else f"{args.scene_num_start:04d}"
        end = "max" if args.scene_num_end is None else f"{args.scene_num_end:04d}"
        suffixes.append(f"scene_{start}_{end}")
    if args.num_shards > 1:
        suffixes.append(f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}")
    return ".".join(suffixes)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Parse ScanRefer text with any Hugging Face causal instruction model."
    )
    p.add_argument("--split", choices=["train", "val"], default=None)
    p.add_argument("--input", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--model-path", required=True)
    p.add_argument(
        "--model-name",
        default=None,
        help="Optional model label used in the output filename; defaults to the model path/ID basename.",
    )
    p.add_argument("--revision", default=None, help="Optional Hugging Face model revision.")
    p.add_argument("--token", default=None, help="Optional Hugging Face access token.")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument(
        "--no-trust-remote-code",
        action="store_false",
        dest="trust_remote_code",
        help="Disable trust_remote_code when loading the model and tokenizer.",
    )
    p.set_defaults(trust_remote_code=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpu-id", type=int, default=None)
    p.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument(
        "--attn-impl",
        choices=["auto", "eager", "sdpa", "flash_attention_2"],
        default="eager",
    )
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument(
        "--task-mode",
        choices=("structured", "focal_object"),
        default="structured",
        help="structured extracts the full HOAR schema; focal_object extracts one exact-span object phrase.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--retry-errors",
        action="store_true",
        help="When resuming, skip existing ok records but retry existing error records.",
    )
    p.add_argument("--parse-retries", type=int, default=0, help="Retry failed JSON parsing with fallback prompts this many times.")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-raw", choices=["none", "on_error", "all"], default="on_error")
    p.add_argument("--scene-num-start", type=int, default=None)
    p.add_argument("--scene-num-end", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument(
        "--cpu-fallback",
        action="store_true",
        help="Deprecated. CPU fallback is forbidden for LLM parsing and will be ignored.",
    )
    return p


def _resolve_paths(args) -> Tuple[str, str]:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_in = {
        "train": os.path.join(root, "datasets", "scanrefer", "ScanRefer_filtered_train.json"),
        "val": os.path.join(root, "datasets", "scanrefer", "ScanRefer_filtered_val.json"),
    }
    if args.input is None or args.output is None:
        if args.split is None:
            raise ValueError("either --split or both --input/--output must be provided")
    in_path = os.path.abspath(args.input or default_in[args.split])
    if args.output:
        out_path = os.path.abspath(args.output)
    else:
        filename = f"{_model_slug(args.model_path, args.model_name)}_{args.split}.jsonl"
        out_path = os.path.join(root, "datasets", "scanrefer", "llm_parsed", filename)
    output_suffix = _build_output_suffix(args)
    if output_suffix:
        out_path = _append_path_suffix(out_path, output_suffix)
    return in_path, out_path


def _is_cuda_failure(e: BaseException) -> bool:
    msg = str(e).lower()
    return (
        "cuda error" in msg
        or "cuda out of memory" in msg
        or "out of memory" in msg
        or "unspecified launch failure" in msg
        or "cublas" in msg
    )


def _resolve_model_dtype(dtype_name: str, torch):
    if dtype_name == "auto":
        return "auto"
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp32":
        return torch.float32
    raise ValueError(f"unsupported dtype: {dtype_name}")


def _load_model_from_pretrained(model_class, model_path: str, **kwargs):
    try:
        return model_class.from_pretrained(model_path, **kwargs)
    except TypeError as e:
        if "dtype" in kwargs and "unexpected keyword argument 'dtype'" in str(e):
            legacy_kwargs = dict(kwargs)
            legacy_kwargs["torch_dtype"] = legacy_kwargs.pop("dtype")
            return model_class.from_pretrained(model_path, **legacy_kwargs)
        raise


def _build_tokenizer_and_model(
    model_path: str,
    device: str,
    gpu_id: Optional[int],
    dtype,
    attn_impl: str,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
    trust_remote_code: bool = True,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    common_load_kwargs = {
        "revision": revision,
        "token": token,
        "local_files_only": local_files_only,
        "trust_remote_code": trust_remote_code,
    }
    tokenizer = AutoTokenizer.from_pretrained(model_path, **common_load_kwargs)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    use_cuda = str(device).startswith("cuda")
    resolved_device = f"cuda:{gpu_id}" if gpu_id is not None else device
    load_kwargs = {
        **common_load_kwargs,
        "device_map": None,
        "attn_implementation": None if attn_impl == "auto" else attn_impl,
    }
    if use_cuda:
        load_kwargs["device_map"] = {"": resolved_device} if gpu_id is not None else "auto"
    if dtype is not None:
        load_kwargs["dtype"] = dtype
    model = _load_model_from_pretrained(
        AutoModelForCausalLM,
        model_path,
        **load_kwargs,
    )
    if not use_cuda:
        model = model.to(device)
    model.eval()
    return tokenizer, model


def _assert_cuda_only_placement(model) -> None:
    hf_device_map = getattr(model, "hf_device_map", None)
    if not hf_device_map:
        if getattr(model.device, "type", None) != "cuda":
            raise RuntimeError(
                "[LLM Parse] error: model was not placed on CUDA, refusing to continue."
            )
        return

    invalid = []
    for module_name, placement in hf_device_map.items():
        placement_str = str(placement)
        if placement_str == "cpu" or placement_str == "disk":
            invalid.append(f"{module_name}={placement_str}")
    if invalid:
        raise RuntimeError(
            "[LLM Parse] error: model placement includes non-GPU shards: "
            + ", ".join(invalid[:8])
        )


def _build_tokenizer_model_with_fallback(args, dtype, torch):
    try:
        return _build_tokenizer_and_model(
            model_path=args.model_path,
            device=args.device,
            gpu_id=args.gpu_id,
            dtype=dtype,
            attn_impl=args.attn_impl,
            revision=args.revision,
            token=args.token,
            local_files_only=args.local_files_only,
            trust_remote_code=args.trust_remote_code,
        )
    except RuntimeError as e:
        if str(args.device).startswith("cuda") and _is_cuda_failure(e):
            raise RuntimeError(
                "[LLM Parse] error: CUDA model load failed and CPU fallback is forbidden: "
                f"{e}"
            ) from e
        raise


def _build_generation_kwargs(tokenizer, max_new_tokens: int) -> Dict[str, Any]:
    eos_token_ids = []
    if tokenizer.eos_token_id is not None:
        eos_token_ids.append(int(tokenizer.eos_token_id))

    # Add common chat terminators when the tokenizer defines them. Ignore an
    # unknown-token mapping so this remains safe across model families.
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    for stop_token in ("<|im_end|>", "<|im_start|>", "<|eot_id|>"):
        try:
            stop_id = tokenizer.convert_tokens_to_ids(stop_token)
        except Exception:
            stop_id = None
        if (
            isinstance(stop_id, int)
            and stop_id >= 0
            and stop_id != unk_token_id
            and stop_id not in eos_token_ids
        ):
            eos_token_ids.append(stop_id)

    eos_token_id = eos_token_ids[0] if len(eos_token_ids) == 1 else eos_token_ids
    return {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_token_id,
    }


def _prepare_generation_inputs(tokenizer, messages, model_device, torch):
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        # Some instruct templates (including older Mistral templates) do not
        # accept a system role. Preserve the same instructions in one user turn.
        system_text = "\n\n".join(
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "system"
        )
        user_text = "\n\n".join(
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "user"
        )
        merged_messages = [
            {"role": "user", "content": f"{system_text}\n\n{user_text}".strip()}
        ]
        prompt_text = tokenizer.apply_chat_template(
            merged_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    chat_inputs = tokenizer(prompt_text, return_tensors="pt")
    if hasattr(chat_inputs, "to"):
        chat_inputs = chat_inputs.to(model_device)
    input_ids = chat_inputs["input_ids"]
    attention_mask = chat_inputs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    return input_ids, attention_mask


def _parse_one_description(
    tokenizer,
    model,
    torch,
    prompt: PromptSpec,
    generation_kwargs: Dict[str, Any],
    target_object_name: str,
    description: str,
    save_raw: str,
) -> Tuple[Optional[Dict[str, Any]], str, Optional[str], Optional[str]]:
    messages = [
        {"role": "system", "content": prompt.system},
        {
            "role": "user",
            "content": Template(prompt.user_template).safe_substitute(
                target_object_name=target_object_name,
                description=description,
            ),
        },
    ]
    input_ids, attention_mask = _prepare_generation_inputs(
        tokenizer=tokenizer,
        messages=messages,
        model_device=model.device,
        torch=torch,
    )
    with torch.no_grad():
        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_kwargs,
        )
    out = tokenizer.decode(gen[0][input_ids.shape[-1] :], skip_special_tokens=True)
    json_text = _extract_first_json_object(out)

    if json_text is None:
        raw_out = out if save_raw in ("on_error", "all") else None
        return None, "error", "no_json_object_found", raw_out

    try:
        parsed_obj = json.loads(json_text)
        if not isinstance(parsed_obj, dict):
            raise ValueError("json is not an object")
        parsed = _coerce_parsed(parsed_obj)
        raw_out = out if save_raw == "all" else None
        return parsed, "ok", None, raw_out
    except Exception as e:
        raw_out = out if save_raw in ("on_error", "all") else None
        return None, "error", f"json_parse_error:{type(e).__name__}", raw_out


def _filter_data_by_scene_and_shard(data: List[Dict[str, Any]], args) -> List[Dict[str, Any]]:
    if (
        args.scene_num_start is None
        and args.scene_num_end is None
        and args.num_shards == 1
    ):
        return data
    filtered = []
    for r in data:
        scene_id = r.get("scene_id", "")
        scene_num = _extract_scene_num(scene_id)
        if scene_num is None:
            raise ValueError(
                f"[LLM Parse] error: failed to parse numeric scene id from scene_id={scene_id!r}"
            )
        if args.scene_num_start is not None and scene_num < args.scene_num_start:
            continue
        if args.scene_num_end is not None and scene_num > args.scene_num_end:
            continue
        if args.num_shards > 1 and (scene_num % args.num_shards) != args.shard_index:
            continue
        filtered.append(r)
    return filtered


def main():
    args = build_parser().parse_args()
    _validate_scene_and_shard_args(args)
    _normalize_device_args(args)
    in_path, out_path = _resolve_paths(args)
    args.model_path = _validate_model_path(args.model_path)
    in_path = _validate_input_path(in_path)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(out_path) and args.overwrite:
        with open(out_path, "w", encoding="utf-8"):
            pass

    resume = not args.no_resume
    seen_statuses = {"ok"} if args.retry_errors else None
    seen = _iter_existing_keys(out_path, statuses=seen_statuses) if resume else set()

    random.seed(args.seed)

    try:
        import torch
    except Exception as e:
        raise RuntimeError("torch is required") from e

    try:
        import transformers  # noqa: F401
    except Exception as e:
        raise RuntimeError("transformers is required for offline LLM parsing") from e

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "[LLM Parse] error: torch.cuda.is_available() is False, GPU is required."
        )

    dtype = _resolve_model_dtype(args.dtype, torch)
    try:
        if args.attn_impl in ("auto", "sdpa"):
            torch.backends.cuda.enable_flash_sdp(False)
        elif args.attn_impl == "eager":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
    except Exception:
        pass

    tokenizer, model = _build_tokenizer_model_with_fallback(args, dtype, torch)
    if args.device == "cuda":
        _assert_cuda_only_placement(model)
    generation_kwargs = _build_generation_kwargs(tokenizer, args.max_new_tokens)

    if args.task_mode == "focal_object":
        prompts = [_focal_object_prompt()]
        if args.parse_retries > 0:
            prompts.append(_focal_object_fallback_prompt())
    else:
        prompts = [_default_prompt()]
        if args.parse_retries > 0:
            prompts.append(_fallback_prompt())
        if args.parse_retries > 1:
            prompts.append(_minimal_object_fallback_prompt())

    data = _load_scanrefer_json(in_path)
    data = _filter_data_by_scene_and_shard(data, args)

    if args.max_samples and args.max_samples > 0:
        data = data[: args.max_samples]

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    ok = 0
    err = 0
    skipped = 0
    t0 = time.time()

    with open(out_path, "a", encoding="utf-8") as f:
        for idx, r in enumerate(data):
            scene_id = r.get("scene_id", "")
            object_id = r.get("object_id", "")
            ann_id = r.get("ann_id", "")
            key = f"{scene_id}|{object_id}|{ann_id}"
            if resume and key in seen:
                skipped += 1
                continue

            description = r.get("description", "")
            target_object_name = r.get("object_name", "")

            parsed = None
            status = "error"
            error_msg = None
            raw_out = None
            attempt_count = 0
            used_prompt = prompts[0]
            parse_stage = "default"
            parse_recovered = False
            stage_names = (
                ["focal_object", "focal_object_retry"]
                if args.task_mode == "focal_object"
                else ["default", "compact_fallback", "minimal_object"]
            )
            max_attempts = max(1, int(args.parse_retries) + 1)
            for attempt_idx in range(max_attempts):
                used_prompt = prompts[min(attempt_idx, len(prompts) - 1)]
                parse_stage = stage_names[min(attempt_idx, len(stage_names) - 1)]
                parse_recovered = attempt_idx > 0
                attempt_count = attempt_idx + 1
                try:
                    parsed, status, error_msg, raw_out = _parse_one_description(
                        tokenizer=tokenizer,
                        model=model,
                        torch=torch,
                        prompt=used_prompt,
                        generation_kwargs=generation_kwargs,
                        target_object_name=target_object_name,
                        description=description,
                        save_raw=args.save_raw,
                    )
                except RuntimeError as e:
                    if str(args.device).startswith("cuda") and _is_cuda_failure(e):
                        raise RuntimeError(
                            "[LLM Parse] error: CUDA generation failed and CPU fallback is forbidden."
                        ) from e
                    raise
                if status == "ok":
                    if args.task_mode == "focal_object":
                        try:
                            parsed = _coerce_focal_object(parsed or {}, description)
                        except ValueError as error:
                            parsed = None
                            status = "error"
                            error_msg = str(error)
                    if status == "ok":
                        break

            if status != "ok" and args.task_mode != "focal_object":
                recovered = _recover_minimal_object_from_prefix(
                    raw_output=raw_out,
                    target_object_name=target_object_name,
                )
                if recovered is not None:
                    parsed = recovered
                    status = "ok"
                    error_msg = None
                    parse_stage = "prefix_recovery"
                    parse_recovered = True

            meta = {
                "scene_id": scene_id,
                "object_id": object_id,
                "object_name": target_object_name,
                "ann_id": ann_id,
                "description": description,
                "llm_model": args.model_path,
                "llm_model_name": _model_slug(args.model_path, args.model_name),
                "llm_revision": args.revision,
                "device": args.device,
                "gpu_id": args.gpu_id,
                "schema_version": used_prompt.schema_version,
                "prompt_hash": _sha256(used_prompt.schema_version + "\n" + used_prompt.system + "\n" + used_prompt.user_template),
                "prompt_variant": used_prompt.schema_version,
                "task_mode": args.task_mode,
                "parse_attempts": int(attempt_count),
                "parse_stage": parse_stage,
                "parse_recovered": bool(parse_recovered),
                "temperature": 0.0,
                "do_sample": False,
                "max_new_tokens": int(args.max_new_tokens),
                "seed": int(args.seed),
                "scene_num_start": args.scene_num_start,
                "scene_num_end": args.scene_num_end,
                "num_shards": int(args.num_shards),
                "shard_index": int(args.shard_index),
            }
            # Dataset adapters attach a stable query UID.  Keeping it in the
            # parse output avoids ambiguous joins on (scene_id, description)
            # when a scene has repeated descriptions.
            query_uid = r.get("query_uid")
            if isinstance(query_uid, str) and query_uid:
                meta["query_uid"] = query_uid

            record = {"key": key, "meta": meta, "parsed": parsed, "status": status}
            if error_msg is not None:
                record["error"] = error_msg
            if raw_out is not None:
                record["raw_output"] = raw_out

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

            if status == "ok":
                ok += 1
            else:
                err += 1

            if args.log_every > 0 and (ok + err + skipped) % args.log_every == 0:
                dt = time.time() - t0
                print(
                    json.dumps(
                        {
                            "processed": ok + err,
                            "skipped": skipped,
                            "ok": ok,
                            "error": err,
                            "seconds": round(dt, 2),
                        },
                        ensure_ascii=False,
                    )
                )

    print(
        json.dumps(
            {
                "input": in_path,
                "output": out_path,
                "total": len(data),
                "scene_num_start": args.scene_num_start,
                "scene_num_end": args.scene_num_end,
                "num_shards": int(args.num_shards),
                "shard_index": int(args.shard_index),
                "skipped": skipped,
                "ok": ok,
                "error": err,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(str(e), file=sys.stderr)
        raise SystemExit(2)
