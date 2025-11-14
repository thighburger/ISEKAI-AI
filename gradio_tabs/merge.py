import json
from pathlib import Path
from typing import Any, Union

import gradio as gr
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from config import get_path_config
from style_bert_vits2.constants import DEFAULT_STYLE, GRADIO_THEME
from style_bert_vits2.logging import logger
from style_bert_vits2.tts_model import TTSModel, TTSModelHolder
from style_bert_vits2.utils import torch_device_to_onnx_providers


voice_keys = ["dec"]
voice_pitch_keys = ["flow"]
speech_style_keys = ["enc_p"]
tempo_keys = ["sdp", "dp"]

device = "cuda" if torch.cuda.is_available() else "cpu"
path_config = get_path_config()
assets_root = path_config.assets_root


def load_safetensors(model_path: Union[str, Path]) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    with safe_open(model_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            result[k] = f.get_tensor(k)
    return result


def load_config(model_name: str) -> dict[str, Any]:
    with open(assets_root / model_name / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    return config


def save_config(config: dict[str, Any], model_name: str):
    with open(assets_root / model_name / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def load_recipe(model_name: str) -> dict[str, Any]:
    receipe_path = assets_root / model_name / "recipe.json"
    if receipe_path.exists():
        with open(receipe_path, encoding="utf-8") as f:
            recipe = json.load(f)
    else:
        recipe = {}
    return recipe


def save_recipe(recipe: dict[str, Any], model_name: str):
    with open(assets_root / model_name / "recipe.json", "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=2, ensure_ascii=False)


def load_style_vectors(model_name: str) -> np.ndarray:
    return np.load(assets_root / model_name / "style_vectors.npy")


def save_style_vectors(style_vectors: np.ndarray, model_name: str):
    np.save(assets_root / model_name / "style_vectors.npy", style_vectors)


def merge_style_usual(
    model_name_a: str,
    model_name_b: str,
    weight: float,
    output_name: str,
    style_tuple_list: list[tuple[str, ...]],
) -> list[str]:
    """
    new = (1 - weight) * A + weight * B
    style_triple_list: list[(model_a에서의 스타일명, model_b에서의 스타일명, 출력할 스타일명)]
    """
    style_vectors_a = load_style_vectors(model_name_a)
    style_vectors_b = load_style_vectors(model_name_b)
    config_a = load_config(model_name_a)
    config_b = load_config(model_name_b)
    style2id_a = config_a["data"]["style2id"]
    style2id_b = config_b["data"]["style2id"]
    new_style_vecs = []
    new_style2id = {}
    for style_a, style_b, style_out in style_tuple_list:
        if style_a not in style2id_a:
            logger.error(f"{style_a} is not in {model_name_a}.")
            raise ValueError(f"{style_a}는 {model_name_a}에 없습니다.")
        if style_b not in style2id_b:
            logger.error(f"{style_b} is not in {model_name_b}.")
            raise ValueError(f"{style_b}는 {model_name_b}에 없습니다.")
        new_style = (
            style_vectors_a[style2id_a[style_a]] * (1 - weight)
            + style_vectors_b[style2id_b[style_b]] * weight
        )
        new_style_vecs.append(new_style)
        new_style2id[style_out] = len(new_style_vecs) - 1
    new_style_vecs = np.array(new_style_vecs)
    save_style_vectors(new_style_vecs, output_name)

    new_config = config_a.copy()
    new_config["data"]["num_styles"] = len(new_style2id)
    new_config["data"]["style2id"] = new_style2id
    if new_config["data"]["n_speakers"] == 1:
        new_config["data"]["spk2id"] = {output_name: 0}
    new_config["model_name"] = output_name
    save_config(new_config, output_name)

    receipe = load_recipe(output_name)
    receipe["style_tuple_list"] = style_tuple_list
    save_recipe(receipe, output_name)

    return list(new_style2id.keys())


def merge_style_add_diff(
    model_name_a: str,
    model_name_b: str,
    model_name_c: str,
    weight: float,
    output_name: str,
    style_tuple_list: list[tuple[str, ...]],
) -> list[str]:
    """
    new = A + weight * (B - C)
    style_tuple_list: list[(model_a에서의 스타일명, model_b에서의 스타일명, model_c에서의 스타일명, 출력할 스타일명)]
    """
    style_vectors_a = load_style_vectors(model_name_a)
    style_vectors_b = load_style_vectors(model_name_b)
    style_vectors_c = load_style_vectors(model_name_c)
    config_a = load_config(model_name_a)
    config_b = load_config(model_name_b)
    config_c = load_config(model_name_c)
    style2id_a = config_a["data"]["style2id"]
    style2id_b = config_b["data"]["style2id"]
    style2id_c = config_c["data"]["style2id"]
    new_style_vecs = []
    new_style2id = {}
    for style_a, style_b, style_c, style_out in style_tuple_list:
        if style_a not in style2id_a:
            logger.error(f"{style_a} is not in {model_name_a}.")
            raise ValueError(f"{style_a}는 {model_name_a}에 없습니다.")
        if style_b not in style2id_b:
            logger.error(f"{style_b} is not in {model_name_b}.")
            raise ValueError(f"{style_b}는 {model_name_b}에 없습니다.")
        if style_c not in style2id_c:
            logger.error(f"{style_c} is not in {model_name_c}.")
            raise ValueError(f"{style_c}는 {model_name_c}에 없습니다.")
        new_style = style_vectors_a[style2id_a[style_a]] + weight * (
            style_vectors_b[style2id_b[style_b]] - style_vectors_c[style2id_c[style_c]]
        )
        new_style_vecs.append(new_style)
        new_style2id[style_out] = len(new_style_vecs) - 1
    new_style_vecs = np.array(new_style_vecs)

    save_style_vectors(new_style_vecs, output_name)

    new_config = config_a.copy()
    new_config["data"]["num_styles"] = len(new_style2id)
    new_config["data"]["style2id"] = new_style2id
    if new_config["data"]["n_speakers"] == 1:
        new_config["data"]["spk2id"] = {output_name: 0}
    new_config["model_name"] = output_name
    save_config(new_config, output_name)

    receipe = load_recipe(output_name)
    receipe["style_tuple_list"] = style_tuple_list
    save_recipe(receipe, output_name)

    return list(new_style2id.keys())


def merge_style_weighted_sum(
    model_name_a: str,
    model_name_b: str,
    model_name_c: str,
    model_a_coeff: float,
    model_b_coeff: float,
    model_c_coeff: float,
    output_name: str,
    style_tuple_list: list[tuple[str, ...]],
) -> list[str]:
    """
    new = A * model_a_coeff + B * model_b_coeff + C * model_c_coeff
    style_tuple_list: list[(model_a에서의 스타일명, model_b에서의 스타일명, model_c에서의 스타일명, 출력할 스타일명)]
    """
    style_vectors_a = load_style_vectors(model_name_a)
    style_vectors_b = load_style_vectors(model_name_b)
    style_vectors_c = load_style_vectors(model_name_c)
    config_a = load_config(model_name_a)
    config_b = load_config(model_name_b)
    config_c = load_config(model_name_c)
    style2id_a = config_a["data"]["style2id"]
    style2id_b = config_b["data"]["style2id"]
    style2id_c = config_c["data"]["style2id"]
    new_style_vecs = []
    new_style2id = {}
    for style_a, style_b, style_c, style_out in style_tuple_list:
        if style_a not in style2id_a:
            logger.error(f"{style_a} is not in {model_name_a}.")
            raise ValueError(f"{style_a}는 {model_name_a}에 없습니다.")
        if style_b not in style2id_b:
            logger.error(f"{style_b} is not in {model_name_b}.")
            raise ValueError(f"{style_b}는 {model_name_b}에 없습니다.")
        if style_c not in style2id_c:
            logger.error(f"{style_c} is not in {model_name_c}.")
            raise ValueError(f"{style_c}는 {model_name_c}에 없습니다.")
        new_style = (
            style_vectors_a[style2id_a[style_a]] * model_a_coeff
            + style_vectors_b[style2id_b[style_b]] * model_b_coeff
            + style_vectors_c[style2id_c[style_c]] * model_c_coeff
        )
        new_style_vecs.append(new_style)
        new_style2id[style_out] = len(new_style_vecs) - 1
    new_style_vecs = np.array(new_style_vecs)

    save_style_vectors(new_style_vecs, output_name)

    new_config = config_a.copy()
    new_config["data"]["num_styles"] = len(new_style2id)
    new_config["data"]["style2id"] = new_style2id
    if new_config["data"]["n_speakers"] == 1:
        new_config["data"]["spk2id"] = {output_name: 0}
    new_config["model_name"] = output_name
    save_config(new_config, output_name)

    receipe = load_recipe(output_name)
    receipe["style_tuple_list"] = style_tuple_list
    save_recipe(receipe, output_name)

    return list(new_style2id.keys())


def merge_style_add_null(
    model_name_a: str,
    model_name_b: str,
    weight: float,
    output_name: str,
    style_tuple_list: list[tuple[str, ...]],
) -> list[str]:
    """
    new = A + weight * B
    style_tuple_list: list[(model_a에서의 스타일명, model_b에서의 스타일명, 출력할 스타일명)]
    """
    style_vectors_a = load_style_vectors(model_name_a)
    style_vectors_b = load_style_vectors(model_name_b)
    config_a = load_config(model_name_a)
    config_b = load_config(model_name_b)
    style2id_a = config_a["data"]["style2id"]
    style2id_b = config_b["data"]["style2id"]
    new_style_vecs = []
    new_style2id = {}
    for style_a, style_b, style_out in style_tuple_list:
        if style_a not in style2id_a:
            logger.error(f"{style_a} is not in {model_name_a}.")
            raise ValueError(f"{style_a}는 {model_name_a}에 없습니다.")
        if style_b not in style2id_b:
            logger.error(f"{style_b} is not in {model_name_b}.")
            raise ValueError(f"{style_b}는 {model_name_b}에 없습니다.")
        new_style = (
            style_vectors_a[style2id_a[style_a]]
            + weight * style_vectors_b[style2id_b[style_b]]
        )
        new_style_vecs.append(new_style)
        new_style2id[style_out] = len(new_style_vecs) - 1
    new_style_vecs = np.array(new_style_vecs)

    save_style_vectors(new_style_vecs, output_name)

    new_config = config_a.copy()
    new_config["data"]["num_styles"] = len(new_style2id)
    new_config["data"]["style2id"] = new_style2id
    if new_config["data"]["n_speakers"] == 1:
        new_config["data"]["spk2id"] = {output_name: 0}
    new_config["model_name"] = output_name
    save_config(new_config, output_name)

    receipe = load_recipe(output_name)
    receipe["style_tuple_list"] = style_tuple_list
    save_recipe(receipe, output_name)

    return list(new_style2id.keys())


def lerp_tensors(t: float, v0: torch.Tensor, v1: torch.Tensor):
    return v0 * (1 - t) + v1 * t


def slerp_tensors(
    t: float, v0: torch.Tensor, v1: torch.Tensor, dot_thres: float = 0.998
):
    device = v0.device
    v0c = v0.cpu().numpy()
    v1c = v1.cpu().numpy()

    dot = np.sum(v0c * v1c / (np.linalg.norm(v0c) * np.linalg.norm(v1c)))

    if abs(dot) > dot_thres:
        return lerp_tensors(t, v0, v1)

    th0 = np.arccos(dot)
    sin_th0 = np.sin(th0)
    th_t = th0 * t

    return torch.from_numpy(
        v0c * np.sin(th0 - th_t) / sin_th0 + v1c * np.sin(th_t) / sin_th0
    ).to(device)


def merge_models_usual(
    model_path_a: str,
    model_path_b: str,
    voice_weight: float,
    voice_pitch_weight: float,
    speech_style_weight: float,
    tempo_weight: float,
    output_name: str,
    use_slerp_instead_of_lerp: bool,
):
    """
    new = (1 - weight) * A + weight * B
    """
    model_a_weight = load_safetensors(model_path_a)
    model_b_weight = load_safetensors(model_path_b)

    merged_model_weight = model_a_weight.copy()

    for key in model_a_weight:
        if any([key.startswith(prefix) for prefix in voice_keys]):
            weight = voice_weight
        elif any([key.startswith(prefix) for prefix in voice_pitch_keys]):
            weight = voice_pitch_weight
        elif any([key.startswith(prefix) for prefix in speech_style_keys]):
            weight = speech_style_weight
        elif any([key.startswith(prefix) for prefix in tempo_keys]):
            weight = tempo_weight
        else:
            continue
        merged_model_weight[key] = (
            slerp_tensors if use_slerp_instead_of_lerp else lerp_tensors
        )(weight, model_a_weight[key], model_b_weight[key])

    merged_model_path = assets_root / output_name / f"{output_name}.safetensors"
    merged_model_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged_model_weight, merged_model_path)

    receipe = {
        "method": "usual",
        "model_a": model_path_a,
        "model_b": model_path_b,
        "voice_weight": voice_weight,
        "voice_pitch_weight": voice_pitch_weight,
        "speech_style_weight": speech_style_weight,
        "tempo_weight": tempo_weight,
        "use_slerp_instead_of_lerp": use_slerp_instead_of_lerp,
    }
    save_recipe(receipe, output_name)

    # Merge default Neutral style vectors and save
    model_name_a = Path(model_path_a).parent.name
    model_name_b = Path(model_path_b).parent.name
    style_vectors_a = load_style_vectors(model_name_a)
    style_vectors_b = load_style_vectors(model_name_b)

    new_config = load_config(model_name_a)
    new_config["model_name"] = output_name
    new_config["data"]["num_styles"] = 1
    new_config["data"]["style2id"] = {DEFAULT_STYLE: 0}
    if new_config["data"]["n_speakers"] == 1:
        new_config["data"]["spk2id"] = {output_name: 0}
    save_config(new_config, output_name)

    neutral_vector_a = style_vectors_a[0]
    neutral_vector_b = style_vectors_b[0]
    weight = speech_style_weight
    new_neutral_vector = (1 - weight) * neutral_vector_a + weight * neutral_vector_b
    new_style_vectors = np.array([new_neutral_vector])
    save_style_vectors(new_style_vectors, output_name)
    return merged_model_path


def merge_models_add_diff(
    model_path_a: str,
    model_path_b: str,
    model_path_c: str,
    voice_weight: float,
    voice_pitch_weight: float,
    speech_style_weight: float,
    tempo_weight: float,
    output_name: str,
):
    """
    new = A + weight * (B - C)
    """
    model_a_weight = load_safetensors(model_path_a)
    model_b_weight = load_safetensors(model_path_b)
    model_c_weight = load_safetensors(model_path_c)

    merged_model_weight = model_a_weight.copy()

    for key in model_a_weight:
        if any([key.startswith(prefix) for prefix in voice_keys]):
            weight = voice_weight
        elif any([key.startswith(prefix) for prefix in voice_pitch_keys]):
            weight = voice_pitch_weight
        elif any([key.startswith(prefix) for prefix in speech_style_keys]):
            weight = speech_style_weight
        elif any([key.startswith(prefix) for prefix in tempo_keys]):
            weight = tempo_weight
        else:
            continue
        merged_model_weight[key] = model_a_weight[key] + weight * (
            model_b_weight[key] - model_c_weight[key]
        )

    merged_model_path = assets_root / output_name / f"{output_name}.safetensors"
    merged_model_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged_model_weight, merged_model_path)

    info = {
        "method": "add_diff",
        "model_a": model_path_a,
        "model_b": model_path_b,
        "model_c": model_path_c,
        "voice_weight": voice_weight,
        "voice_pitch_weight": voice_pitch_weight,
        "speech_style_weight": speech_style_weight,
        "tempo_weight": tempo_weight,
    }
    with open(assets_root / output_name / "recipe.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    # Default style merge only using Neutral style
    model_name_a = Path(model_path_a).parent.name
    model_name_b = Path(model_path_b).parent.name
    model_name_c = Path(model_path_c).parent.name

    style_vectors_a = np.load(
        assets_root / model_name_a / "style_vectors.npy"
    )  # (style_num_a, 256)
    style_vectors_b = np.load(
        assets_root / model_name_b / "style_vectors.npy"
    )  # (style_num_b, 256)
    style_vectors_c = np.load(
        assets_root / model_name_c / "style_vectors.npy"
    )  # (style_num_c, 256)
    with open(assets_root / model_name_a / "config.json", encoding="utf-8") as f:
        new_config = json.load(f)

    new_config["model_name"] = output_name
    new_config["data"]["num_styles"] = 1
    new_config["data"]["style2id"] = {DEFAULT_STYLE: 0}
    if new_config["data"]["n_speakers"] == 1:
        new_config["data"]["spk2id"] = {output_name: 0}
    with open(assets_root / output_name / "config.json", "w", encoding="utf-8") as f:
        json.dump(new_config, f, indent=2, ensure_ascii=False)

    neutral_vector_a = style_vectors_a[0]
    neutral_vector_b = style_vectors_b[0]
    neutral_vector_c = style_vectors_c[0]
    weight = speech_style_weight
    new_neutral_vector = neutral_vector_a + weight * (
        neutral_vector_b - neutral_vector_c
    )
    new_style_vectors = np.array([new_neutral_vector])
    new_style_path = assets_root / output_name / "style_vectors.npy"
    np.save(new_style_path, new_style_vectors)
    return merged_model_path


def merge_models_weighted_sum(
    model_path_a: str,
    model_path_b: str,
    model_path_c: str,
    model_a_coeff: float,
    model_b_coeff: float,
    model_c_coeff: float,
    output_name: str,
):
    model_a_weight = load_safetensors(model_path_a)
    model_b_weight = load_safetensors(model_path_b)
    model_c_weight = load_safetensors(model_path_c)

    merged_model_weight = model_a_weight.copy()

    for key in model_a_weight:
        merged_model_weight[key] = (
            model_a_coeff * model_a_weight[key]
            + model_b_coeff * model_b_weight[key]
            + model_c_coeff * model_c_weight[key]
        )

    merged_model_path = assets_root / output_name / f"{output_name}.safetensors"
    merged_model_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged_model_weight, merged_model_path)

    info = {
        "method": "weighted_sum",
        "model_a": model_path_a,
        "model_b": model_path_b,
        "model_c": model_path_c,
        "model_a_coeff": model_a_coeff,
        "model_b_coeff": model_b_coeff,
        "model_c_coeff": model_c_coeff,
    }
    with open(assets_root / output_name / "recipe.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    # Default style merge only using Neutral style
    model_name_a = Path(model_path_a).parent.name
    model_name_b = Path(model_path_b).parent.name
    model_name_c = Path(model_path_c).parent.name

    style_vectors_a = np.load(
        assets_root / model_name_a / "style_vectors.npy"
    )  # (style_num_a, 256)
    style_vectors_b = np.load(
        assets_root / model_name_b / "style_vectors.npy"
    )  # (style_num_b, 256)
    style_vectors_c = np.load(
        assets_root / model_name_c / "style_vectors.npy"
    )  # (style_num_c, 256)

    with open(assets_root / model_name_a / "config.json", encoding="utf-8") as f:
        new_config = json.load(f)

    new_config["model_name"] = output_name
    new_config["data"]["num_styles"] = 1
    new_config["data"]["style2id"] = {DEFAULT_STYLE: 0}
    if new_config["data"]["n_speakers"] == 1:
        new_config["data"]["spk2id"] = {output_name: 0}
    with open(assets_root / output_name / "config.json", "w", encoding="utf-8") as f:
        json.dump(new_config, f, indent=2, ensure_ascii=False)

    neutral_vector_a = style_vectors_a[0]
    neutral_vector_b = style_vectors_b[0]
    neutral_vector_c = style_vectors_c[0]
    new_neutral_vector = (
        model_a_coeff * neutral_vector_a
        + model_b_coeff * neutral_vector_b
        + model_c_coeff * neutral_vector_c
    )
    new_style_vectors = np.array([new_neutral_vector])
    new_style_path = assets_root / output_name / "style_vectors.npy"
    np.save(new_style_path, new_style_vectors)
    return merged_model_path


def merge_models_add_null(
    model_path_a: str,
    model_path_b: str,
    voice_weight: float,
    voice_pitch_weight: float,
    speech_style_weight: float,
    tempo_weight: float,
    output_name: str,
):
    model_a_weight = load_safetensors(model_path_a)
    model_b_weight = load_safetensors(model_path_b)

    merged_model_weight = model_a_weight.copy()

    for key in model_a_weight:
        if any([key.startswith(prefix) for prefix in voice_keys]):
            weight = voice_weight
        elif any([key.startswith(prefix) for prefix in voice_pitch_keys]):
            weight = voice_pitch_weight
        elif any([key.startswith(prefix) for prefix in speech_style_keys]):
            weight = speech_style_weight
        elif any([key.startswith(prefix) for prefix in tempo_keys]):
            weight = tempo_weight
        else:
            continue
        merged_model_weight[key] = model_a_weight[key] + weight * model_b_weight[key]

    merged_model_path = assets_root / output_name / f"{output_name}.safetensors"
    merged_model_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged_model_weight, merged_model_path)

    info = {
        "method": "add_null",
        "model_a": model_path_a,
        "model_b": model_path_b,
        "voice_weight": voice_weight,
        "voice_pitch_weight": voice_pitch_weight,
        "speech_style_weight": speech_style_weight,
        "tempo_weight": tempo_weight,
    }
    with open(assets_root / output_name / "recipe.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    # Default style merge only using Neutral style
    model_name_a = Path(model_path_a).parent.name
    model_name_b = Path(model_path_b).parent.name

    style_vectors_a = np.load(
        assets_root / model_name_a / "style_vectors.npy"
    )  # (style_num_a, 256)
    style_vectors_b = np.load(
        assets_root / model_name_b / "style_vectors.npy"
    )  # (style_num_b, 256)
    with open(assets_root / model_name_a / "config.json", encoding="utf-8") as f:
        new_config = json.load(f)

    new_config["model_name"] = output_name
    new_config["data"]["num_styles"] = 1
    new_config["data"]["style2id"] = {DEFAULT_STYLE: 0}
    if new_config["data"]["n_speakers"] == 1:
        new_config["data"]["spk2id"] = {output_name: 0}
    with open(assets_root / output_name / "config.json", "w", encoding="utf-8") as f:
        json.dump(new_config, f, indent=2, ensure_ascii=False)

    neutral_vector_a = style_vectors_a[0]
    neutral_vector_b = style_vectors_b[0]
    weight = speech_style_weight
    new_neutral_vector = neutral_vector_a + weight * neutral_vector_b
    new_style_vectors = np.array([new_neutral_vector])
    new_style_path = assets_root / output_name / "style_vectors.npy"
    np.save(new_style_path, new_style_vectors)
    return merged_model_path


def merge_models_gr(
    model_path_a: str,
    model_path_b: str,
    model_path_c: str,
    model_a_coeff: float,
    model_b_coeff: float,
    model_c_coeff: float,
    method: str,
    output_name: str,
    voice_weight: float,
    voice_pitch_weight: float,
    speech_style_weight: float,
    tempo_weight: float,
    use_slerp_instead_of_lerp: bool,
):
    if output_name == "":
        return "오류: 새 모델명을 입력해주세요.", None
    assert method in [
        "usual",
        "add_diff",
        "weighted_sum",
        "add_null",
    ], f"Invalid method: {method}"
    model_a_name = Path(model_path_a).parent.name
    model_b_name = Path(model_path_b).parent.name
    model_c_name = Path(model_path_c).parent.name
    if method == "usual":
        if output_name in [model_a_name, model_b_name]:
            return "오류: 병합 원본 모델과 같은 이름은 사용할 수 없습니다.", None
        merged_model_path = merge_models_usual(
            model_path_a,
            model_path_b,
            voice_weight,
            voice_pitch_weight,
            speech_style_weight,
            tempo_weight,
            output_name,
            use_slerp_instead_of_lerp,
        )
    elif method == "add_diff":
        if output_name in [model_a_name, model_b_name, model_c_name]:
            return "오류: 병합 원본 모델과 같은 이름은 사용할 수 없습니다.", None
        merged_model_path = merge_models_add_diff(
            model_path_a,
            model_path_b,
            model_path_c,
            voice_weight,
            voice_pitch_weight,
            speech_style_weight,
            tempo_weight,
            output_name,
        )
    elif method == "weighted_sum":
        if output_name in [model_a_name, model_b_name, model_c_name]:
            return "오류: 병합 원본 모델과 같은 이름은 사용할 수 없습니다.", None
        merged_model_path = merge_models_weighted_sum(
            model_path_a,
            model_path_b,
            model_path_c,
            model_a_coeff,
            model_b_coeff,
            model_c_coeff,
            output_name,
        )
    else:  # add_null
        if output_name in [model_a_name, model_b_name]:
            return "오류: 병합 원본 모델과 같은 이름은 사용할 수 없습니다.", None
        merged_model_path = merge_models_add_null(
            model_path_a,
            model_path_b,
            voice_weight,
            voice_pitch_weight,
            speech_style_weight,
            tempo_weight,
            output_name,
        )
    return f"성공: 모델을 {merged_model_path}에 저장했습니다.", gr.Dropdown(
        choices=[DEFAULT_STYLE], value=DEFAULT_STYLE
    )


def merge_style_usual_gr(
    model_name_a: str,
    model_name_b: str,
    weight: float,
    output_name: str,
    style_tuple_list: list[tuple[str, ...]],
):
    if output_name == "":
        return "오류: 새 모델명을 입력해주세요.", None
    new_styles = merge_style_usual(
        model_name_a,
        model_name_b,
        weight,
        output_name,
        style_tuple_list,
    )
    return f"성공: {output_name}의 스타일을 저장했습니다.", gr.Dropdown(
        choices=new_styles, value=new_styles[0]
    )


def merge_style_add_diff_gr(
    model_name_a: str,
    model_name_b: str,
    model_name_c: str,
    weight: float,
    output_name: str,
    style_tuple_list: list[tuple[str, ...]],
):
    if output_name == "":
        return "오류: 새 모델명을 입력해주세요.", None
    new_styles = merge_style_add_diff(
        model_name_a,
        model_name_b,
        model_name_c,
        weight,
        output_name,
        style_tuple_list,
    )
    return f"성공: {output_name}의 스타일을 저장했습니다.", gr.Dropdown(
        choices=new_styles, value=new_styles[0]
    )


def merge_style_weighted_sum_gr(
    model_name_a: str,
    model_name_b: str,
    model_name_c: str,
    model_a_coeff: float,
    model_b_coeff: float,
    model_c_coeff: float,
    output_name: str,
    style_tuple_list: list[tuple[str, ...]],
):
    if output_name == "":
        return "오류: 새 모델명을 입력해주세요.", None
    new_styles = merge_style_weighted_sum(
        model_name_a,
        model_name_b,
        model_name_c,
        model_a_coeff,
        model_b_coeff,
        model_c_coeff,
        output_name,
        style_tuple_list,
    )
    return f"성공: {output_name}의 스타일을 저장했습니다.", gr.Dropdown(
        choices=new_styles, value=new_styles[0]
    )


def merge_style_add_null_gr(
    model_name_a: str,
    model_name_b: str,
    weight: float,
    output_name: str,
    style_tuple_list: list[tuple[str, ...]],
):
    if output_name == "":
        return "오류: 새 모델명을 입력해주세요.", None
    new_styles = merge_style_add_null(
        model_name_a,
        model_name_b,
        weight,
        output_name,
        style_tuple_list,
    )
    return f"성공: {output_name}의 스타일을 저장했습니다.", gr.Dropdown(
        choices=new_styles, value=new_styles[0]
    )


def simple_tts(
    model_name: str, text: str, style: str = DEFAULT_STYLE, style_weight: float = 1.0
):
    if model_name == "":
        return "오류: 모델명을 입력해주세요.", None
    model_path = assets_root / model_name / f"{model_name}.safetensors"
    config_path = assets_root / model_name / "config.json"
    style_vec_path = assets_root / model_name / "style_vectors.npy"

    model = TTSModel(model_path, config_path, style_vec_path, device)

    return (
        "성공: 음성을 생성했습니다.",
        model.infer(text, style=style, style_weight=style_weight),
    )


def update_three_model_names_dropdown(model_holder: TTSModelHolder):
    new_names, new_files, _ = model_holder.update_model_names_for_gradio()
    return new_names, new_files, new_names, new_files, new_names, new_files


def get_styles(model_name: str):
    config_path = assets_root / model_name / "config.json"
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    styles = list(config["data"]["style2id"].keys())
    return styles


def get_triple_styles(model_name_a: str, model_name_b: str, model_name_c: str):
    return get_styles(model_name_a), get_styles(model_name_b), get_styles(model_name_c)


def load_styles_gr(model_name_a: str, model_name_b: str):
    config_path_a = assets_root / model_name_a / "config.json"
    with open(config_path_a, encoding="utf-8") as f:
        config_a = json.load(f)
    styles_a = list(config_a["data"]["style2id"].keys())

    config_path_b = assets_root / model_name_b / "config.json"
    with open(config_path_b, encoding="utf-8") as f:
        config_b = json.load(f)
    styles_b = list(config_b["data"]["style2id"].keys())

    return (
        gr.Textbox(value=", ".join(styles_a)),
        gr.Textbox(value=", ".join(styles_b)),
        gr.TextArea(
            label="스타일 병합 목록",
            placeholder=f"{DEFAULT_STYLE}, {DEFAULT_STYLE},{DEFAULT_STYLE}\n화남, 화남, 화남",
            value="\n".join(
                f"{sty_a}, {sty_b}, {sty_a if sty_a != sty_b else ''}{sty_b}"
                for sty_a in styles_a
                for sty_b in styles_b
            ),
        ),
    )


initial_md = """
## 사용법

### 병합 방법 선택

병합 방법에는 4가지가 있습니다.
- 일반 병합 `new = (1 - weight) * A + weight * B`: A와 B 모델을 지정하여, 요소별로 비율을 지정해서 혼합
    - 단순히 A와 B 두 사람의 말하는 방식이나 음색을 섞고 싶을 때
- 차분 병합 `new = A + weight * (B - C)`: A, B, C 모델을 지정하여, 「B 요소에서 C 요소를 뺀 것」을 A에 더함
    - 예를 들어, B가 「C와 같은 사람이지만 속삭이는 모델」이라면, `B - C`는 「속삭임을 나타내는 벡터」라고 생각할 수 있으므로, 이를 A에 더해서 A의 목소리 그대로 속삭이는 모델을 만들 수 있음
    - 다른 활용 예도 다양할 것 같음
- 가중합 `new = a * A + b * B + c * C`: A, B, C 모델을 지정하여, 각 모델의 계수를 지정해서 혼합
    - 예를 들어 `new = A - B`로 하면, 결과로 만들어진 모델을 다른 모델과 「널 모델 가산」으로 사용하여 차분 병합을 구현할 수 있음
    - 다른 활용법도 있을 수 있음
- 널 모델 가산 `new = A + weight * B`: A와 B 모델을 지정하여, B 모델에 요소별로 비율을 곱한 것을 A에 더함
    - B 모델은 가중합 등으로 `C - D` 등으로 만든 경우를 가정
    - 다른 활용법도 있을 수 있음

### 병합 절차

1. 병합할 원본 모델들을 선택 (`model_assets` 폴더에서 선택됨)
2. 병합 후 모델 이름을 입력
3. 지시에 따라 가중치나 계수를 입력
4. 「모델 파일 병합」 버튼을 클릭 (safetensors 파일이 병합됨)
5. 결과를 간이 음성 합성으로 확인
6. 필요에 따라 스타일 벡터 병합을 수행

이상으로 병합이 완료되며, `model_assets/병합후모델명`에 병합된 모델이 저장되어 음성 합성 시 사용할 수 있습니다.

또한 `model_assets/병합후모델명/recipe.json`에는 병합 배합 레시피가 기록됩니다 (추론에는 필요없으므로 배합 메모용).

맨 아래에 병합한 모델로 간단한 음성 합성 기능도 추가되어 있습니다.

## 주의사항

- 1.x계와 2.x-JP-Extra 모델 병합은 실패하는 것 같습니다.
- 화자 수가 다른 모델끼리는 아마 병합할 수 없을 것입니다.
"""

style_merge_md = """
## 3. 스타일 벡터 병합

1. 병합 후 모델에 몇 개의 스타일을 추가할지를 「만들 스타일 수」에서 지정
2. 병합 전 모델의 스타일을 「각 모델의 스타일 가져오기」 버튼으로 가져오기
3. 어떤 스타일들로부터 새로운 스타일을 만들지를 아래 란에 입력
4. 「스타일 병합」을 클릭

### 스타일 벡터 혼합 방식

- 구조상 호환성 관계로, 스타일 벡터를 혼합하는 가중치는 가중합 이외의 경우 위의 「말하는 방식」과 같은 비율로 혼합됩니다. 예를 들어 「말하는 방식」이 0일 때는 모델 A만 사용됩니다.
- 가중합의 경우는 A, B, C의 계수에 따라 혼합됩니다.
"""

usual_md = """
`weight`를 아래 각 슬라이더에서 정하는 수치로 하면, 각 요소별로,
```
new_model = (1 - weight) * A + weight * B
```
로 병합됩니다.

즉, `weight = 0`일 때는 모델 A, `weight = 1`일 때는 모델 B가 됩니다.
"""

add_diff_md = """
`weight`를 아래 각 슬라이더에서 정하는 수치로 하면, 각 요소별로,
```
new_model = A + weight * (B - C)
```
로 병합됩니다.

일반 병합과 달리, **가중치를 1로 해도 A의 요소는 그대로 보존됩니다**.
"""

weighted_sum_md = """
모델의 계수를 각각 `a`, `b`, `c`로 하면, **모든 요소에 대해**,
```
new_model = a * A + b * B + c * C
```
로 병합됩니다.

## 팁

- A, B, C가 모두 일반 모델이고, 일반 모델을 만들고 싶은 경우 `a + b + c = 1`이 되도록 하는 것이 좋을 것 같습니다.
- `a + b + c = 0`으로 하면 (예: `A - B`) 화자성을 갖지 않는 널 모델을 만들 수 있어서, 「널 모델과의 합」으로 결과를 사용할 수 있습니다 (차분 병합의 재료 등으로).
- 다른 방법으로도 `a = 0.5, b = c = 0` 등으로 모델 A를 이상하게 작게 하거나 크게 하거나 음수로 하거나 할 수 있으므로, 실험에 사용해보세요.
"""

add_null_md = """
「널 모델」을 몇 개 모델의 가중합이면서 그 계수의 합이 0이 되는 것으로 정의합니다 (예: `C - D` 등).

그렇게 만든 널 모델 B와 일반 모델 A에 대해, `weight`를 아래 각 슬라이더에서 정하는 수치로 하면, 각 요소별로,
```
new_model = A + weight * B
```
로 병합됩니다.

일반 병합과 달리, **가중치를 1로 해도 A의 요소는 그대로 보존됩니다**.

실제로는 널 모델이 아닌 B에 대해서도 사용할 수 있지만, 그 경우 아마 음성이 정상적으로 생성되지 않는 모델이 될 것 같습니다. 하지만 혹시 뭔가에 쓸 수 있을지도 모릅니다.

속삭임에 대해 실험적으로 만든 널 모델을 [여기](https://huggingface.co/litagin/sbv2_null_models)에 두었습니다. 이를 `B`로 사용하면 임의의 모델을 어느 정도 속삭이는 모델로 변환할 수 있습니다.
"""

tts_md = f"""
## 2. 결과 테스트

병합 후 모델로 음성 합성을 수행합니다. 단, 기본적으로는 스타일이 `{DEFAULT_STYLE}`만 사용 가능하므로, 다른 스타일을 사용하고 싶은 경우 아래 「스타일 벡터 병합」을 수행해주세요.
"""


def method_change(x: str):
    assert x in [
        "usual",
        "add_diff",
        "weighted_sum",
        "add_null",
    ], f"Invalid method: {x}"
    # model_desc, c_col, model_a_coeff, model_b_coeff, model_c_coeff, weight_row, use_slerp_instead_of_lerp
    if x == "usual":
        return (
            gr.Markdown(usual_md),
            gr.Column(visible=False),
            gr.Number(visible=False),
            gr.Number(visible=False),
            gr.Number(visible=False),
            gr.Row(visible=True),
            gr.Checkbox(visible=True),
        )
    elif x == "add_diff":
        return (
            gr.Markdown(add_diff_md),
            gr.Column(visible=True),
            gr.Number(visible=False),
            gr.Number(visible=False),
            gr.Number(visible=False),
            gr.Row(visible=True),
            gr.Checkbox(visible=False),
        )
    elif x == "add_null":
        return (
            gr.Markdown(add_null_md),
            gr.Column(visible=False),
            gr.Number(visible=False),
            gr.Number(visible=False),
            gr.Number(visible=False),
            gr.Row(visible=True),
            gr.Checkbox(visible=False),
        )
    else:  # weighted_sum
        return (
            gr.Markdown(weighted_sum_md),
            gr.Column(visible=True),
            gr.Number(visible=True),
            gr.Number(visible=True),
            gr.Number(visible=True),
            gr.Row(visible=False),
            gr.Checkbox(visible=False),
        )


def create_merge_app(model_holder: TTSModelHolder) -> gr.Blocks:
    # ONNX 모델이 섞이지 않도록, 전달받은 TTSModelHolder의 인스턴스 변수를 사용해서 TTSModelHolder를 다시 만듭니다
    model_holder = TTSModelHolder(
        model_holder.root_dir,
        model_holder.device,
        model_holder.onnx_providers,
        ignore_onnx=True,
    )

    model_names = model_holder.model_names
    if len(model_names) == 0:
        logger.error(
            f"모델을 찾을 수 없습니다. {assets_root}에 모델을 배치해주세요."
        )
        with gr.Blocks() as app:
            gr.Markdown(
                f"오류: 모델을 찾을 수 없습니다. {assets_root}에 모델을 배치해주세요."
            )
        return app
    initial_id = 0
    initial_model_files = [
        str(f) for f in model_holder.model_files_dict[model_names[initial_id]]
    ]

    with gr.Blocks(theme=GRADIO_THEME) as app:
        gr.Markdown(
            "여러 Style-Bert-VITS2 모델에서 음색·말하는 방식·말하는 속도를 바꾸거나 혼합하거나 빼거나 해서 새로운 모델을 만들 수 있습니다."
        )
        with gr.Accordion(label="사용법", open=False):
            gr.Markdown(initial_md)
        method = gr.Radio(
            label="병합 방법",
            choices=[
                ("일반 병합", "usual"),
                ("차분 병합", "add_diff"),
                ("가중합", "weighted_sum"),
                ("널 모델 병합", "add_null"),
            ],
            value="usual",
        )
        with gr.Row():
            with gr.Column(scale=3):
                model_name_a = gr.Dropdown(
                    label="모델 A",
                    choices=model_names,
                    value=model_names[initial_id],
                )
                model_path_a = gr.Dropdown(
                    label="모델 파일",
                    choices=initial_model_files,
                    value=initial_model_files[0],
                )
                model_a_coeff = gr.Number(
                    label="모델 A의 계수",
                    value=1.0,
                    step=0.1,
                    visible=False,
                )
            with gr.Column(scale=3):
                model_name_b = gr.Dropdown(
                    label="모델 B",
                    choices=model_names,
                    value=model_names[initial_id],
                )
                model_path_b = gr.Dropdown(
                    label="모델 파일",
                    choices=initial_model_files,
                    value=initial_model_files[0],
                )
                model_b_coeff = gr.Number(
                    label="모델 B의 계수",
                    value=-1.0,
                    step=0.1,
                    visible=False,
                )
            with gr.Column(scale=3, visible=False) as c_col:
                model_name_c = gr.Dropdown(
                    label="모델 C",
                    choices=model_names,
                    value=model_names[initial_id],
                )
                model_path_c = gr.Dropdown(
                    label="모델 파일",
                    choices=initial_model_files,
                    value=initial_model_files[0],
                )
                model_c_coeff = gr.Number(
                    label="모델 C의 계수",
                    value=0.0,
                    step=0.1,
                    visible=False,
                )
            refresh_button = gr.Button("새로고침", scale=1, visible=True)
        method_desc = gr.Markdown(usual_md)
        with gr.Column(variant="panel"):
            new_name = gr.Textbox(label="새 모델명", placeholder="new_model")
            with gr.Row() as weight_row:
                voice_slider = gr.Slider(
                    label="음색",
                    value=0,
                    minimum=0,
                    maximum=1,
                    step=0.1,
                )
                voice_pitch_slider = gr.Slider(
                    label="음높이",
                    value=0,
                    minimum=0,
                    maximum=1,
                    step=0.1,
                )
                speech_style_slider = gr.Slider(
                    label="말하는 방식 (억양·감정 표현 등)",
                    value=0,
                    minimum=0,
                    maximum=1,
                    step=0.1,
                )
                tempo_slider = gr.Slider(
                    label="말하는 속도·리듬·템포",
                    value=0,
                    minimum=0,
                    maximum=1,
                    step=0.1,
                )
                use_slerp_instead_of_lerp = gr.Checkbox(
                    label="선형 보간 대신 구면 선형 보간 사용",
                    value=False,
                    visible=True,
                )
        with gr.Column(variant="panel"):
            gr.Markdown("## 1. 모델 파일 (safetensors) 병합")
            with gr.Row():
                model_merge_button = gr.Button(
                    "모델 파일 병합", variant="primary"
                )
                info_model_merge = gr.Textbox(label="정보")
        with gr.Column(variant="panel"):
            gr.Markdown(tts_md)
            text_input = gr.TextArea(
                label="텍스트", value="이것은 테스트입니다. 들리고 있나요?"
            )
            with gr.Row():
                with gr.Column():
                    style = gr.Dropdown(
                        label="스타일",
                        choices=[DEFAULT_STYLE],
                        value=DEFAULT_STYLE,
                    )
                    emotion_weight = gr.Slider(
                        minimum=0,
                        maximum=50,
                        value=1,
                        step=0.1,
                        label="스타일 강도",
                    )
                tts_button = gr.Button("음성 합성", variant="primary")
                tts_info = gr.Textbox(label="정보")
            audio_output = gr.Audio(label="결과")
        with gr.Column(variant="panel"):
            gr.Markdown(style_merge_md)
            style_a_list = gr.State([DEFAULT_STYLE])
            style_b_list = gr.State([DEFAULT_STYLE])
            style_c_list = gr.State([DEFAULT_STYLE])
            gr.Markdown("안녕하세요!")
            with gr.Row():
                style_count = gr.Number(label="만들 스타일 수", value=1, step=1)

                get_style_btn = gr.Button("각 모델의 스타일 가져오기", variant="primary")
            get_style_btn.click(
                get_triple_styles,
                inputs=[model_name_a, model_name_b, model_name_c],
                outputs=[style_a_list, style_b_list, style_c_list],
            )

            def join_names(*args):
                if all(arg == DEFAULT_STYLE for arg in args):
                    return DEFAULT_STYLE
                return "_".join(args)

            @gr.render(
                inputs=[
                    style_count,
                    style_a_list,
                    style_b_list,
                    style_c_list,
                    method,
                ]
            )
            def render_style(
                style_count, style_a_list, style_b_list, style_c_list, method
            ):
                a_components = []
                b_components = []
                c_components = []
                out_components = []
                if method in ["usual", "add_null"]:
                    for i in range(style_count):
                        with gr.Row():
                            style_a = gr.Dropdown(
                                label="모델 A의 스타일명",
                                key=f"style_a_{i}",
                                choices=style_a_list,
                                value=DEFAULT_STYLE,
                                interactive=i != 0,
                            )
                            style_b = gr.Dropdown(
                                label="모델 B의 스타일명",
                                key=f"style_b_{i}",
                                choices=style_b_list,
                                value=DEFAULT_STYLE,
                                interactive=i != 0,
                            )
                            style_out = gr.Textbox(
                                label="출력 스타일명",
                                key=f"style_out_{i}",
                                value=DEFAULT_STYLE,
                                interactive=i != 0,
                            )
                            style_a.change(
                                join_names,
                                inputs=[style_a, style_b],
                                outputs=[style_out],
                            )
                            style_b.change(
                                join_names,
                                inputs=[style_a, style_b],
                                outputs=[style_out],
                            )
                        a_components.append(style_a)
                        b_components.append(style_b)
                        out_components.append(style_out)
                    if method == "usual":

                        def _merge_usual(data):
                            style_tuple_list = [
                                (data[a], data[b], data[out])
                                for a, b, out in zip(
                                    a_components, b_components, out_components
                                )
                            ]
                            return merge_style_usual_gr(
                                data[model_name_a],
                                data[model_name_b],
                                data[speech_style_slider],
                                data[new_name],
                                style_tuple_list,
                            )

                        style_merge_btn.click(
                            _merge_usual,
                            inputs=set(
                                a_components
                                + b_components
                                + out_components
                                + [
                                    model_name_a,
                                    model_name_b,
                                    speech_style_slider,
                                    new_name,
                                ]
                            ),
                            outputs=[info_style_merge, style],
                        )
                    else:  # add_null

                        def _merge_add_null(data):
                            print("Method is add_null")
                            style_tuple_list = [
                                (data[a], data[b], data[out])
                                for a, b, out in zip(
                                    a_components, b_components, out_components
                                )
                            ]
                            return merge_style_add_null_gr(
                                data[model_name_a],
                                data[model_name_b],
                                data[speech_style_slider],
                                data[new_name],
                                style_tuple_list,
                            )

                        style_merge_btn.click(
                            _merge_add_null,
                            inputs=set(
                                a_components
                                + b_components
                                + out_components
                                + [
                                    model_name_a,
                                    model_name_b,
                                    speech_style_slider,
                                    new_name,
                                ]
                            ),
                            outputs=[info_style_merge, style],
                        )

                elif method in ["add_diff", "weighted_sum"]:
                    for i in range(style_count):
                        with gr.Row():
                            style_a = gr.Dropdown(
                                label="모델 A의 스타일명",
                                key=f"style_a_{i}",
                                choices=style_a_list,
                                value=DEFAULT_STYLE,
                                interactive=i != 0,
                            )
                            style_b = gr.Dropdown(
                                label="모델 B의 스타일명",
                                key=f"style_b_{i}",
                                choices=style_b_list,
                                value=DEFAULT_STYLE,
                                interactive=i != 0,
                            )
                            style_c = gr.Dropdown(
                                label="모델 C의 스타일명",
                                key=f"style_c_{i}",
                                choices=style_c_list,
                                value=DEFAULT_STYLE,
                                interactive=i != 0,
                            )
                            style_out = gr.Textbox(
                                label="출력 스타일명",
                                key=f"style_out_{i}",
                                value=DEFAULT_STYLE,
                                interactive=i != 0,
                            )
                            style_a.change(
                                join_names,
                                inputs=[style_a, style_b, style_c],
                                outputs=[style_out],
                            )
                            style_b.change(
                                join_names,
                                inputs=[style_a, style_b, style_c],
                                outputs=[style_out],
                            )
                            style_c.change(
                                join_names,
                                inputs=[style_a, style_b, style_c],
                                outputs=[style_out],
                            )

                        a_components.append(style_a)
                        b_components.append(style_b)
                        c_components.append(style_c)
                        out_components.append(style_out)
                    if method == "add_diff":

                        def _merge_add_diff(data):
                            style_tuple_list = [
                                (data[a], data[b], data[c], data[out])
                                for a, b, c, out in zip(
                                    a_components,
                                    b_components,
                                    c_components,
                                    out_components,
                                )
                            ]
                            return merge_style_add_diff_gr(
                                data[model_name_a],
                                data[model_name_b],
                                data[model_name_c],
                                data[speech_style_slider],
                                data[new_name],
                                style_tuple_list,
                            )

                        style_merge_btn.click(
                            _merge_add_diff,
                            inputs=set(
                                a_components
                                + b_components
                                + c_components
                                + out_components
                                + [
                                    model_name_a,
                                    model_name_b,
                                    model_name_c,
                                    speech_style_slider,
                                    new_name,
                                ]
                            ),
                            outputs=[info_style_merge, style],
                        )
                    else:  # weighted_sum

                        def _merge_weighted_sum(data):
                            style_tuple_list = [
                                (data[a], data[b], data[c], data[out])
                                for a, b, c, out in zip(
                                    a_components,
                                    b_components,
                                    c_components,
                                    out_components,
                                )
                            ]
                            return merge_style_weighted_sum_gr(
                                data[model_name_a],
                                data[model_name_b],
                                data[model_name_c],
                                data[model_a_coeff],
                                data[model_b_coeff],
                                data[model_c_coeff],
                                data[new_name],
                                style_tuple_list,
                            )

                        style_merge_btn.click(
                            _merge_weighted_sum,
                            inputs=set(
                                a_components
                                + b_components
                                + c_components
                                + out_components
                                + [
                                    model_name_a,
                                    model_name_b,
                                    model_name_c,
                                    model_a_coeff,
                                    model_b_coeff,
                                    model_c_coeff,
                                    new_name,
                                ]
                            ),
                            outputs=[info_style_merge, style],
                        )

            with gr.Row():
                add_btn = gr.Button("스타일 추가")
                del_btn = gr.Button("스타일 삭제")
            add_btn.click(
                lambda x: x + 1,
                inputs=[style_count],
                outputs=[style_count],
            )
            del_btn.click(
                lambda x: x - 1 if x > 1 else 1,
                inputs=[style_count],
                outputs=[style_count],
            )
            style_merge_btn = gr.Button("스타일 병합", variant="primary")

            info_style_merge = gr.Textbox(label="정보")

        method.change(
            method_change,
            inputs=[method],
            outputs=[
                method_desc,
                c_col,
                model_a_coeff,
                model_b_coeff,
                model_c_coeff,
                weight_row,
                use_slerp_instead_of_lerp,
            ],
        )
        model_name_a.change(
            model_holder.update_model_files_for_gradio,
            inputs=[model_name_a],
            outputs=[model_path_a],
        )
        model_name_b.change(
            model_holder.update_model_files_for_gradio,
            inputs=[model_name_b],
            outputs=[model_path_b],
        )
        model_name_c.change(
            model_holder.update_model_files_for_gradio,
            inputs=[model_name_c],
            outputs=[model_path_c],
        )

        refresh_button.click(
            lambda: update_three_model_names_dropdown(model_holder),
            outputs=[
                model_name_a,
                model_path_a,
                model_name_b,
                model_path_b,
                model_name_c,
                model_path_c,
            ],
        )

        model_merge_button.click(
            merge_models_gr,
            inputs=[
                model_path_a,
                model_path_b,
                model_path_c,
                model_a_coeff,
                model_b_coeff,
                model_c_coeff,
                method,
                new_name,
                voice_slider,
                voice_pitch_slider,
                speech_style_slider,
                tempo_slider,
                use_slerp_instead_of_lerp,
            ],
            outputs=[info_model_merge, style],
        )

        tts_button.click(
            simple_tts,
            inputs=[new_name, text_input, style, emotion_weight],
            outputs=[tts_info, audio_output],
        )

    return app


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_holder = TTSModelHolder(
        assets_root, device, torch_device_to_onnx_providers(device), ignore_onnx=True
    )
    app = create_merge_app(model_holder)
    app.launch(inbrowser=True)
