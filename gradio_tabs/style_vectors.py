"""
TODO:
import가 무거워서 WebUI 전체가 느려지고 있습니다. 해결 방법을 찾아야 합니다.
"""

import json
import shutil
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.manifold import TSNE
from umap import UMAP

from config import get_path_config
from default_style import save_styles_by_dirs
from style_bert_vits2.constants import DEFAULT_STYLE, GRADIO_THEME
from style_bert_vits2.logging import logger


path_config = get_path_config()
dataset_root = path_config.dataset_root
assets_root = path_config.assets_root

MAX_CLUSTER_NUM = 10
MAX_AUDIO_NUM = 10

tsne = TSNE(n_components=2, random_state=42, metric="cosine")
umap = UMAP(n_components=2, random_state=42, metric="cosine", n_jobs=1, min_dist=0.0)

wav_files: list[Path] = []
x = np.array([])
x_reduced = None
y_pred = np.array([])
mean = np.array([])
centroids = []


def load(model_name: str, reduction_method: str):
    global wav_files, x, x_reduced, mean
    wavs_dir = dataset_root / model_name / "wavs"
    style_vector_files = [f for f in wavs_dir.rglob("*.npy") if f.is_file()]
    # foo.wav.npy -> foo.wav
    wav_files = [f.with_suffix("") for f in style_vector_files]
    logger.info(f"Found {len(style_vector_files)} style vectors in {wavs_dir}")
    
    # 빈 배열 처리
    if len(style_vector_files) == 0:
        x = np.array([], dtype=np.float32).reshape(0, 256)  # 빈 배열이지만 올바른 형태로
        mean = np.zeros(256, dtype=np.float32)  # 기본 평균값
        x_reduced = None
        plt.figure(figsize=(6, 6))
        plt.text(0.5, 0.5, f"No style vectors found in {wavs_dir}\nPlease check the path.", 
                ha='center', va='center', transform=plt.gca().transAxes)
        return plt
    
    # 스타일 벡터 로드 및 데이터 타입 보장
    style_vectors = []
    for f in style_vector_files:
        vector = np.load(f)
        # float32로 변환하여 타입 일관성 보장
        if vector.dtype != np.float32:
            vector = vector.astype(np.float32)
        style_vectors.append(vector)
    
    x = np.array(style_vectors, dtype=np.float32)
    mean = np.mean(x, axis=0).astype(np.float32)
    
    # 차원 축소 처리
    try:
        if reduction_method == "t-SNE":
            x_reduced = tsne.fit_transform(x)
        elif reduction_method == "UMAP":
            x_reduced = umap.fit_transform(x)
        else:
            raise ValueError("Invalid reduction method")
        x_reduced = np.asarray(x_reduced, dtype=np.float32)
        
        plt.figure(figsize=(6, 6))
        plt.scatter(x_reduced[:, 0], x_reduced[:, 1])
        return plt
        
    except Exception as e:
        logger.error(f"Error during dimensionality reduction: {e}")
        x_reduced = None
        plt.figure(figsize=(6, 6))
        plt.text(0.5, 0.5, f"Error during {reduction_method}:\n{str(e)}", 
                ha='center', va='center', transform=plt.gca().transAxes)
        return plt


def do_clustering(n_clusters=4, method="KMeans"):
    global centroids, x_reduced, y_pred
    if method == "KMeans":
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        y_pred = model.fit_predict(x)
    elif method == "Agglomerative":
        model = AgglomerativeClustering(n_clusters=n_clusters)
        y_pred = model.fit_predict(x)
    elif method == "KMeans after reduction":
        assert x_reduced is not None
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        y_pred = model.fit_predict(x_reduced)
    elif method == "Agglomerative after reduction":
        assert x_reduced is not None
        model = AgglomerativeClustering(n_clusters=n_clusters)
        y_pred = model.fit_predict(x_reduced)
    else:
        raise ValueError("Invalid method")

    centroids = []
    for i in range(n_clusters):
        centroids.append(np.mean(x[y_pred == i], axis=0))

    return y_pred, centroids


def do_dbscan(eps=2.5, min_samples=15):
    global centroids, x_reduced, y_pred
    model = DBSCAN(eps=eps, min_samples=min_samples)
    assert x_reduced is not None
    y_pred = model.fit_predict(x_reduced)
    n_clusters = max(y_pred) + 1
    centroids = []
    for i in range(n_clusters):
        centroids.append(np.mean(x[y_pred == i], axis=0))
    return y_pred, centroids


def representative_wav_files(cluster_id, num_files=1):
    # y_pred의 중에서 cluster_index에 대한 메도이드를 찾습니다
    cluster_indices = np.where(y_pred == cluster_id)[0]
    cluster_vectors = x[cluster_indices]
    # 클러스터 내의 모든 벡터 간의 거리를 계산
    distances = pdist(cluster_vectors)
    distance_matrix = squareform(distances)

    # 각 벡터와 다른 모든 벡터와의 평균 거리를 계산
    mean_distances = distance_matrix.mean(axis=1)

    # 평균 거리가 가장 작은 순서대로 num_files개의 인덱스를 가져옵니다
    closest_indices = np.argsort(mean_distances)[:num_files]

    return cluster_indices[closest_indices]


def do_dbscan_gradio(eps=2.5, min_samples=15):
    global x_reduced, centroids

    y_pred, centroids = do_dbscan(eps, min_samples)

    assert x_reduced is not None

    cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(6, 6))
    for i in range(max(y_pred) + 1):
        plt.scatter(
            x_reduced[y_pred == i, 0],
            x_reduced[y_pred == i, 1],
            color=cmap(i),
            label=f"스타일 {i + 1}",
        )
    # Noise cluster (-1) is black
    plt.scatter(
        x_reduced[y_pred == -1, 0],
        x_reduced[y_pred == -1, 1],
        color="black",
        label="노이즈",
    )
    plt.legend()

    n_clusters = int(max(y_pred) + 1)

    if n_clusters > MAX_CLUSTER_NUM:
        # raise ValueError(f"The number of clusters is too large: {n_clusters}")
        return [
            plt,
            gr.Slider(maximum=MAX_CLUSTER_NUM),
            f"클러스터 수가 너무 많습니다. 매개변수를 조정해보세요: {n_clusters}",
        ] + [gr.Audio(visible=False)] * MAX_AUDIO_NUM

    elif n_clusters == 0:
        return [
            plt,
            gr.Slider(maximum=MAX_CLUSTER_NUM),
            "클러스터 수가 0입니다. 매개변수를 조정해보세요.",
        ] + [gr.Audio(visible=False)] * MAX_AUDIO_NUM

    return [plt, gr.Slider(maximum=n_clusters, value=1), n_clusters] + [
        gr.Audio(visible=False)
    ] * MAX_AUDIO_NUM


def representative_wav_files_gradio(cluster_id, num_files=1):
    cluster_id = cluster_id - 1  # UI에서는 1부터 시작하므로 0부터 시작하도록 합니다
    closest_indices = representative_wav_files(cluster_id, num_files)
    actual_num_files = len(closest_indices)  # 파일 수가 적을 때를 대비
    return [
        gr.Audio(wav_files[i], visible=True, label=str(wav_files[i]))
        for i in closest_indices
    ] + [gr.update(visible=False)] * (MAX_AUDIO_NUM - actual_num_files)


def do_clustering_gradio(n_clusters=4, method="KMeans"):
    global x_reduced, centroids
    y_pred, centroids = do_clustering(n_clusters, method)

    assert x_reduced is not None
    cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(6, 6))
    for i in range(n_clusters):
        plt.scatter(
            x_reduced[y_pred == i, 0],
            x_reduced[y_pred == i, 1],
            color=cmap(i),
            label=f"스타일 {i + 1}",
        )
    plt.legend()

    return [plt, gr.Slider(maximum=n_clusters, value=1)] + [
        gr.Audio(visible=False)
    ] * MAX_AUDIO_NUM


def save_style_vectors_from_clustering(model_name: str, style_names_str: str):
    """center와 centroids를 저장합니다"""
    result_dir = assets_root / model_name
    result_dir.mkdir(parents=True, exist_ok=True)
    style_vectors = np.stack([mean] + centroids)
    style_vector_path = result_dir / "style_vectors.npy"
    if style_vector_path.exists():
        logger.info(f"Backup {style_vector_path} to {style_vector_path}.bak")
        shutil.copy(style_vector_path, f"{style_vector_path}.bak")
    np.save(style_vector_path, style_vectors)
    logger.success(f"Saved style vectors to {style_vector_path}")

    # config.json 업데이트
    config_path = result_dir / "config.json"
    if not config_path.exists():
        return f"{config_path}가 존재하지 않습니다."
    style_names = [name.strip() for name in style_names_str.split(",")]
    style_name_list = [DEFAULT_STYLE] + style_names
    if len(style_name_list) != len(centroids) + 1:
        return f"스타일 수가 맞지 않습니다. `,`로 올바르게 {len(centroids)}개로 구분되어 있는지 확인하세요: {style_names_str}"
    if len(set(style_names)) != len(style_names):
        return "스타일 이름이 중복됩니다."

    logger.info(f"Backup {config_path} to {config_path}.bak")
    shutil.copy(config_path, f"{config_path}.bak")
    with open(config_path, encoding="utf-8") as f:
        json_dict = json.load(f)
    json_dict["data"]["num_styles"] = len(style_name_list)
    style_dict = {name: i for i, name in enumerate(style_name_list)}
    json_dict["data"]["style2id"] = style_dict
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(json_dict, f, indent=2, ensure_ascii=False)
    logger.success(f"Updated {config_path}")
    return f"성공!\n{style_vector_path}에 저장하고 {config_path}를 업데이트했습니다."


def save_style_vectors_from_files(
    model_name: str, audio_files_str: str, style_names_str: str
):
    """음성 파일에서 스타일 벡터를 생성하여 저장합니다"""
    global mean
    if len(x) == 0:
        return "오류: 스타일 벡터를 먼저 로드해주세요."
    mean = np.mean(x, axis=0)

    result_dir = assets_root / model_name
    result_dir.mkdir(parents=True, exist_ok=True)
    audio_files = [name.strip() for name in audio_files_str.split(",")]
    style_names = [name.strip() for name in style_names_str.split(",")]
    if len(audio_files) != len(style_names):
        return f"음성 파일과 스타일 이름의 수가 맞지 않습니다. `,`로 올바르게 {len(style_names)}개로 구분되어 있는지 확인하세요: {audio_files_str}와 {style_names_str}"
    style_name_list = [DEFAULT_STYLE] + style_names
    if len(set(style_names)) != len(style_names):
        return "스타일 이름이 중복됩니다."
    style_vectors = [mean]

    wavs_dir = dataset_root / model_name / "wavs"
    for audio_file in audio_files:
        path = wavs_dir / audio_file
        if not path.exists():
            return f"{path}가 존재하지 않습니다."
        style_vectors.append(np.load(f"{path}.npy"))
    style_vectors = np.stack(style_vectors)
    assert len(style_name_list) == len(style_vectors)
    style_vector_path = result_dir / "style_vectors.npy"
    if style_vector_path.exists():
        logger.info(f"Backup {style_vector_path} to {style_vector_path}.bak")
        shutil.copy(style_vector_path, f"{style_vector_path}.bak")
    np.save(style_vector_path, style_vectors)

    # config.json 업데이트
    config_path = result_dir / "config.json"
    if not config_path.exists():
        return f"{config_path}가 존재하지 않습니다."
    logger.info(f"Backup {config_path} to {config_path}.bak")
    shutil.copy(config_path, f"{config_path}.bak")

    with open(config_path, encoding="utf-8") as f:
        json_dict = json.load(f)
    json_dict["data"]["num_styles"] = len(style_name_list)
    style_dict = {name: i for i, name in enumerate(style_name_list)}
    json_dict["data"]["style2id"] = style_dict

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(json_dict, f, indent=2, ensure_ascii=False)
    return f"성공!\n{style_vector_path}에 저장하고 {config_path}를 업데이트했습니다."


def save_style_vectors_by_dirs(model_name: str, audio_dir_str: str):
    if model_name == "":
        return "모델명을 입력해주세요."
    if audio_dir_str == "":
        return "음성 파일이 들어있는 디렉토리를 입력해주세요."

    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing import cpu_count

    from tqdm import tqdm

    from style_bert_vits2.utils.stdout_wrapper import SAFE_STDOUT
    from style_gen import save_style_vector

    # First generate style vectors for each audio file

    audio_dir = Path(audio_dir_str)
    audio_suffixes = [".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"]
    audio_files = [f for f in audio_dir.rglob("*") if f.suffix in audio_suffixes]

    def process(file: Path):
        # f: `test.wav` -> search `test.wav.npy`
        if (file.with_name(file.name + ".npy")).exists():
            return file, None
        try:
            save_style_vector(str(file))
        except Exception as e:
            return file, e
        return file, None

    with ThreadPoolExecutor(max_workers=cpu_count() // 2) as executor:
        _ = list(
            tqdm(
                executor.map(
                    process,
                    audio_files,
                ),
                total=len(audio_files),
                file=SAFE_STDOUT,
                desc="Generating style vectors",
                dynamic_ncols=True,
            )
        )

    result_dir = assets_root / model_name
    config_path = result_dir / "config.json"
    if not config_path.exists():
        return f"{config_path}가 존재하지 않습니다."
    logger.info(f"Backup {config_path} to {config_path}.bak")
    shutil.copy(config_path, f"{config_path}.bak")

    style_vector_path = result_dir / "style_vectors.npy"
    if style_vector_path.exists():
        logger.info(f"Backup {style_vector_path} to {style_vector_path}.bak")
        shutil.copy(style_vector_path, f"{style_vector_path}.bak")
    save_styles_by_dirs(
        wav_dir=audio_dir,
        output_dir=result_dir,
        config_path=config_path,
        config_output_path=config_path,
    )
    return f"성공!\n{result_dir}에 스타일 벡터를 저장했습니다."


how_to_md = f"""
Style-Bert-VITS2에서 세밀한 스타일을 지정하여 음성 합성을 하려면, 모델마다 스타일 벡터 파일 `style_vectors.npy`를 생성해야 합니다.

다만, 학습 과정에서는 자동으로 평균 스타일 「{DEFAULT_STYLE}」과, (**Ver 2.5.0 이후부터는**) 음성을 서브폴더로 나누어 둔 경우 그 서브폴더별 스타일이 저장됩니다.

## 방법

- 방법0: 음성을 만들고 싶은 스타일별 서브폴더로 나누어, 그 폴더별로 스타일 벡터를 생성
- 방법1: 음성 파일을 자동으로 스타일별로 분류하고, 각 스타일의 평균을 구해 저장
- 방법2: 스타일을 대표하는 음성 파일을 수동으로 선택하고, 그 음성의 스타일 벡터를 저장
- 방법3: 직접 더 세밀하게 조정해서 만들기 (JVNV 코퍼스 등, 원래 스타일 라벨 등이 사용 가능한 경우 이것이 좋을 수 있음)
"""

method0 = """
음성을 스타일별로 서브폴더를 만들어, 그 안에 음성 파일을 넣어주세요.

**주의사항**

- Ver 2.5.0 이후에는 `inputs/` 폴더나 `raw/` 폴더에 서브디렉토리로 나누어 음성 파일을 넣기만 하면 스타일 벡터가 자동으로 생성되므로, 이 과정은 불필요합니다.
- 그 이전 버전으로 학습한 모델에 새로 스타일 벡터를 추가하고 싶거나, 학습에 사용한 것과는 다른 음성으로 스타일 벡터를 생성하고 싶은 경우에 사용합니다.
- 학습과의 일관성을 위해, **현재 학습 중이거나 앞으로 학습할 예정이 있다면**, 음성 파일은 `Data/{모델명}/wavs` 폴더가 아닌 **새로운 별도 디렉토리에 저장해주세요**.

예:

```bash
audio_dir
├── style1
│   ├── audio1.wav
│   ├── audio2.wav
│   └── ...
├── style2
│   ├── audio1.wav
│   ├── audio2.wav
│   └── ...
└── ...
```
"""

method1 = f"""
학습 시 추출한 스타일 벡터를 로드하여, 시각화를 보면서 스타일을 분류해 나갑니다.

절차:
1. 그래프 살펴보기
2. 스타일 수 결정하기 (평균 스타일 제외)
3. 스타일 분류를 실행하고 결과 확인하기
4. 스타일 이름을 정하고 저장하기

상세: 스타일 벡터(256차원)들을 적절한 알고리즘으로 클러스터링하여, 각 클러스터의 중심 벡터(와 전체 평균 벡터)를 저장합니다.

평균 스타일 ({DEFAULT_STYLE})은 자동으로 저장됩니다.
"""

dbscan_md = """
DBSCAN이라는 방법으로 스타일 분류를 실행합니다.
이 방법이 방법1보다 특징이 뚜렷한 것만을 추출할 수 있어서, 더 좋은 스타일 벡터를 만들 수 있을지도 모릅니다.
다만 사전에 스타일 수를 지정할 수는 없습니다.

매개변수:
- eps: 이 값보다 가까운 점들을 계속 연결하여 같은 스타일로 분류합니다. 작을수록 스타일 수가 증가하고, 클수록 스타일 수가 감소하는 경향이 있습니다.
- min_samples: 어떤 점을 스타일의 핵심 점으로 간주하기 위해 필요한 근접 점의 수입니다. 작을수록 스타일 수가 증가하고, 클수록 스타일 수가 감소하는 경향이 있습니다.

UMAP의 경우 eps는 0.3 정도, t-SNE의 경우 2.5 정도가 좋을 것 같습니다. min_samples는 데이터 수에 따라 달라지므로 여러 값을 시도해보세요.

상세:
https://ko.wikipedia.org/wiki/DBSCAN
"""


def create_style_vectors_app():
    with gr.Blocks(theme=GRADIO_THEME) as app:
        with gr.Accordion("사용법", open=False):
            gr.Markdown(how_to_md)
        model_name = gr.Textbox(placeholder="your_model_name", label="모델명")
        with gr.Tab("방법0: 서브폴더별로 스타일 벡터 생성"):
            gr.Markdown(method0)
            audio_dir = gr.Textbox(
                placeholder="path/to/audio_dir",
                label="음성이 들어있는 폴더",
                info="음성 파일을 스타일별로 서브폴더에 나누어 저장해주세요.",
            )
            method0_btn = gr.Button("스타일 벡터 생성", variant="primary")
            method0_info = gr.Textbox(label="결과")
            method0_btn.click(
                save_style_vectors_by_dirs,
                inputs=[model_name, audio_dir],
                outputs=[method0_info],
            )
        with gr.Tab("기타 방법"):
            with gr.Row():
                reduction_method = gr.Radio(
                    choices=["UMAP", "t-SNE"],
                    label="차원 축소 방법",
                    info="v 1.3 이전에는 t-SNE였지만 UMAP이 더 좋을 가능성도 있습니다.",
                    value="UMAP",
                )
                load_button = gr.Button("스타일 벡터 로드", variant="primary")
            output = gr.Plot(label="음성 스타일 시각화")
            load_button.click(
                load, inputs=[model_name, reduction_method], outputs=[output]
            )
            with gr.Tab("방법1: 자동 스타일 분류"):
                with gr.Tab("스타일 분류1"):
                    n_clusters = gr.Slider(
                        minimum=2,
                        maximum=10,
                        step=1,
                        value=4,
                        label="생성할 스타일 수 (평균 스타일 제외)",
                        info="위 그래프를 보면서 스타일 수를 시행착오로 조정해보세요.",
                    )
                    c_method = gr.Radio(
                        choices=[
                            "Agglomerative after reduction",
                            "KMeans after reduction",
                            "Agglomerative",
                            "KMeans",
                        ],
                        label="알고리즘",
                        info="분류(클러스터링) 알고리즘을 선택합니다. 여러 가지를 시도해보세요.",
                        value="Agglomerative after reduction",
                    )
                    c_button = gr.Button("스타일 분류 실행")
                with gr.Tab("스타일 분류2: DBSCAN"):
                    gr.Markdown(dbscan_md)
                    eps = gr.Slider(
                        minimum=0.1,
                        maximum=10,
                        step=0.01,
                        value=0.3,
                        label="eps",
                    )
                    min_samples = gr.Slider(
                        minimum=1,
                        maximum=50,
                        step=1,
                        value=15,
                        label="min_samples",
                    )
                    with gr.Row():
                        dbscan_button = gr.Button("스타일 분류 실행")
                        num_styles_result = gr.Textbox(label="스타일 수")
                gr.Markdown("스타일 분류 결과")
                gr.Markdown(
                    "주의: 원래 256차원인 것을 2차원으로 줄인 것이므로, 정확한 벡터의 위치 관계는 아닙니다."
                )
                with gr.Row():
                    gr_plot = gr.Plot()
                    with gr.Column():
                        with gr.Row():
                            cluster_index = gr.Slider(
                                minimum=1,
                                maximum=MAX_CLUSTER_NUM,
                                step=1,
                                value=1,
                                label="스타일 번호",
                                info="선택한 스타일의 대표 음성을 표시합니다.",
                            )
                            num_files = gr.Slider(
                                minimum=1,
                                maximum=MAX_AUDIO_NUM,
                                step=1,
                                value=5,
                                label="표시할 대표 음성 수",
                            )
                            get_audios_button = gr.Button("대표 음성 가져오기")
                        with gr.Row():
                            audio_list = []
                            for i in range(MAX_AUDIO_NUM):
                                audio_list.append(
                                    gr.Audio(visible=False, show_label=True)
                                )
                    c_button.click(
                        do_clustering_gradio,
                        inputs=[n_clusters, c_method],
                        outputs=[gr_plot, cluster_index] + audio_list,
                    )
                    dbscan_button.click(
                        do_dbscan_gradio,
                        inputs=[eps, min_samples],
                        outputs=[gr_plot, cluster_index, num_styles_result]
                        + audio_list,
                    )
                    get_audios_button.click(
                        representative_wav_files_gradio,
                        inputs=[cluster_index, num_files],
                        outputs=audio_list,
                    )
                gr.Markdown("결과가 만족스러우면 저장합니다.")
                style_names = gr.Textbox(
                    "화남, 슬픔, 기쁨",
                    label="스타일 이름",
                    info=f"스타일 이름을 `,`로 구분하여 입력해주세요 (한국어 가능). 예: `화남, 슬픔, 기쁨` 또는 `Angry, Sad, Happy` 등. 평균 음성은 {DEFAULT_STYLE}로 자동 저장됩니다.",
                )
                with gr.Row():
                    save_button1 = gr.Button(
                        "스타일 벡터 저장", variant="primary"
                    )
                    info2 = gr.Textbox(label="저장 결과")

                save_button1.click(
                    save_style_vectors_from_clustering,
                    inputs=[model_name, style_names],
                    outputs=[info2],
                )
            with gr.Tab("방법2: 수동 스타일 선택"):
                gr.Markdown(
                    "아래 텍스트 필드에 각 스타일의 대표 음성 파일명을 `,`로 구분하여, 그 옆에 해당하는 스타일 이름을 `,`로 구분하여 입력해주세요."
                )
                gr.Markdown("예: `angry.wav, sad.wav, happy.wav`와 `화남, 슬픔, 기쁨`")
                gr.Markdown(
                    f"주의: {DEFAULT_STYLE} 스타일은 자동으로 저장됩니다. 수동으로는 {DEFAULT_STYLE}라는 이름의 스타일을 지정하지 마세요."
                )
                with gr.Row():
                    audio_files_text = gr.Textbox(
                        label="음성 파일명",
                        placeholder="angry.wav, sad.wav, happy.wav",
                    )
                    style_names_text = gr.Textbox(
                        label="스타일 이름", placeholder="화남, 슬픔, 기쁨"
                    )
                with gr.Row():
                    save_button2 = gr.Button(
                        "스타일 벡터 저장", variant="primary"
                    )
                    info2 = gr.Textbox(label="저장 결과")
                    save_button2.click(
                        save_style_vectors_from_files,
                        inputs=[model_name, audio_files_text, style_names_text],
                        outputs=[info2],
                    )

    return app


if __name__ == "__main__":
    app = create_style_vectors_app()
    app.launch(inbrowser=True)
