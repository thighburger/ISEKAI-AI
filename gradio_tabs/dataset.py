import gradio as gr

from style_bert_vits2.constants import GRADIO_THEME
from style_bert_vits2.logging import logger
from style_bert_vits2.utils.subprocess import run_script_with_log


def do_slice(
    model_name: str,
    min_sec: float,
    max_sec: float,
    min_silence_dur_ms: int,
    time_suffix: bool,
    input_dir: str,
):
    if model_name == "":
        return "Error: 모델명을 입력해주세요."
    logger.info("Start slicing...")
    cmd = [
        "slice.py",
        "--model_name",
        model_name,
        "--min_sec",
        str(min_sec),
        "--max_sec",
        str(max_sec),
        "--min_silence_dur_ms",
        str(min_silence_dur_ms),
    ]
    if time_suffix:
        cmd.append("--time_suffix")
    if input_dir != "":
        cmd += ["--input_dir", input_dir]
    # onnx 경고가 출력되므로 무시합니다
    success, message = run_script_with_log(cmd, ignore_warning=True)
    if not success:
        return f"Error: {message}"
    return "음성 슬라이싱이 완료되었습니다."


def do_transcribe(
    model_name,
    whisper_model,
    compute_type,
    language,
    initial_prompt,
    use_hf_whisper,
    batch_size,
    num_beams,
    hf_repo_id,
):
    if model_name == "":
        return "Error: 모델명을 입력해주세요."
    if hf_repo_id == "litagin/anime-whisper":
        logger.info(
            "litagin/anime-whisper는 초기 프롬프트를 지원하지 않으므로 무시됩니다."
        )
        initial_prompt = ""

    cmd = [
        "transcribe.py",
        "--model_name",
        model_name,
        "--model",
        whisper_model,
        "--compute_type",
        compute_type,
        "--language",
        language,
        "--initial_prompt",
        f'"{initial_prompt}"',
        "--num_beams",
        str(num_beams),
    ]
    if use_hf_whisper:
        cmd.append("--use_hf_whisper")
        cmd.extend(["--batch_size", str(batch_size)])
        if hf_repo_id != "openai/whisper":
            cmd.extend(["--hf_repo_id", hf_repo_id])
    success, message = run_script_with_log(cmd, ignore_warning=True)
    if not success:
        return f"Error: {message}. 에러 메시지가 비어있는 경우, 문제가 없을 가능성이 있으므로 전사 파일을 확인하고 문제없으면 무시하세요."
    return "음성 전사가 완료되었습니다."


how_to_md = """
Style-Bert-VITS2의 학습용 데이터셋을 생성하기 위한 도구입니다. 다음 2가지로 구성됩니다.

- 주어진 음성에서 적절한 길이의 발화 구간을 잘라내어 슬라이싱
- 음성에 대한 전사(문자 변환)

이 중 둘 다 사용해도 되고, 슬라이싱이 필요 없는 경우 후자만 사용해도 됩니다. **코퍼스 음원 등 이미 적절한 길이의 음성 파일이 있는 경우 슬라이싱은 불필요**합니다.

## 필요한 것

학습하고 싶은 음성이 들어있는 음성 파일 몇 개(형식은 wav 외에도 mp3 등 일반적인 음성 파일 형식이면 가능).
총 시간이 어느 정도는 있는 것이 좋을 수도 있음, 10분 정도로도 괜찮았다는 보고 있음. 단일 파일도 좋고 복수 파일도 좋음.

## 슬라이싱 사용법
1. `inputs` 폴더에 음성 파일을 모두 넣기 (스타일을 나누고 싶은 경우, 하위 폴더에 스타일별로 음성을 나누어 넣기)
2. `모델명`을 입력하고, 설정을 필요하면 조정한 후 `음성 슬라이싱` 버튼 누르기
3. 완성된 음성 파일들은 `Data/{모델명}/raw`에 저장됨

## 전사 사용법

1. `Data/{모델명}/raw`에 음성 파일이 들어있는지 확인 (바로 아래가 아니어도 됨)
2. 설정을 필요하면 조정하고 버튼 누르기
3. 전사 파일은 `Data/{모델명}/esd.list`에 저장됨

## 주의사항

- ~~너무 긴 시간(12-15초 정도보다 긴?) wav 파일은 학습에 사용되지 않는 것 같습니다. 또한 너무 짧아도 별로 좋지 않을 가능성도 있습니다.~~ 이 제한은 Ver 2.5에서 학습 시 "커스텀 배치 샘플러를 사용하지 않음"을 선택하면 없어집니다. 하지만 너무 긴 음성이 있으면 VRAM 소비량이 늘어나거나 불안정해질 수 있으므로, 적절한 길이로 슬라이싱하는 것을 권장합니다.
- 전사 결과를 얼마나 수정해야 하는지는 데이터셋에 따라 달라질 것 같습니다.
"""


def create_dataset_app() -> gr.Blocks:
    with gr.Blocks(theme=GRADIO_THEME) as app:
        gr.Markdown(
            "**이미 1파일당 2-12초 정도의 음성 파일 집합과 그 전사 데이터가 있는 경우, 이 탭을 사용하지 않고도 학습할 수 있습니다.**"
        )
        with gr.Accordion("사용법", open=False):
            gr.Markdown(how_to_md)
        model_name = gr.Textbox(
            label="모델명을 입력해주세요 (화자명으로도 사용됩니다)."
        )
        with gr.Accordion("음성 슬라이싱"):
            gr.Markdown(
                "**이미 적절한 길이의 음성 파일로 구성된 데이터가 있는 경우, 그 음성을 Data/{모델명}/raw에 넣으면 이 단계는 불필요합니다.**"
            )
            with gr.Row():
                with gr.Column():
                    input_dir = gr.Textbox(
                        label="원본 음성이 들어있는 폴더 경로",
                        value="inputs",
                        info="아래 폴더에 wav나 mp3 등의 파일을 넣어두세요",
                    )
                    min_sec = gr.Slider(
                        minimum=0,
                        maximum=10,
                        value=2,
                        step=0.5,
                        label="이 시간(초) 미만은 제거",
                    )
                    max_sec = gr.Slider(
                        minimum=0,
                        maximum=15,
                        value=12,
                        step=0.5,
                        label="이 시간(초) 이상은 제거",
                    )
                    min_silence_dur_ms = gr.Slider(
                        minimum=0,
                        maximum=2000,
                        value=700,
                        step=100,
                        label="무음으로 간주하여 구분할 최소 무음 길이(ms)",
                    )
                    time_suffix = gr.Checkbox(
                        value=False,
                        label="WAV 파일명 끝에 원본 파일의 시간 범위 추가",
                    )
                    slice_button = gr.Button("슬라이싱 실행")
                result1 = gr.Textbox(label="결과")
        with gr.Row():
            with gr.Column():
                use_hf_whisper = gr.Checkbox(
                    label="HuggingFace Whisper 사용 (속도 빠르지만 VRAM 많이 사용)",
                    value=False,
                )
                whisper_model = gr.Dropdown(
                    [
                        "large",
                        "large-v2",
                        "large-v3",
                    ],
                    label="Whisper 모델",
                    value="large-v3",
                    visible=True,
                )
                hf_repo_id = gr.Dropdown(
                    [
                        "openai/whisper-large-v3-turbo",
                        "openai/whisper-large-v3",
                        "openai/whisper-large-v2",
                        "kotoba-tech/kotoba-whisper-v2.1",
                        "litagin/anime-whisper",
                    ],
                    label="HuggingFace Whisper repo_id",
                    value="openai/whisper-large-v3-turbo",
                    visible=False,
                )
                compute_type = gr.Dropdown(
                    [
                        "int8",
                        "int8_float32",
                        "int8_float16",
                        "int8_bfloat16",
                        "int16",
                        "float16",
                        "bfloat16",
                        "float32",
                    ],
                    label="계산 정밀도",
                    value="bfloat16",
                    visible=True,
                )
                batch_size = gr.Slider(
                    minimum=1,
                    maximum=128,
                    value=16,
                    step=1,
                    label="배치 크기",
                    info="크게 하면 속도가 빨라지지만 VRAM을 많이 사용",
                    visible=False,
                )
                language = gr.Dropdown(["ja", "en", "zh"], value="ja", label="언어")
                initial_prompt = gr.Textbox(
                    label="초기 프롬프트",
                    value="안녕하세요. 괜찮으세요? 후훗, 저는... 잘 지내고 있어요!",
                    info="이렇게 전사해달라는 예문 (구두점 사용법, 웃음 표현, 고유명사 등)",
                )
                num_beams = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=1,
                    step=1,
                    label="빔 서치의 빔 수",
                    info="작을수록 속도 향상 (이전에는 5)",
                )
            transcribe_button = gr.Button("음성 전사")
            result2 = gr.Textbox(label="결과")
        slice_button.click(
            do_slice,
            inputs=[
                model_name,
                min_sec,
                max_sec,
                min_silence_dur_ms,
                time_suffix,
                input_dir,
            ],
            outputs=[result1],
        )
        transcribe_button.click(
            do_transcribe,
            inputs=[
                model_name,
                whisper_model,
                compute_type,
                language,
                initial_prompt,
                use_hf_whisper,
                batch_size,
                num_beams,
                hf_repo_id,
            ],
            outputs=[result2],
        )
        use_hf_whisper.change(
            lambda x: (
                gr.update(visible=not x),
                gr.update(visible=x),
                gr.update(visible=x),
                gr.update(visible=not x),
            ),
            inputs=[use_hf_whisper],
            outputs=[whisper_model, hf_repo_id, batch_size, compute_type],
        )

    return app


if __name__ == "__main__":
    app = create_dataset_app()
    app.launch(inbrowser=True)
