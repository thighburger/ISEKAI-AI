import datetime
import json
from pathlib import Path
from typing import Optional

import gradio as gr

from style_bert_vits2.constants import (
    DEFAULT_ASSIST_TEXT_WEIGHT,
    DEFAULT_LENGTH,
    DEFAULT_LINE_SPLIT,
    DEFAULT_NOISE,
    DEFAULT_NOISEW,
    DEFAULT_SDP_RATIO,
    DEFAULT_SPLIT_INTERVAL,
    DEFAULT_STYLE,
    DEFAULT_STYLE_WEIGHT,
    GRADIO_THEME,
    Languages,
)
from style_bert_vits2.logging import logger
from style_bert_vits2.nlp import InvalidToneError
from style_bert_vits2.nlp.japanese import pyopenjtalk_worker as pyopenjtalk
from style_bert_vits2.nlp.japanese.g2p_utils import g2kata_tone, kata_tone2phone_tone
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.tts_model import NullModelParam, TTSModelHolder
from style_bert_vits2.utils import torch_device_to_onnx_providers


# pyopenjtalk_worker를 시작
## pyopenjtalk_worker는 TCP 소켓 서버이므로 여기서 시작합니다
try:
    pyopenjtalk.initialize_worker()
    print("pyopenjtalk worker initialized in inference tab")
except Exception as e:
    print(f"Warning: pyopenjtalk worker initialization failed in inference tab: {e}")
    print("App will continue without worker (using direct pyopenjtalk)")

# Web UI での学習時の無駄な GPU VRAM 消費を避けるため、あえてここでは BERT モデルの事前ロードを行わない
# データセットの BERT 特徴量は事前に bert_gen.py により抽出されているため、学習時に BERT モデルをロードしておく必要はない
# BERT モデルの事前ロードは「ロード」ボタン押下時に実行される TTSModelHolder.get_model_for_gradio() 内で行われる
# Web UI での学習時、音声合成タブの「ロード」ボタンを押さなければ、BERT モデルが VRAM にロードされていない状態で学習を開始できる

languages = [lang.value for lang in Languages]

initial_text = "100てんまんてんです ちちもははもおもしろくてだいすきです ずっといっしょがいいです"

examples = [
    [initial_text, "JP"],
    [
        """당신이 그런 말을 하다니, 저는 정말 기뻐요.
당신이 그런 말을 하다니, 저는 정말 화가 나요.
당신이 그런 말을 하다니, 저는 정말 놀라요.
당신이 그런 말을 하다니, 저는 정말 슬퍼요.""",
        "JP",
    ],
    [  # 고백 대사 예시
        """저는 오랫동안 당신을 지켜봐왔어요. 당신의 미소, 친절함, 강인함에 마음이 끌렸답니다.
친구로 지내면서, 당신이 점점 특별한 존재가 되어가는 걸 느꼈어요.
음, 저는 당신을 좋아해요! 괜찮으시다면, 저와 사귀어주시겠어요?""",
        "JP",
    ],
    [  # 나쓰메 소세키 『나는 고양이로소이다』
        """나는 고양이다. 이름은 아직 없다.
어디서 태어났는지 도무지 짐작이 가지 않는다. 어쨌든 어둡고 축축한 곳에서 야옹야옹 울고 있었던 것만은 기억하고 있다.
나는 여기서 처음으로 인간이라는 것을 보았다. 그런데 나중에 들으니, 그것は 서생이라는, 인간 중에서도 가장 사악한 종족이었다고 한다.
이 서생이라는 것은 때때로 우리를 잡아서 삶아 먹는다는 이야기다.""",
        "JP",
    ],
    [  # 가지이 모토지로 『벚꽃 나무 아래에는』
        """벚꽃 나무 아래에는 시체가 묻혀 있다! 이것은 믿어도 되는 일이야.
왜냐하면, 벚꽃이 그토록 아름답게 피는 것은 믿을 수 없는 일이 아닌가. 나는 그 아름다움을 믿을 수 없어서, 이틀 사흘 불안했었다.
하지만 이제, 드디어 알 때가 왔다. 벚꽃 나무 아래에는 시체가 묻혀 있다. 이것은 믿어도 되는 일이다.""",
        "JP",
    ],
    [  # 감정을 표현하는 대사 예시
        """야호! 시험에서 만점 받았어! 정말 기뻐요!
왜 내 의견을 무시하는 거예요? 용서할 수 없어요! 짜증나요! 당신 같은 사람은 사라져버렸으면 좋겠어요.
아하하하! 이 만화 정말 웃겨요, 이것 좀 보세요, 후후후, 아하하.
당신이 없어져서, 저는 혼자가 되었고, 울고 싶을 정도로 슬퍼요.""",
        "JP",
    ],
    [  # 정중한 버전
        """해냈어요! 시험에서 만점을 받았습니다! 정말 기뻐요!
왜 제 의견을 무시하시는 건가요? 용서할 수 없습니다! 짜증납니다! 당신은 사라져주세요.
아하하하! 이 만화 정말 웃겨요, 이것 좀 보세요, 후후후, 아하하.
당신이 없어져서, 저는 혼자가 되었고, 울고 싶을 정도로 슬픕니다.""",
        "JP",
    ],
    [  # 음성합성 설명 문장
        """음성합성은 기계학습을 활용하여 텍스트로부터 사람의 목소리를 재현하는 기술입니다. 이 기술은 언어의 구조를 분석하고, 그것을 바탕으로 음성을 생성합니다.
이 분야의 최신 연구 성과를 사용하면, 더욱 자연스럽고 표현력이 풍부한 음성 생성이 가능합니다. 딥러닝의 응용으로 감정이나 억양을 포함한 음성의 미묘한 변화도 재현할 수 있습니다.""",
        "JP",
    ],
    [
        "음성합성은 인공적으로 인간의 음성을 생산하는 것입니다. 이 목적으로 사용되는 컴퓨터 시스템을 음성합성기라고 하며, 소프트웨어 또는 하드웨어 제품으로 구현될 수 있습니다.",
        "EN",
    ],
    [
        "语音合成是人工制造人类语音。用于此目的的计算机系统称为语音合成器，可以通过软件或硬件产品实现。",
        "ZH",
    ],
]

initial_md = """
- Ver 2.5에서 추가된 기본 [`koharune-ami`（코하루네 아미）모델](https://huggingface.co/litagin/sbv2_koharune_ami)과 [`amitaro`（아미타로）모델](https://huggingface.co/litagin/sbv2_amitaro)은 [아미타로의 음성 소재 공방](https://amitaro.net/)에서 공개된 코퍼스 음원·라이브 방송 음성을 이용하여 사전에 허가를 받고 학습한 모델입니다. 아래의 **이용약관을 반드시 읽고** 사용해주세요.

- Ver 2.5 업데이트 후에 위 모델을 다운로드하려면, `Initialize.bat`을 더블클릭하거나, 수동으로 다운로드하여 `model_assets` 디렉토리에 배치해주세요.

- Ver 2.3에서 추가된 **에디터 버전**이 실제로 읽어주게 하는 데는 더 사용하기 쉬울 수 있습니다. `Editor.bat` 또는 `python server_editor.py --inbrowser`로 시작할 수 있습니다.
"""

terms_of_use_md = """
## 이용약관 및 기본 모델 라이선스

최신 이용약관은 [여기](https://github.com/litagin02/Style-Bert-VITS2/blob/master/docs/TERMS_OF_USE.md)를 참조해주세요. 항상 최신 내용이 적용됩니다.

Style-Bert-VITS2를 사용할 때는 다음 사항을 지켜주시기 바랍니다. 모델 이용약관 이전 부분은 '부탁'이며, 강제력은 없고 Style-Bert-VITS2의 이용약관은 아닙니다. 따라서 [저장소 라이선스](https://github.com/litagin02/Style-Bert-VITS2#license)와 모순되지 않으며, 저장소 이용 시에는 항상 저장소 라이선스만이 구속력을 갖습니다.

### 하지 말아야 할 것

다음 목적으로의 이용은 Style-Bert-VITS2를 사용하지 말아주세요.

- 법률에 위반되는 목적
- 정치적 목적 (본가 Bert-VITS2에서 금지되어 있습니다)
- 타인을 해치는 목적  
- 사칭·딥페이크 제작 목적

### 지켜야 할 것

- Style-Bert-VITS2를 이용할 때는 사용하는 모델의 이용약관·라이선스를 반드시 확인하고, 존재하는 경우 그에 따라주세요.
- 소스코드를 이용할 때는 [저장소 라이선스](https://github.com/litagin02/Style-Bert-VITS2#license)에 따라주세요.

다음은 기본으로 포함된 모델의 라이선스입니다.

### JVNV 코퍼스 (jvnv-F1-jp, jvnv-F2-jp, jvnv-M1-jp, jvnv-M2-jp)

- [JVNV 코퍼스](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus)의 라이선스는 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.ja)이므로, 이를 계승합니다.

### 코하루네 아미 (koharune-ami) / 아미타로 (amitaro)

[아미타로의 음성 소재 공방 규약](https://amitaro.net/voice/voice_rule/)과 [아미타로의 라이브 방송 음성·이용약관](https://amitaro.net/voice/livevoice/#index_id6)을 모두 지켜야 합니다. 특히 다음 사항을 준수해주세요 (규약을 지키면 상업적·비상업적 무관하게 이용 가능합니다):

#### 금지사항

- 연령 제한이 있는 작품·용도로의 사용
- 신흥종교·정치·다단계 등에 깊이 관련된 작품·용도
- 특정 단체나 개인, 국가를 비방하는 작품·용도
- 생성된 음성을 아미타로 본인의 목소리로 취급하는 것
- 생성된 음성을 아미타로 이외의 사람 목소리로 취급하는 것

#### 크레딧 표기

생성 음성을 공개할 때는 (매체 불문) 반드시 알기 쉬운 곳에 `아미타로의 음성 소재 공방 (https://amitaro.net/)`의 목소리를 바탕으로 한 음성 모델을 사용하고 있음을 알 수 있는 크레딧 표기를 기재해주세요.

크레딧 표기 예:
- `Style-BertVITS2 모델: 코하루네 아미, 아미타로의 음성 소재 공방 (https://amitaro.net/)`
- `Style-BertVITS2 모델: 아미타로, 아미타로의 음성 소재 공방 (https://amitaro.net/)`

#### 모델 병합

모델 병합에 관해서는 [아미타로의 음성 소재 공방 FAQ 답변](https://amitaro.net/voice/faq/#index_id17)을 준수해주세요:
- 본 모델을 다른 모델과 병합할 수 있는 것은 그 다른 모델 제작 시 학습에 사용된 목소리의 권리자가 허락한 경우에 한함
- 아미타로 목소리의 특징이 남아있는 경우 (병합 비율이 25% 이상인 경우)는 그 이용이 [아미타로의 음성 소재 공방 규약](https://amitaro.net/voice/voice_rule/) 범위 내로 한정되며, 해당 모델에 대해서도 이 규약이 적용됨
"""

how_to_md = """
아래와 같이 `model_assets` 디렉토리 안에 모델 파일들을 배치해주세요.
```
model_assets
├── your_model
│   ├── config.json
│   ├── your_model_file1.safetensors
│   ├── your_model_file2.safetensors
│   ├── ...
│   └── style_vectors.npy
└── another_model
    ├── ...
```
각 모델에는 다음 파일들이 필요합니다:
- `config.json`: 학습 시 설정 파일
- `*.safetensors`: 학습된 모델 파일 (1개 이상 필요, 복수 가능)
- `style_vectors.npy`: 스타일 벡터 파일

위 2개는 `Train.bat`으로 학습하면 자동으로 올바른 위치에 저장됩니다. `style_vectors.npy`는 `StyleVectors.bat`을 실행하여 지시에 따라 생성해주세요.
"""

style_md = f"""
- 프리셋 또는 음성 파일에서 읽기 음색, 감정, 스타일 등을 제어할 수 있습니다.
- 기본 {DEFAULT_STYLE}에서도 충분히 읽기 문장에 맞는 감정으로 감정적으로 읽을 수 있습니다. 이 스타일 제어는 그것을 가중치로 덮어쓰는 느낌입니다.
- 강도를 너무 크게 하면 발음이 이상해지거나 목소리가 나오지 않거나 붕괴할 수 있습니다.
- 어느 정도 강도가 좋은지는 모델이나 스타일에 따라 다릅니다.
- 음성 파일을 입력하는 경우 학습 데이터와 유사한 음색의 화자(특히 동일한 성별)가 아니면 좋은 효과가 나오지 않을 수 있습니다.
"""
voice_keys = ["dec"]
voice_pitch_keys = ["flow"]
speech_style_keys = ["enc_p"]
tempo_keys = ["sdp", "dp"]


def make_interactive():
    return gr.update(interactive=True, value="음성 합성")


def make_non_interactive():
    return gr.update(interactive=False, value="음성 합성 (모델을 로드해주세요)")


def gr_util(item):
    if item == "프리셋에서 선택":
        return (gr.update(visible=True), gr.Audio(visible=False, value=None))
    else:
        return (gr.update(visible=False), gr.update(visible=True))


null_models_frame = 0


def change_null_model_row(
    null_model_index: int,
    null_model_name: str,
    null_model_path: str,
    null_voice_weights: float,
    null_voice_pitch_weights: float,
    null_speech_style_weights: float,
    null_tempo_weights: float,
    null_models: dict[int, NullModelParam],
):
    null_models[null_model_index] = NullModelParam(
        name=null_model_name,
        path=Path(null_model_path),
        weight=null_voice_weights,
        pitch=null_voice_pitch_weights,
        style=null_speech_style_weights,
        tempo=null_tempo_weights,
    )
    if len(null_models) > null_models_frame:
        keys_to_keep = list(range(null_models_frame))
        result = {k: null_models[k] for k in keys_to_keep}
    else:
        result = null_models
    return result, True


def create_inference_app(model_holder: TTSModelHolder) -> gr.Blocks:
    def tts_fn(
        model_name,
        model_path,
        text,
        language,
        reference_audio_path,
        sdp_ratio,
        noise_scale,
        noise_scale_w,
        length_scale,
        line_split,
        split_interval,
        assist_text,
        assist_text_weight,
        use_assist_text,
        style,
        style_weight,
        kata_tone_json_str,
        use_tone,
        speaker,
        pitch_scale,
        intonation_scale,
        null_models: dict[int, NullModelParam],
        force_reload_model: bool,
    ):
        model_holder.get_model(model_name, model_path)
        assert model_holder.current_model is not None
        logger.debug(f"Null models setting: {null_models}")

        wrong_tone_message = ""
        kata_tone: Optional[list[tuple[str, int]]] = None
        if use_tone and kata_tone_json_str != "":
            if language != "JP":
                logger.warning("Only Japanese is supported for tone generation.")
                wrong_tone_message = "악센트 지정은 현재 일본어만 지원됩니다."
            if line_split:
                logger.warning("Tone generation is not supported for line split.")
                wrong_tone_message = (
                    "악센트 지정은 줄바꿈으로 나누어 생성하지 않는 경우에만 지원됩니다."
                )
            try:
                kata_tone = []
                json_data = json.loads(kata_tone_json_str)
                # tuple을 사용하도록 변환
                for kana, tone in json_data:
                    assert isinstance(kana, str) and tone in (0, 1), f"{kana}, {tone}"
                    kata_tone.append((kana, tone))
            except Exception as e:
                logger.warning(f"Error occurred when parsing kana_tone_json: {e}")
                wrong_tone_message = f"악센트 지정이 잘못되었습니다: {e}"
                kata_tone = None

        # tone은 실제로 음성 합성에 대입될 때만 not None이 됩니다.
        tone: Optional[list[int]] = None
        if kata_tone is not None:
            phone_tone = kata_tone2phone_tone(kata_tone)
            tone = [t for _, t in phone_tone]

        speaker_id = model_holder.current_model.spk2id[speaker]

        start_time = datetime.datetime.now()

        try:
            sr, audio = model_holder.current_model.infer(
                text=text,
                language=language,
                reference_audio_path=reference_audio_path,
                sdp_ratio=sdp_ratio,
                noise=noise_scale,
                noise_w=noise_scale_w,
                length=length_scale,
                line_split=line_split,
                split_interval=split_interval,
                assist_text=assist_text,
                assist_text_weight=assist_text_weight,
                use_assist_text=use_assist_text,
                style=style,
                style_weight=style_weight,
                given_tone=tone,
                speaker_id=speaker_id,
                pitch_scale=pitch_scale,
                intonation_scale=intonation_scale,
                null_model_params=null_models,
                force_reload_model=force_reload_model,
            )
        except InvalidToneError as e:
            logger.error(f"Tone error: {e}")
            return f"Error: 악센트 지정이 잘못되었습니다:\n{e}", None, kata_tone_json_str
        except ValueError as e:
            logger.error(f"Value error: {e}")
            return f"Error: {e}", None, kata_tone_json_str

        end_time = datetime.datetime.now()
        duration = (end_time - start_time).total_seconds()

        if tone is None and language == "JP":
            # 악센트 지정에 사용할 수 있도록 악센트 정보를 반환합니다.
            norm_text = normalize_text(text)
            kata_tone = g2kata_tone(norm_text)
            kata_tone_json_str = json.dumps(kata_tone, ensure_ascii=False)
        elif tone is None:
            kata_tone_json_str = ""
        message = f"성공, 시간: {duration} 초."
        if wrong_tone_message != "":
            message = wrong_tone_message + "\n" + message
        return message, (sr, audio), kata_tone_json_str, False

    def get_model_files(model_name: str):
        return [str(f) for f in model_holder.model_files_dict[model_name]]

    model_names = model_holder.model_names
    if len(model_names) == 0:
        logger.error(
            f"모델이 발견되지 않았습니다. {model_holder.root_dir}에 모델을 배치해주세요."
        )
        with gr.Blocks() as app:
            gr.Markdown(
                f"Error: 모델이 발견되지 않았습니다. {model_holder.root_dir}에 모델을 배치해주세요."
            )
        return app
    initial_id = 0
    initial_pth_files = get_model_files(model_names[initial_id])

    with gr.Blocks(theme=GRADIO_THEME) as app:
        gr.Markdown(initial_md)
        gr.Markdown(terms_of_use_md)
        null_models = gr.State({})
        force_reload_model = gr.State(False)
        with gr.Accordion(label="사용법", open=False):
            gr.Markdown(how_to_md)
        with gr.Row():
            with gr.Column():
                with gr.Row():
                    with gr.Column(scale=3):
                        model_name = gr.Dropdown(
                            label="모델 목록",
                            choices=model_names,
                            value=model_names[initial_id],
                        )
                        model_path = gr.Dropdown(
                            label="모델 파일",
                            choices=initial_pth_files,
                            value=initial_pth_files[0],
                        )
                    refresh_button = gr.Button("새로고침", scale=1, visible=True)
                    load_button = gr.Button("로드", scale=1, variant="primary")
                text_input = gr.TextArea(label="텍스트", value=initial_text)
                pitch_scale = gr.Slider(
                    minimum=0.8,
                    maximum=1.5,
                    value=1,
                    step=0.05,
                    label="음높이(1이외에는 음질 저하)",
                )
                intonation_scale = gr.Slider(
                    minimum=0,
                    maximum=2,
                    value=1,
                    step=0.1,
                    label="억양(1이외에는 음질 저하)",
                )

                line_split = gr.Checkbox(
                    label="줄바꿈으로 나누어 생성 (나누는 것이 감정이 실립니다)",
                    value=DEFAULT_LINE_SPLIT,
                )
                split_interval = gr.Slider(
                    minimum=0.0,
                    maximum=2,
                    value=DEFAULT_SPLIT_INTERVAL,
                    step=0.1,
                    label="줄바꿈마다 삽입되는 무음 길이 (초)",
                )
                line_split.change(
                    lambda x: (gr.Slider(visible=x)),
                    inputs=[line_split],
                    outputs=[split_interval],
                )
                tone = gr.Textbox(
                    label="악센트 조정 (숫자는 0=낮음 또는 1=높음 만)",
                    info="줄바꿈으로 나누지 않는 경우에만 사용할 수 있습니다. 만능은 아닙니다.",
                )
                use_tone = gr.Checkbox(label="악센트 조정을 사용", value=False)
                use_tone.change(
                    lambda x: (gr.Checkbox(value=False) if x else gr.Checkbox()),
                    inputs=[use_tone],
                    outputs=[line_split],
                )
                language = gr.Dropdown(choices=languages, value="JP", label="언어")
                speaker = gr.Dropdown(label="화자")
                with gr.Accordion(label="상세 설정", open=False):
                    sdp_ratio = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=DEFAULT_SDP_RATIO,
                        step=0.1,
                        label="SDP 비율",
                    )
                    noise_scale = gr.Slider(
                        minimum=0.1,
                        maximum=2,
                        value=DEFAULT_NOISE,
                        step=0.1,
                        label="노이즈",
                    )
                    noise_scale_w = gr.Slider(
                        minimum=0.1,
                        maximum=2,
                        value=DEFAULT_NOISEW,
                        step=0.1,
                        label="노이즈_W",
                    )
                    length_scale = gr.Slider(
                        minimum=0.1,
                        maximum=2,
                        value=DEFAULT_LENGTH,
                        step=0.1,
                        label="길이",
                    )
                    use_assist_text = gr.Checkbox(
                        label="도움말 텍스트 사용", value=False
                    )
                    assist_text = gr.Textbox(
                        label="도움말 텍스트",
                        placeholder="어떻게 내 의견을 무시할 수 있어? 용서할 수 없어, 화가 나! 죽어버려.",
                        info="이 텍스트의 낭독과 비슷한 음성 및 감정이 되기 쉽습니다. 다만 억양이나 템포 등이 희생되는 경향이 있습니다.",
                        visible=False,
                    )
                    assist_text_weight = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=DEFAULT_ASSIST_TEXT_WEIGHT,
                        step=0.1,
                        label="도움말 텍스트 강도",
                        visible=False,
                    )
                    use_assist_text.change(
                        lambda x: (gr.Textbox(visible=x), gr.Slider(visible=x)),
                        inputs=[use_assist_text],
                        outputs=[assist_text, assist_text_weight],
                    )
                with gr.Accordion(label="Null 모델", open=False):
                    with gr.Row():
                        null_models_count = gr.Number(
                            label="Null 모델 수", value=0, step=1
                        )
                    with gr.Column(variant="panel"):

                        @gr.render(inputs=[null_models_count])
                        def render_null_models(
                            null_models_count: int,
                        ):
                            global null_models_frame
                            null_models_frame = null_models_count
                            for i in range(null_models_count):
                                with gr.Row():
                                    null_model_index = gr.Number(
                                        value=i,
                                        key=f"null_model_index_{i}",
                                        visible=False,
                                    )
                                    null_model_name = gr.Dropdown(
                                        label="모델 목록",
                                        choices=model_names,
                                        key=f"null_model_name_{i}",
                                        value=model_names[initial_id],
                                    )
                                    null_model_path = gr.Dropdown(
                                        label="모델 파일",
                                        key=f"null_model_path_{i}",
                                        # FIXME: 再レンダー時に選択肢が消えるのでどうにかしたい
                                        # 現在は再レンダーでvalueは保存されるが選択肢は保存されないので選択肢が空になる
                                        # そのときに選択肢にない値となるので、それを許す
                                        allow_custom_value=True,
                                    )
                                    null_voice_weights = gr.Slider(
                                        minimum=0,
                                        maximum=1,
                                        value=1,
                                        step=0.1,
                                        key=f"null_voice_weights_{i}",
                                        label="음질",
                                    )
                                    null_voice_pitch_weights = gr.Slider(
                                        minimum=0,
                                        maximum=1,
                                        value=1,
                                        step=0.1,
                                        key=f"null_voice_pitch_weights_{i}",
                                        label="음높이",
                                    )
                                    null_speech_style_weights = gr.Slider(
                                        minimum=0,
                                        maximum=1,
                                        value=1,
                                        step=0.1,
                                        key=f"null_speech_style_weights_{i}",
                                        label="말투",
                                    )
                                    null_tempo_weights = gr.Slider(
                                        minimum=0,
                                        maximum=1,
                                        value=1,
                                        step=0.1,
                                        key=f"null_tempo_weights_{i}",
                                        label="템포",
                                    )

                                    null_model_name.change(
                                        model_holder.update_model_files_for_gradio,
                                        inputs=[null_model_name],
                                        outputs=[null_model_path],
                                    )
                                    null_model_path.change(
                                        make_non_interactive, outputs=[tts_button]
                                    )
                                    # 愚直すぎるのでもう少しなんとかしたい
                                    null_model_path.change(
                                        change_null_model_row,
                                        inputs=[
                                            null_model_index,
                                            null_model_name,
                                            null_model_path,
                                            null_voice_weights,
                                            null_voice_pitch_weights,
                                            null_speech_style_weights,
                                            null_tempo_weights,
                                            null_models,
                                        ],
                                        outputs=[null_models, force_reload_model],
                                    )
                                    null_voice_weights.change(
                                        change_null_model_row,
                                        inputs=[
                                            null_model_index,
                                            null_model_name,
                                            null_model_path,
                                            null_voice_weights,
                                            null_voice_pitch_weights,
                                            null_speech_style_weights,
                                            null_tempo_weights,
                                            null_models,
                                        ],
                                        outputs=[null_models, force_reload_model],
                                    )
                                    null_voice_pitch_weights.change(
                                        change_null_model_row,
                                        inputs=[
                                            null_model_index,
                                            null_model_name,
                                            null_model_path,
                                            null_voice_weights,
                                            null_voice_pitch_weights,
                                            null_speech_style_weights,
                                            null_tempo_weights,
                                            null_models,
                                        ],
                                        outputs=[null_models, force_reload_model],
                                    )
                                    null_speech_style_weights.change(
                                        change_null_model_row,
                                        inputs=[
                                            null_model_index,
                                            null_model_name,
                                            null_model_path,
                                            null_voice_weights,
                                            null_voice_pitch_weights,
                                            null_speech_style_weights,
                                            null_tempo_weights,
                                            null_models,
                                        ],
                                        outputs=[null_models, force_reload_model],
                                    )
                                    null_tempo_weights.change(
                                        change_null_model_row,
                                        inputs=[
                                            null_model_index,
                                            null_model_name,
                                            null_model_path,
                                            null_voice_weights,
                                            null_voice_pitch_weights,
                                            null_speech_style_weights,
                                            null_tempo_weights,
                                            null_models,
                                        ],
                                        outputs=[null_models, force_reload_model],
                                    )

                    add_btn = gr.Button("Null 모델 추가")
                    del_btn = gr.Button("Null 모델 제거")
                    add_btn.click(
                        lambda x: x + 1,
                        inputs=[null_models_count],
                        outputs=[null_models_count],
                    )
                    del_btn.click(
                        lambda x: x - 1 if x > 0 else 0,
                        inputs=[null_models_count],
                        outputs=[null_models_count],
                    )

            with gr.Column():
                with gr.Accordion("스타일에 대한 자세한 내용", open=False):
                    gr.Markdown(style_md)
                style_mode = gr.Radio(
                    ["프리셋에서 선택", "음성 파일 입력"],
                    label="스타일 지정 방법",
                    value="프리셋에서 선택",
                )
                style = gr.Dropdown(
                    label=f"스타일 ({DEFAULT_STYLE}가 평균 스타일)",
                    choices=["모델을 로드해주세요"],
                    value="모델을 로드해주세요",
                )
                style_weight = gr.Slider(
                    minimum=0,
                    maximum=20,
                    value=DEFAULT_STYLE_WEIGHT,
                    step=0.1,
                    label="스타일 강도 (목소리가 무너지면 작게 설정하세요)",
                )
                ref_audio_path = gr.Audio(
                    label="참조 음성", type="filepath", visible=False
                )
                tts_button = gr.Button(
                    "음성 합성 (모델을 로드해주세요)",
                    variant="primary",
                    interactive=False,
                )
                text_output = gr.Textbox(label="정보")
                audio_output = gr.Audio(label="결과")
                with gr.Accordion("텍스트 예제", open=False):
                    gr.Examples(examples, inputs=[text_input, language])

        tts_button.click(
            tts_fn,
            inputs=[
                model_name,
                model_path,
                text_input,
                language,
                ref_audio_path,
                sdp_ratio,
                noise_scale,
                noise_scale_w,
                length_scale,
                line_split,
                split_interval,
                assist_text,
                assist_text_weight,
                use_assist_text,
                style,
                style_weight,
                tone,
                use_tone,
                speaker,
                pitch_scale,
                intonation_scale,
                null_models,
                force_reload_model,
            ],
            outputs=[text_output, audio_output, tone, force_reload_model],
        )

        model_name.change(
            model_holder.update_model_files_for_gradio,
            inputs=[model_name],
            outputs=[model_path],
        )

        model_path.change(make_non_interactive, outputs=[tts_button])

        refresh_button.click(
            model_holder.update_model_names_for_gradio,
            outputs=[model_name, model_path, tts_button],
        )

        load_button.click(
            model_holder.get_model_for_gradio,
            inputs=[model_name, model_path],
            outputs=[style, tts_button, speaker],
        )

        style_mode.change(
            gr_util,
            inputs=[style_mode],
            outputs=[style, ref_audio_path],
        )

    return app


if __name__ == "__main__":
    import torch

    from config import get_path_config

    path_config = get_path_config()
    assets_root = path_config.assets_root
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_holder = TTSModelHolder(
        assets_root, device, torch_device_to_onnx_providers(device)
    )
    app = create_inference_app(model_holder)
    app.launch(inbrowser=True)
