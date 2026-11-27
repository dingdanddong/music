import os
import tempfile
from pathlib import Path

import streamlit as st

from processor import generate_music_video, load_whisper_model

st.set_page_config(page_title="뮤직 비트 & 가사 영상 생성기", layout="centered")
st.title("뮤직 비트 & 가사 영상 생성기")
st.caption("음원 영상의 오디오 + 커버 영상/이미지 + 비트 막대그래프 + AI 가사 싱크")


@st.cache_resource(show_spinner="Whisper AI 모델 불러오는 중...")
def get_model(size: str):
    return load_whisper_model(size)


col1, col2 = st.columns(2)
with col1:
    audio_file = st.file_uploader("음원 영상 (MP4)", type=["mp4"])
with col2:
    cover_file = st.file_uploader(
        "커버 영상 또는 이미지",
        type=["mp4", "mov", "mkv", "webm", "png", "jpg", "jpeg", "webp"],
    )

lyrics_file = st.file_uploader("가사 파일 업로드 (.txt, 선택)", type=["txt"])
default_lyrics = lyrics_file.getvalue().decode("utf-8", errors="ignore") if lyrics_file else ""
lyrics_text = st.text_area(
    "가사 (화면에 띄울 단위대로 한 줄씩 구분)",
    value=default_lyrics,
    height=180,
    placeholder="첫 번째 가사\n두 번째 가사\n세 번째 가사",
)

opt1, opt2, opt3 = st.columns(3)
aspect_label = opt1.selectbox(
    "출력 비율 (Safe Zone)",
    ["9:16 (릴스/쇼츠)", "16:9 (유튜브)", "원본 비율 유지"],
)
model_size = opt2.selectbox("AI 싱크 모델 (Whisper)", ["base", "small", "tiny"])
lang_label = opt3.selectbox("가사 언어", ["자동 감지", "한국어", "영어", "일본어"])

ASPECT_MAP = {"9:16 (릴스/쇼츠)": "9:16", "16:9 (유튜브)": "16:9", "원본 비율 유지": "original"}
LANG_MAP = {"자동 감지": "auto", "한국어": "ko", "영어": "en", "일본어": "ja"}

if st.button("생성", type="primary", use_container_width=True):
    if not audio_file or not cover_file:
        st.error("음원 영상(MP4)과 커버 영상(또는 이미지)을 모두 업로드해 주세요.")
    else:
        progress = st.progress(0.0)
        status = st.empty()

        def on_status(msg: str, pct: float):
            progress.progress(pct)
            status.text(msg)

        try:
            model = get_model(model_size) if lyrics_text.strip() else None
            with tempfile.TemporaryDirectory() as tmp:
                audio_path = os.path.join(tmp, f"audio{Path(audio_file.name).suffix or '.mp4'}")
                cover_path = os.path.join(tmp, f"cover{Path(cover_file.name).suffix or '.png'}")
                out_path = os.path.join(tmp, "output.mp4")

                with open(audio_path, "wb") as f:
                    f.write(audio_file.getbuffer())
                with open(cover_path, "wb") as f:
                    f.write(cover_file.getbuffer())

                meta = generate_music_video(
                    audio_video_path=audio_path,
                    cover_path=cover_path,
                    lyrics_text=lyrics_text,
                    output_path=out_path,
                    aspect_mode=ASPECT_MAP[aspect_label],
                    model=model,
                    model_size=model_size,
                    language=LANG_MAP[lang_label],
                    on_status=on_status,
                )
                with open(out_path, "rb") as f:
                    st.session_state["result_bytes"] = f.read()
                st.session_state["result_meta"] = meta
        except Exception as e:
            st.error(f"생성 중 오류가 발생했습니다: {e}")

if "result_bytes" in st.session_state:
    meta = st.session_state["result_meta"]
    w, h = meta["size"]
    pal = meta["palette"]
    st.success(f"생성 완료 ({w}×{h}, {meta['duration']:.1f}초)")
    st.markdown(
        f"자동 대비 컬러 — 막대그래프: <span style='color:{pal['bar_hex']}'>■</span> `{pal['bar_hex']}` · "
        f"가사: <span style='color:{pal['text_hex']}'>■</span> `{pal['text_hex']}`",
        unsafe_allow_html=True,
    )
    st.video(st.session_state["result_bytes"])
    st.download_button(
        "완성 영상 다운로드 (MP4)",
        data=st.session_state["result_bytes"],
        file_name="music_video.mp4",
        mime="video/mp4",
        use_container_width=True,
    )
    if meta["synced"]:
        with st.expander("AI 가사 싱크 결과 보기"):
            for s, e, line in meta["synced"]:
                st.text(f"[{s:05.2f}s - {e:05.2f}s] {line}")
