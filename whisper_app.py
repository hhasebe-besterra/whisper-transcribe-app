import streamlit as st
import whisper
import tempfile
import os
from pathlib import Path

# CPUを使用（Streamlit Cloudにはgpuがない）
os.environ['CUDA_VISIBLE_DEVICES'] = ''

# ページ設定
st.set_page_config(
    page_title="音声文字起こしアプリ",
    page_icon="🎤",
    layout="centered"
)

# タイトル
st.title("🎤 音声文字起こしアプリ")
st.markdown("音声ファイルをアップロードすると、AIが自動で文字起こしします。")

# サイドバー設定
st.sidebar.header("設定")

model_size = st.sidebar.selectbox(
    "モデルサイズ",
    ["tiny", "base", "small"],
    index=1,  # base をデフォルト（Cloud のメモリ制限対策）
    help="大きいモデルほど精度が高いですが、処理時間が長くなります"
)

language = st.sidebar.selectbox(
    "言語",
    ["Japanese", "English", "Chinese", "Korean", "Auto"],
    index=0,
    help="音声の言語を選択してください"
)

# モデルのキャッシュ
@st.cache_resource
def load_model(model_size):
    return whisper.load_model(model_size, device="cpu")

# ファイルアップロード
uploaded_file = st.file_uploader(
    "音声ファイルを選択",
    type=["mp3", "wav", "m4a", "flac", "ogg", "wma"],
    help="対応形式: MP3, WAV, M4A, FLAC, OGG, WMA"
)

if uploaded_file is not None:
    # 音声プレーヤーを表示
    st.audio(uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1]}")

    # 文字起こしボタン
    if st.button("🚀 文字起こし開始", type="primary"):

        # 一時ファイルに保存
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        try:
            # プログレスバー
            progress_bar = st.progress(0)
            status_text = st.empty()

            # モデルロード
            status_text.text("モデルを読み込み中...")
            progress_bar.progress(10)
            model = load_model(model_size)

            # 文字起こし実行
            status_text.text("文字起こし中... (しばらくお待ちください)")
            progress_bar.progress(30)

            lang = None if language == "Auto" else None
            if language == "Japanese":
                lang = "ja"
            elif language == "English":
                lang = "en"
            elif language == "Chinese":
                lang = "zh"
            elif language == "Korean":
                lang = "ko"

            result = model.transcribe(tmp_path, language=lang, fp16=False)

            progress_bar.progress(100)
            status_text.text("完了!")

            # 結果表示
            st.success("文字起こしが完了しました!")

            # テキストエリアで結果を表示
            st.subheader("📝 文字起こし結果")
            text_result = result["text"]
            st.text_area("", text_result, height=300)

            # ダウンロードボタン
            st.download_button(
                label="📥 テキストファイルをダウンロード",
                data=text_result,
                file_name=f"{Path(uploaded_file.name).stem}_文字起こし.txt",
                mime="text/plain"
            )

            # セグメント情報（タイムスタンプ付き）
            with st.expander("🕐 タイムスタンプ付き詳細"):
                for segment in result["segments"]:
                    start = segment["start"]
                    end = segment["end"]
                    text = segment["text"]
                    st.text(f"[{start:.1f}s - {end:.1f}s] {text}")

        finally:
            # 一時ファイルを削除
            os.unlink(tmp_path)

# フッター
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: gray; font-size: 12px;">
    Powered by OpenAI Whisper | ベステラ株式会社
    </div>
    """,
    unsafe_allow_html=True
)
