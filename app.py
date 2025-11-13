import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras
from streamlit_drawable_canvas import st_canvas
import pandas as pd

st.set_page_config(page_title="手寫數字辨識 AI", page_icon="✍️", layout="centered")

if "canvas_key_counter" not in st.session_state:
    st.session_state.canvas_key_counter = 0

@st.cache_resource
def load_model(path: str):
    return keras.models.load_model(path)

def preprocess(img: Image.Image, target_size=(28, 28)):
    # Convert to grayscale (white digit on black bg expected)
    img = img.convert("L")
    arr = np.array(img).astype("float32") / 255.0  # 0..1
    # Find bounding box of the digit (non-black)
    thresh = 0.2
    mask = arr > thresh
    if mask.any():
        ys, xs = np.where(mask)
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()
        cropped = arr[y0:y1+1, x0:x1+1]
    else:
        cropped = arr
    # Keep aspect ratio: pad to square
    h, w = cropped.shape
    side = max(h, w)
    # Add padding to better match MNIST's 20x20 content area
    # We'll make the new side larger, so the digit becomes smaller in the frame
    padded_side = int(side * 1.4) # Add 40% padding (20% on each side)
    padded = np.zeros((padded_side, padded_side), dtype="float32")
    # Center the cropped digit within the new padded area
    y_off = (padded_side - h) // 2
    x_off = (padded_side - w) // 2
    padded[y_off:y_off+h, x_off:x_off+w] = cropped
    # Resize to target
    pil = Image.fromarray((padded * 255).astype("uint8"))
    pil = pil.resize(target_size, Image.BILINEAR)
    arr = np.array(pil).astype("float32") / 255.0
    # Normalize mean/var lightly (optional)
    return arr

st.title("✍️ 手寫數字辨識 AI（MNIST, Fully Connected）")
st.caption("在下方畫布寫 0–9 的數字，模型會即時辨識與顯示信心分數。")

with st.sidebar:
    st.header("設定")
    model_type = st.selectbox(
        "選擇模型架構",
        ("CNN (卷積神經網路)", "FCN (全連結神經網路)")
    )
    stroke_width = st.slider("筆畫粗細", 4, 30, 14, 1)
    bg = st.color_picker("背景色", "#000000")
    fg = st.color_picker("筆畫顏色", "#FFFFFF")
    
    if model_type == "CNN (卷積神經網路)":
        model_path = "mnist_cnn.h5"
    else:
        model_path = "mnist_fcn.h5"

    st.markdown("---")
    st.markdown(f"**使用方式**：請確認 `mnist_cnn.h5` 與 `mnist_fcn.h5` 檔案存在於目前資料夾。")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("畫布")
    canvas_result = st_canvas(
        fill_color=bg,
        stroke_width=stroke_width,
        stroke_color=fg,
        background_color=bg,
        width=280,
        height=280,
        drawing_mode="freedraw",
        key=f"canvas_{st.session_state.canvas_key_counter}",
    )
    if st.button("清除畫布"):
        st.session_state.canvas_key_counter += 1
        st.rerun()

with col2:
    st.subheader("預測結果")
    model = None
    try:
        model = load_model(model_path)
    except Exception as e:
        st.error(f"無法載入模型 '{model_path}'：{e}")
        st.stop()

    if canvas_result.image_data is not None:
        raw = Image.fromarray(np.uint8(canvas_result.image_data))
        # 只取 Alpha > 0 的前景合成到黑背景（避免透明造成雜訊）
        if raw.mode != "RGBA":
            raw = raw.convert("RGBA")
        bg_img = Image.new("RGBA", raw.size, (0,0,0,255))
        composed = Image.alpha_composite(bg_img, raw)
        composed = composed.convert("RGB")  # drop alpha

        arr = preprocess(composed)  # 28x28, 0..1
        
        # 根據所選模型調整輸入形狀
        if model_type == "CNN (卷積神經網路)":
            x = arr.reshape(1, 28, 28, 1)
        else: # FCN
            x = arr.reshape(1, 28, 28)

        # 預測
        probs = model.predict(x, verbose=0)[0]
        pred = int(np.argmax(probs))
        conf = float(np.max(probs))

        st.metric("辨識為", pred, delta=None)
        st.write(f"信心值：**{conf:.3f}**")

        df = pd.DataFrame({"digit": list(range(10)), "prob": probs})
        df = df.sort_values("digit")
        st.bar_chart(df.set_index("digit"))

        st.caption("下方為模型輸入的 28×28 影像（預處理後）")
        st.image((arr * 255).astype("uint8"), width=160, clamp=True)

st.markdown("---")
with st.expander("關於這個 Demo"):
    st.markdown(
        """
        - 資料集：MNIST（28×28、灰階）。
        - 畫布：`streamlit-drawable-canvas`，白字／黑底預設與 MNIST 資料分佈一致。
        - 小技巧：預處理包含自動擷取字元邊界、等比例置中、縮放至 28×28。
        """
    )
    if model_type == "CNN (卷積神經網路)":
        st.markdown("- **當前模型：卷積神經網路 (CNN)**，包含兩個卷積層與池化層。善於捕捉圖像空間特徵。")
    else:
        st.markdown("- **當前模型：全連結神經網路 (FCN)**，將圖像攤平為一維向量處理。對位置變化較敏感。")