import streamlit as st
from PIL import Image
from models.text_reasoner import analyze_output
from models.interpreter import interpret_output
from models.two_image import analyze_shelf_image2
from utils.crop_img import crop_by_layer, crop_by_place

st.title("AI Shelf Analyzer")

# 리셋 버튼 처리
if st.button("Reset Analysis"):
    for key in [
        "prev", "curr", "prev_img", "curr_img",
        "prev_layers", "curr_layers", "result",
        "prev_crops", "curr_crops", "interpret"
    ]:
        if key in st.session_state:
            del st.session_state[key]

# 이미지 업로드
prev_img_file = st.file_uploader("Upload previous image", type=["jpg", "png"], key="prev")
curr_img_file = st.file_uploader("Upload current image", type=["jpg", "png"], key="curr")

# 분석 진행
if prev_img_file and curr_img_file:
    # 이미지 처리
    if "prev_img" not in st.session_state:
        st.session_state.prev_img = Image.open(prev_img_file).convert("RGB")
    if "curr_img" not in st.session_state:
        st.session_state.curr_img = Image.open(curr_img_file).convert("RGB")

    # 이미지 자르기
    if "prev_crops" not in st.session_state:
        # st.session_state.prev_crops = crop_by_layer(st.session_state.prev_img)
        st.session_state.prev_crops = crop_by_place(st.session_state.prev_img)
    if "curr_crops" not in st.session_state:
        # st.session_state.curr_crops = crop_by_layer(st.session_state.curr_img)
        st.session_state.curr_crops = crop_by_place(st.session_state.curr_img)

    # 원본 이미지 표시
    st.subheader("Uploaded Images")
    col1, col2 = st.columns(2)
    with col1:
        st.image(st.session_state.prev_img, caption="Image 5 minutes ago")
    with col2:
        st.image(st.session_state.curr_img, caption="Current Image")

    # 자른 이미지 표시
    st.subheader("Cropped Shelf Layers (Detected)")
    st.markdown("**Previous Image Layers**")
    prev_cols = st.columns(len(st.session_state.prev_crops))
    for i, img in enumerate(st.session_state.prev_crops):
        with prev_cols[i]:
            st.image(img, caption=f"Prev - Layer {i+1}")

    st.markdown("**Current Image Layers**")
    curr_cols = st.columns(len(st.session_state.curr_crops))
    for i, img in enumerate(st.session_state.curr_crops):
        with curr_cols[i]:
            st.image(img, caption=f"Curr - Layer {i+1}")

    with st.spinner("Analyzing Images..."):
        st.session_state.prev_layers = analyze_shelf_image2(st.session_state.prev_img, st.session_state.curr_img)

        prev_summary = "\n".join([f"shelf {i+1}: {txt}" for i, txt in enumerate(st.session_state.prev_layers)])
        # curr_summary = "\n".join([f"shelf {i+1}: {txt}" for i, txt in enumerate(st.session_state.curr_layers)])

        st.subheader("Inference by shelf")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**[Previous Img]**")
            for i, line in enumerate(st.session_state.prev_layers):
                st.text(f"shelf {i+1}: {line} items")
        # with col2:
        #     st.markdown("**[Current Img]**")
        #     for i, line in enumerate(st.session_state.curr_layers):
        #         st.text(f"shelf {i+1}: {line} items")
        prev_summary = prev_summary.split("\n")
        # curr_summary = curr_summary.split("\n")
        # if "result" not in st.session_state:
        #     st.session_state.result = [
        #         analyze_output(prev_summary[i], curr_summary[i])
        #         for i in range(len(prev_summary))
        #     ]
        #     # st.session_state.interpret = interpret_output(st.session_state.result)

        # st.subheader("Alert Message")
        # # st.markdown(st.session_state.result)
        # for i, res in enumerate(st.session_state.result):
        #     st.markdown(f"**Shelf {i+1}:** {res}")

        # st.subheader("Analysis")
        # st.markdown(st.session_state.interpret)

else:
    st.info("Upload both images to start analyzing.")
