import os

import requests
import streamlit as st


st.set_page_config(page_title="Phân tích bình luận", page_icon="ABSA", layout="wide")

SENTIMENT_VI = {
    "None": "Không đề cập",
    "Positive": "Tích cực",
    "Neutral": "Trung lập",
    "Negative": "Tiêu cực",
}
ASPECT_VI = {
    "Material": "Chất liệu",
    "Design": "Thiết kế",
    "Price": "Giá cả",
    "Service": "Dịch vụ",
    "General": "Tổng quan",
}
DEFAULT_COMMENT = "áo mùi hơi hôi. giá rẻ nên chấp nhận đc. áo giống hình. lên form đẹp"

st.title("Phân tích khía cạnh và cảm xúc")
st.caption("Kết quả được suy luận trực tiếp từ mô hình qua backend ViCloABSA.")

with st.sidebar:
    api_url = st.text_input(
        "Địa chỉ backend",
        value=os.environ.get("ABSA_API_URL", "http://127.0.0.1:8000"),
    ).rstrip("/")
    try:
        health_response = requests.get(f"{api_url}/health", timeout=3)
        health_response.raise_for_status()
        health = health_response.json()
        if health.get("model_loaded"):
            st.success(f"Backend sẵn sàng · phiên bản {health.get('version', '?')}")
        else:
            st.warning("Backend đang chạy nhưng mô hình chưa được nạp.")
    except requests.RequestException as error:
        st.error(f"Không kết nối được backend: {error}")

comment = st.text_area(
    "Bình luận cần phân tích",
    value=DEFAULT_COMMENT,
    height=130,
    max_chars=2000,
)

if st.button("Phân tích bình luận", type="primary", icon="🔎"):
    if not comment.strip():
        st.warning("Vui lòng nhập nội dung bình luận.")
    else:
        try:
            response = requests.post(
                f"{api_url}/predict",
                json={"comment": comment},
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as error:
            detail = error.response.text if error.response is not None else str(error)
            st.error(f"Gọi API thất bại: {detail}")
        except ValueError as error:
            st.error(f"Backend trả về JSON không hợp lệ: {error}")
        else:
            st.subheader("Kết quả dự đoán")
            st.write(result["comment"])
            st.caption(f"Thời gian suy luận: {result['latency_ms']:.2f} ms")

            predictions = result["predictions"]
            rows = [
                {
                    "Khía cạnh": ASPECT_VI.get(aspect, aspect),
                    "Dự đoán": SENTIMENT_VI.get(prediction["label"], prediction["label"]),
                    "Độ tin cậy": f"{prediction['confidence']:.1%}",
                }
                for aspect, prediction in predictions.items()
            ]
            st.dataframe(rows, hide_index=True, width="stretch")

            with st.expander("Xác suất chi tiết theo khía cạnh"):
                for aspect, prediction in predictions.items():
                    st.markdown(f"**{ASPECT_VI.get(aspect, aspect)}**")
                    probabilities = prediction["probabilities"]
                    probability_columns = st.columns(len(probabilities))
                    for column, (sentiment, probability) in zip(
                        probability_columns, probabilities.items()
                    ):
                        column.metric(
                            SENTIMENT_VI.get(sentiment, sentiment),
                            f"{probability:.1%}",
                        )