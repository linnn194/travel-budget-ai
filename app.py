"""Streamlit interface for Korean outbound travel budget estimates."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "travel_cost_pipeline.joblib"
OPTIONS_PATH = ROOT / "model_options.json"
st.set_page_config(page_title="한국인 해외여행 경비 예측", page_icon="✈️", layout="centered")
st.title("✈️ 한국인 해외여행 경비 예측")
st.caption("2025년 국민여행조사 해외여행 자료로 학습한 1인당 여행 경비 참고 추정치입니다.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_options():
    import json
    return json.loads(OPTIONS_PATH.read_text(encoding="utf-8"))

if not MODEL_PATH.exists() or not OPTIONS_PATH.exists():
    st.error("학습 모델을 아직 만들지 않았습니다. 프로젝트 폴더에서 `python train.py`를 먼저 실행해 주세요.")
    st.stop()

model = load_model()
options = load_options()
st.subheader("여행 조건 입력")
with st.form("trip_form"):
    c1, c2 = st.columns(2)
    with c1:
        country = st.selectbox("방문 국가", options["방문 국가"])
        nights = st.number_input("숙박 박수", min_value=1, max_value=90, value=4)
        people = st.number_input("여행 경비에 포함되는 인원", min_value=1, max_value=20, value=1)
    with c2:
        age = st.selectbox("연령 구간", options["연령 구간"])
        income = st.selectbox("가구 월소득 구간", options["가구 월소득 구간"])
        region = st.selectbox("거주 지역", options["거주 지역"])
        budget = st.number_input("사용 가능한 1인 예산 (원)", min_value=0, value=1500000, step=100000)
    submitted = st.form_submit_button("예상 경비 계산")

def row(n, p):
    return pd.DataFrame([{"숙박 박수": n, "경비 포함 인원수": p, "방문 국가": country,
                          "연령 구간": age, "가구 월소득 구간": income, "거주 지역": region}])

if submitted:
    base = float(max(0, model.predict(row(nights, people))[0]))
    st.subheader("기능 A · 여행 경비 예측")
    st.metric("예상 1인당 여행 경비", f"₩{base:,.0f}")
    st.subheader("기능 B · 조건별 시나리오 비교")
    scenarios = [("입력 조건", nights, people), ("숙박 2박 추가", min(nights + 2, 90), people), ("인원 1명 추가", nights, min(people + 1, 20))]
    rows = []
    for label, n, p in scenarios:
        amount = float(max(0, model.predict(row(n, p))[0]))
        rows.append({"시나리오": label, "예상 1인당 경비(원)": round(amount), "기본 조건 대비(원)": round(amount - base)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.subheader("기능 C · 예산 적정성 분석")
    diff = budget - base
    if diff >= 0:
        st.success(f"예상 경비 기준으로 예산 안입니다. 예상 잔액은 1인당 ₩{diff:,.0f}입니다.")
    else:
        st.warning(f"예상 경비가 예산보다 1인당 ₩{abs(diff):,.0f} 높습니다.")
    st.caption("과거 설문에 기반한 통계적 추정치이며 실제 지출·항공권 가격을 보장하지 않습니다.")

with st.expander("데이터와 모델 안내"):
    st.write("예측 대상: 여행별 1인당 경비(원). 응답자 ID는 모델 입력에 사용하지 않습니다.")
    st.write("설문 가중치는 모델에 적용하지 않았고, 표본 밖 조건에서는 오차가 커질 수 있습니다.")
