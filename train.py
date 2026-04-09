import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2

# 1. 페이지 설정
st.set_page_config(page_title="교통 표지판 인식 서비스", layout="centered")

# 2. 모델 로드 (캐싱을 통해 속도 향상)
@st.cache_resource
def load_my_model():
    # 이전에 저장한 모델 파일명을 입력하세요
    model = tf.keras.models.load_model('best_traffic_sign_model.h5')
    return model

model = load_my_model()

# 3. GTSRB 클래스 이름 정의 (예시: 상위 일부만 작성, 실제 43개를 모두 채우는 것이 좋습니다)
# 실제 데이터셋의 Label Map에 맞춰 작성하세요.
classes = { 
    0:'속도 제한 (20km/h)', 1:'속도 제한 (30km/h)', 2:'속도 제한 (50km/h)', 
    3:'속도 제한 (60km/h)', 4:'속도 제한 (70km/h)', 5:'속도 제한 (80km/h)',
    # ... 중략 ...
    14:'정지(Stop)', 17:'진입 금지', 33:'우회전', 34:'좌회전' 
}

# 4. UI 구성
st.title("🚦 교통 표지판 분류 AI")
st.write("이미지를 업로드하면 AI가 어떤 표지판인지 분석합니다.")

uploaded_file = st.file_uploader("표지판 이미지를 선택하세요...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # 이미지 표시
    image = Image.open(uploaded_file)
    st.image(image, caption='업로드된 이미지', use_container_width=True)
    
    st.write("🔍 분석 중...")
    
    # 5. 이미지 전처리 (모델 학습 시와 동일한 규격)
    # PIL 이미지를 배열로 변환 및 Resize
    img_array = np.array(image.convert('RGB'))
    img_array = cv2.resize(img_array, (32, 32))
    img_array = img_array / 255.0  # 정규화
    img_array = np.expand_dims(img_array, axis=0)  # (1, 32, 32, 3) 형태로 변환

    # 6. 예측
    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions)
    confidence = np.max(predictions) * 100

    # 7. 결과 출력
    st.success(f"### 결과: {classes.get(class_idx, f'클래스 {class_idx}')}")
    st.info(f"**확신도:** {confidence:.2f}%")

    # 예측 확률 그래프 (옵션)
    st.bar_chart(predictions[0])
