# 1. 파이썬 3.9 슬림 버전(가벼운 리눅스)을 기반으로 시작
FROM python:3.9-slim

# 2. 작업 폴더 설정
WORKDIR /app

# 3. 필수 시스템 패키지 설치 (빌드 도구 등)
# 때때로 라이브러리 설치에 gcc 등이 필요할 수 있어 추가합니다.
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 4. 라이브러리 목록 복사 및 설치
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. 현재 폴더의 모든 소스 코드를 도커 안으로 복사
COPY . .

# 6. Streamlit이 사용하는 포트(8501) 열어두기
EXPOSE 8501

# 7. 헬스체크 (앱이 살아있는지 확인)
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# 8. 실행 명령어 (외부 접속 허용 0.0.0.0 필수)
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]