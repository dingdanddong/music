# Music Beat & Lyrics Video Generator

음원 영상(MP4)에서 소리만 추출해 커버 영상/이미지와 합치고, **비트 막대그래프**와 **AI 자동 싱크 가사**를 배너 회피 영역(Safe Zone)에 대비 컬러로 렌더링하는 Streamlit 앱입니다.

## 주요 기능
- **오디오 추출 & 커버 합성**: 음원 영상(MP4)의 오디오와 커버 영상(짧으면 자동 반복, 길면 자동 트리밍) 또는 이미지를 합성
- **음정·볼륨 연동 비트 막대그래프**: 32개 로그 주파수 대역 FFT 스펙트럼으로 음정과 소리 크기에 반응
- **AI 가사 자동 싱크**: 로컬 Whisper(`stable-ts`) 강제 정렬로 줄바꿈된 가사를 음원에 자동 매칭
  - 현재 가사: **볼드체**로 크고 선명하게 표시
  - 다음 가사: 아래에 약간 작고 희미하게 미리보기 표시
- **릴스 / 유튜브 Safe Zone**: 9:16(인스타 릴스·유튜브 쇼츠), 16:9(유튜브), 원본 비율 선택 지원
- **영상별 자동 대비 컬러**: 커버의 배치 영역 밝기와 색상을 분석해 보색/고대비 컬러 자동 적용

## 설치 및 실행

### 1. 시스템 도구 (`ffmpeg`) 설치
- **Ubuntu/Debian**: `sudo apt-get install -y ffmpeg`
- **macOS**: `brew install ffmpeg`
- **Windows**: `winget install Gyan.FFmpeg`

### 2. Python 패키지 설치
```bash
# GPU 없는 환경 (CPU 전용 PyTorch 권장 - 용량 절감)
pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
pip install -r requirements.txt
```
> GPU(CUDA)가 있는 환경이라면 `pip install -r requirements.txt`만 실행해도 됩니다.

### 3. Streamlit 앱 실행
```bash
streamlit run app.py
```
> 최초 실행 시 선택한 Whisper 모델(`base` 약 140MB)이 자동으로 다운로드됩니다.