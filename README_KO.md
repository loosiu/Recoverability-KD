# Recoverability-KD 공개 구현

현재 RGB–Thermal 영상에 참조 프레임의 정보를 활용하는 **Temporal Teacher**를 학습하고, 증류를 통해 **현재 영상만 사용하는 Student**에 전달합니다. Teacher와 Student는 ImageNet backbone에서 시작해 한 학습 과정에서 함께 학습합니다.

- **STF:** 같은 모달리티로 찾은 대응과 다른 모달리티를 경유한 대응으로, 같은 참조 특징을 두 번 읽습니다. 위치별 Gate가 두 경로와 사용 억제의 비중을 정합니다.
- **보조 감독:** 이동·확대 변환의 알려진 좌표로 대응 추정을 감독하고, 위치 오차·유효성으로 Gate를 감독합니다.
- **TFD:** 객체 영역을 강조한 Teacher의 Thermal P5 특징을 Student에 전달합니다.
- **CQD:** 선택한 Teacher query를 Student의 현재 특징으로 추가 디코딩하고 객체 표현을 맞춥니다.

설치와 실행 명령은 [README](README.md), 정확한 데이터 구성은 [data.md](documentation/data.md), 학습 조건은 [training.md](documentation/training.md)에 있습니다.

## 논문 Figure

[프로젝트 페이지](https://loosiu.github.io/Recoverability-KD/)와 [전체 Figure 갤러리](documentation/figures.md)에 논문 그림 6개를 정리했습니다. 현재 리비전 중인 원고의 그림이며, 각 항목에서 확대 이미지와 원본 PDF를 볼 수 있습니다.

- [전체 아키텍처](docs/assets/figures/architecture.pdf): Temporal Teacher와 현재 영상만 사용하는 Student의 학습 구조
- [현재·참조 영상 예시](docs/assets/figures/reference-current.pdf): 시점과 장면 내용이 다른 RGB–Thermal 입력
- [Selective Temporal Fusion](docs/assets/figures/stf.pdf): 두 대응 경로, 같은 참조 특징의 Sampling, 위치별 선택
- [검출 결과 비교](docs/assets/figures/qualitative-comparison.pdf): GT → COXNet → Dual-stream RT-DETR → Ours
- [증류 비교](docs/assets/figures/qualitative-distillation.pdf): GT → No distillation → TFD only → CQD only → TFD+CQD
- [참조 선정 threshold 비교](docs/assets/figures/qualitative-threshold.pdf): GT → Dual-stream RT-DETR → 15% → 12% → 10%

원본의 검출 박스·범례·열 이름을 유지했습니다. 정성 예시만으로 전체 데이터셋 성능이나 모든 설정의 우열을 판단하지는 않습니다.

공개 참조 목록에는 4,900장의 현재 영상 중 4,245장만 과거 참조를 연결합니다. 나머지 655장도 현재 영상 탐지 학습에 사용합니다. 파일 번호의 인접성만으로 실제 촬영 간격이나 동일 객체의 대응이 확인된 것은 아닙니다.

이 저장소는 모델 구현과 실행 안내를 중심으로 구성했습니다. 데이터 원본·실험 로그·논문 초안은 포함하지 않습니다. RGBTDronePerson은 [공식 다운로드 페이지](https://nnnnerd.github.io/RGBTDronePerson/)에서 받아 [데이터 준비 안내](documentation/data.md)에 따라 구성해주세요.
