# 프로젝트 규칙

- 코드 주석은 한글로 작성한다.
- 사용자에게 보이는 프로그램 출력과 LLM 샘플 출력 라벨은 한글로 작성한다.
- 토크나이저, 스칼라 autograd, GPT forward, attention, MLP, loss, Adam 같은 LLM 핵심 로직은 직접 구현한다.
- HTTPS 다운로드, 난수 생성, shuffle, 정규분포 초기화, 샘플링 보조처럼 LLM 핵심이 아닌 주변 기능은 검증된 crate를 사용해도 된다.
- 테스트는 핵심 수학, 토크나이저, 모델 shape, 학습 업데이트, 추론 보조 동작을 꼼꼼하게 검증한다.
- 테스트에는 무엇을 보장하는지 설명하는 한글 주석을 반드시 단다.
- 새 기능을 마치기 전 `cargo clippy --all-targets --all-features -- -D warnings` 기준으로 warning이 없어야 한다.
- 새 기능을 마치기 전 `cargo llvm-cov --fail-under-lines 90` 기준으로 line coverage 90% 이상을 유지한다.
