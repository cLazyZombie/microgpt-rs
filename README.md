# microgpt-rs

Rust로 직접 구현한 작은 GPT 학습 실험입니다. 토크나이저, 스칼라 autograd, GPT
forward, attention, MLP, loss, Adam 같은 LLM 핵심 로직은 crate에 맡기지 않고
직접 구현합니다.

## 원저자, 참고 구현, 라이선스

이 프로젝트의 원천 아이디어와 데이터셋은 Andrej Karpathy의 character-level language
modeling 예제에서 옵니다.

- 원저자 GitHub: <https://github.com/karpathy>
- makemore 저장소: <https://github.com/karpathy/makemore>
- nanoGPT 저장소: <https://github.com/karpathy/nanoGPT>
- 이 코드가 다운로드하는 names 데이터셋:
  <https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt>

이 Rust 구현은 [trans/microgpt](https://github.com/trans/microgpt)도 참고했습니다.
`trans/microgpt`의 라이선스는
[PolyForm Noncommercial License 1.0.0](https://github.com/trans/microgpt/blob/main/LICENSE)이며,
Required Notice는 다음과 같습니다.

> Required Notice: Copyright 2026 Thomas Sawyer.

`trans/microgpt` 라이선스는 비상업적 연구, 개인 학습, 교육/연구/비영리 기관 사용을
허용하고, 상업적 사용에는 별도 라이선스가 필요하다고 명시합니다. 이 저장소를
사용하거나 배포할 때는 위 원본/참고 저장소의 라이선스 조건을 먼저 확인하세요.

## 실행

```sh
cargo run --release
```

처음 실행할 때 `input.txt`가 없으면 원본 makemore names 데이터셋을 HTTPS로
다운로드해 로컬 캐시로 저장합니다. `input.txt`는 공개 데이터셋 캐시이며 저장소에는
커밋하지 않도록 `.gitignore`에 포함되어 있습니다.

## 검증

```sh
cargo test
cargo clippy --all-targets --all-features -- -D warnings
cargo llvm-cov --fail-under-lines 90
```
