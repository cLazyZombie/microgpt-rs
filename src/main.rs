use rand::prelude::*;
use rand_distr::{Distribution, Normal};
use std::cell::RefCell;
use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::path::Path;
use std::rc::Rc;

// 참고 원본:
// - Andrej Karpathy `makemore.py`: 문자 단위 corpus, BOS/EOS sentinel, next-token 학습 흐름.
// - Andrej Karpathy `nanoGPT/model.py`: `wte`, `wpe`, causal self-attention, residual block, `lm_head` 구조.
// - `trans/microgpt`: 작은 GPT 실험을 한 파일 안에서 읽고 바꾸기 쉽게 유지하는 방향성.

macro_rules! llm_index_type {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        struct $name(usize);

        impl $name {
            /// 의미가 있는 LLM 도메인 숫자를 newtype으로 감싼다.
            const fn new(value: usize) -> Self {
                Self(value)
            }
        }
    };
}

macro_rules! llm_count_type {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        struct $name(usize);

        impl $name {
            /// 의미가 있는 LLM 도메인 크기를 newtype으로 감싼다.
            const fn new(value: usize) -> Self {
                Self(value)
            }
        }

        impl fmt::Display for $name {
            /// 사용자 출력에서는 원시 숫자처럼 읽히게 표시한다.
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

llm_index_type!(TokenId, "Vocabulary 안의 token index다.");
llm_index_type!(
    PositionId,
    "Position embedding을 조회하는 context position index다."
);
llm_count_type!(VocabSize, "Vocabulary에 들어 있는 token 개수다.");
llm_count_type!(BlockSize, "한 번에 볼 수 있는 context window 길이다.");
llm_count_type!(HiddenSize, "Transformer hidden state 폭이다.");
llm_count_type!(NumHiddenLayers, "Transformer block 개수다.");
llm_index_type!(LayerIndex, "특정 Transformer layer를 가리키는 index다.");
llm_count_type!(NumAttentionHeads, "Multi-head attention의 head 개수다.");
llm_index_type!(
    AttentionHeadIndex,
    "특정 attention head를 가리키는 index다."
);
llm_count_type!(HeadDim, "Attention head 하나가 담당하는 hidden 차원이다.");
llm_count_type!(IntermediateSize, "MLP feed-forward 내부 hidden 차원이다.");
llm_count_type!(TrainSteps, "학습 loop의 전체 step 수다.");
llm_count_type!(SampleCount, "추론에서 생성할 sample 개수다.");
llm_index_type!(AutogradNodeId, "Autograd 그래프 노드 identity다.");

impl TokenId {
    /// token id로 embedding row, 확률, 문자 목록 같은 vocabulary-indexed 값을 조회한다.
    fn get<T>(self, values: &[T]) -> &T {
        &values[self.0]
    }
}

impl PositionId {
    /// context position으로 position-indexed 값을 조회한다.
    fn get<T>(self, values: &[T]) -> &T {
        &values[self.0]
    }

    /// language modeling target처럼 바로 다음 위치를 가리킨다.
    const fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

impl BlockSize {
    /// block 길이 안에서 사용할 position id들을 만든다.
    fn positions(self) -> impl Iterator<Item = PositionId> {
        (0..self.0).map(PositionId::new)
    }

    /// 실제 token 길이와 block limit 중 더 짧은 쪽까지만 position id를 만든다.
    fn positions_up_to(self, token_count: usize) -> impl Iterator<Item = PositionId> {
        (0..self.0.min(token_count)).map(PositionId::new)
    }
}

impl NumHiddenLayers {
    /// layer 개수만큼 layer id iterator를 만든다.
    fn indices(self) -> impl Iterator<Item = LayerIndex> {
        (0..self.0).map(LayerIndex::new)
    }
}

impl NumAttentionHeads {
    /// attention head 개수만큼 head id iterator를 만든다.
    fn indices(self) -> impl Iterator<Item = AttentionHeadIndex> {
        (0..self.0).map(AttentionHeadIndex::new)
    }
}

impl AttentionHeadIndex {
    /// 이 head가 담당하는 hidden vector slice 범위를 계산한다.
    fn hidden_range(self, head_dim: HeadDim) -> std::ops::Range<usize> {
        let start = self.0 * head_dim.0;
        start..start + head_dim.0
    }
}

impl HeadDim {
    /// head 내부 차원을 순회한다.
    fn indices(self) -> std::ops::Range<usize> {
        0..self.0
    }

    /// scaled dot-product attention의 `sqrt(head_dim)` scale이다.
    fn attention_scale(self) -> f64 {
        (self.0 as f64).sqrt()
    }
}

impl TrainSteps {
    /// 학습 step 번호를 순회한다.
    fn indices(self) -> std::ops::Range<usize> {
        0..self.0
    }

    /// 전체 학습 길이 대비 현재 step의 진행 비율이다.
    fn decay_fraction(self, step: usize) -> f64 {
        step as f64 / self.0 as f64
    }
}

impl SampleCount {
    /// 요청된 sample 개수만큼 반복한다.
    fn indices(self) -> std::ops::Range<usize> {
        0..self.0
    }
}

/// matrix row/column으로 쓸 수 있는 LLM 차원 값이다.
trait MatrixDim {
    /// matrix 생성 직전에만 실제 `Vec` 길이로 변환한다.
    fn matrix_dim(self) -> usize;
}

macro_rules! impl_matrix_dim {
    ($($name:ident),+ $(,)?) => {
        $(
            impl MatrixDim for $name {
                fn matrix_dim(self) -> usize {
                    self.0
                }
            }
        )+
    };
}

impl_matrix_dim!(VocabSize, BlockSize, HiddenSize, IntermediateSize);

/// weight matrix row를 고를 수 있는 LLM 도메인 index다.
trait MatrixRowIndex {
    /// row 접근 직전에만 실제 `Vec` index로 변환한다.
    fn row_index(self) -> usize;
}

macro_rules! impl_matrix_row_index {
    ($($name:ident),+ $(,)?) => {
        $(
            impl MatrixRowIndex for $name {
                fn row_index(self) -> usize {
                    self.0
                }
            }
        )+
    };
}

impl_matrix_row_index!(TokenId, PositionId);

/// Adam bias correction에 쓰는 optimizer step 번호다.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct AdamStep(usize);

impl AdamStep {
    /// Adam step 값을 newtype으로 감싼다.
    const fn new(value: usize) -> Self {
        Self(value)
    }

    /// optimizer update가 한 번 끝날 때마다 step을 하나 증가시킨다.
    const fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// `powi`가 요구하는 `i32` 지수로 변환한다.
    fn as_i32(self) -> i32 {
        i32::try_from(self.0).expect("Adam step이 i32 범위를 넘었습니다")
    }
}

// Karpathy makemore 예제처럼 한 줄에 하나의 이름이 들어 있는 문자 단위 corpus를 쓴다.
const INPUT_PATH: &str = "input.txt";
// README에 적은 원본 데이터셋 경로이며, 파일이 없을 때만 한 번 다운로드한다.
const NAMES_URL: &str = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt";
// 원본 실험처럼 작은 모델을 재현 가능하게 비교하기 위한 고정 seed다.
const RNG_SEED: u64 = 42;

// nanoGPT의 GPTConfig에 대응하는 최소 모델 설정이다.
const NUM_HIDDEN_LAYERS: NumHiddenLayers = NumHiddenLayers::new(1);
// token embedding, position embedding, attention, MLP가 공유하는 hidden width다.
const HIDDEN_SIZE: HiddenSize = HiddenSize::new(16);
// 한 문서에서 한 번에 학습/추론할 수 있는 최대 context 길이다.
const BLOCK_SIZE: BlockSize = BlockSize::new(16);
// multi-head causal self-attention의 head 개수다.
const NUM_ATTENTION_HEADS: NumAttentionHeads = NumAttentionHeads::new(4);
// 각 head가 담당하는 hidden 차원 수다.
const HEAD_DIM: HeadDim = HeadDim::new(HIDDEN_SIZE.0 / NUM_ATTENTION_HEADS.0);
// MLP는 GPT 계열의 관례처럼 hidden size를 4배 확장한다.
const INTERMEDIATE_SIZE: IntermediateSize = IntermediateSize::new(4 * HIDDEN_SIZE.0);

// 작은 CPU 실험이 끝날 정도의 학습 step 수다.
const TRAIN_STEPS: TrainSteps = TrainSteps::new(1000);
// Adam에 넣는 기본 learning rate이며 train 루프에서 선형 decay된다.
const LEARNING_RATE: f64 = 0.01;
// Adam 1차 moment 지수 감쇠율이다.
const BETA1: f64 = 0.85;
// Adam 2차 moment 지수 감쇠율이다.
const BETA2: f64 = 0.99;
// Adam 분모가 0에 가까워지는 것을 막는 작은 안정화 상수다.
const EPS_ADAM: f64 = 1e-8;
// 추론 sampling에서 logits를 나누어 확률 분포의 날카로움을 조절한다.
const TEMPERATURE: f64 = 0.5;
// 학습 후 출력할 이름 샘플 개수다.
const SAMPLE_COUNT: SampleCount = SampleCount::new(20);

/// 원본 구현들의 weight matrix다. row가 출력 차원이며 각 원소는 학습 가능한 `Value`다.
struct WeightMatrix {
    // row-major weight storage다. 내부 표현은 행렬 API 뒤로 숨긴다.
    rows: Vec<Vec<Value>>,
}

impl WeightMatrix {
    /// 테스트와 작은 fixture에서 명시적인 row-major weight matrix를 만든다.
    fn from_rows(rows: Vec<Vec<Value>>) -> Self {
        Self { rows }
    }

    /// 정규분포 난수로 weight matrix를 초기화한다.
    fn normal(rows: impl MatrixDim, cols: impl MatrixDim, std: f64, rng: &mut impl Rng) -> Self {
        // 원본 구현의 normal init에 해당하며, 핵심 LLM 로직이 아닌 난수 분포는 crate를 쓴다.
        let normal = Normal::new(0.0, std).expect("정규분포 표준편차는 양수여야 합니다");
        let row_count = rows.matrix_dim();
        let col_count = cols.matrix_dim();
        Self::from_rows(
            (0..row_count)
                // row 하나가 한 출력 뉴런/채널의 weight vector다.
                .map(|_| {
                    (0..col_count)
                        .map(|_| Value::new(normal.sample(rng)))
                        .collect()
                })
                .collect(),
        )
    }

    /// token embedding이나 position embedding처럼 domain index로 row를 조회한다.
    fn row(&self, index: impl MatrixRowIndex) -> &[Value] {
        &self.rows[index.row_index()]
    }

    /// row-major weight matrix와 입력 vector의 선형 변환 `w @ x`를 계산한다.
    fn linear(&self, x: &[Value]) -> Vec<Value> {
        // bias 없는 Linear layer이며 원본 nanoGPT의 projection weight에 대응한다.
        self.rows.iter().map(|row| dot(row, x)).collect()
    }

    /// optimizer가 다룰 수 있도록 matrix 안의 `Value` handle을 평탄화해 덧붙인다.
    fn extend_params(&self, params: &mut Vec<Value>) {
        params.extend(self.rows.iter().flat_map(|row| row.iter().cloned()));
    }
}

/// 토큰을 한 개씩 forward하므로 layer별 key/value history를 cache로 들고 간다.
struct KvCache {
    // 바깥 Vec은 layer, 안쪽 Vec은 시간축 token history다.
    layers: Vec<Vec<Vec<Value>>>,
}

impl KvCache {
    /// 모든 layer가 아직 아무 token도 보지 않은 빈 cache를 만든다.
    fn empty(layer_count: NumHiddenLayers) -> Self {
        Self {
            layers: layer_count.indices().map(|_| Vec::new()).collect(),
        }
    }

    /// 특정 layer의 cache 뒤에 새 key/value vector를 추가한다.
    fn push(&mut self, layer_index: LayerIndex, vector: Vec<Value>) {
        self.layers[layer_index.0].push(vector);
    }

    /// 특정 layer의 지금까지 누적된 key/value vector들을 읽는다.
    fn layer(&self, layer_index: LayerIndex) -> &[Vec<Value>] {
        &self.layers[layer_index.0]
    }
}

/// micrograd의 `Value`처럼 데이터, gradient, 부모 노드를 공유 소유하는 스칼라 값이다.
#[derive(Clone)]
struct Value(
    // 여러 `Value` clone이 같은 autograd 노드를 가리키도록 하는 공유 내부 포인터다.
    Rc<RefCell<Node>>,
);

/// autograd 그래프의 실제 노드다.
struct Node {
    // forward pass에서 계산된 스칼라 값이다.
    data: f64,
    // backward pass에서 누적되는 d(loss)/d(data) 값이다.
    grad: f64,
    // 이 값을 만들 때 참조한 부모 값들이다.
    children: Vec<Value>,
    // 각 부모에 대한 local derivative다. `children`과 같은 순서로 저장된다.
    local_grads: Vec<f64>,
}

impl Value {
    /// leaf scalar를 만든다. 파라미터나 상수처럼 부모가 없는 값에 사용한다.
    fn new(data: f64) -> Self {
        Self::with_children(data, Vec::new(), Vec::new())
    }

    /// 연산 결과 scalar와 그 연산의 local gradient 정보를 한 노드로 묶는다.
    fn with_children(data: f64, children: Vec<Value>, local_grads: Vec<f64>) -> Self {
        Self(Rc::new(RefCell::new(Node {
            data,
            grad: 0.0,
            children,
            local_grads,
        })))
    }

    /// forward 값만 읽는다. autograd 그래프 구조는 건드리지 않는다.
    fn data(&self) -> f64 {
        self.0.borrow().data
    }

    /// optimizer가 파라미터 값을 갱신할 때 사용한다.
    fn set_data(&self, data: f64) {
        self.0.borrow_mut().data = data;
    }

    /// 현재까지 누적된 gradient를 읽는다.
    fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    /// 여러 downstream 경로에서 같은 값으로 gradient가 들어올 수 있으므로 더한다.
    fn add_grad(&self, grad: f64) {
        self.0.borrow_mut().grad += grad;
    }

    /// optimizer step이 끝난 뒤 다음 backward를 위해 gradient를 비운다.
    fn zero_grad(&self) {
        self.0.borrow_mut().grad = 0.0;
    }

    /// 위상 정렬에서 같은 노드를 한 번만 방문하기 위한 포인터 기반 id다.
    fn id(&self) -> AutogradNodeId {
        AutogradNodeId::new(Rc::as_ptr(&self.0) as usize)
    }

    /// 거듭제곱 연산과 미분값 `power * x^(power - 1)`을 그래프에 기록한다.
    fn powf(self, power: f64) -> Self {
        let data = self.data();
        Self::with_children(
            data.powf(power),
            vec![self],
            vec![power * data.powf(power - 1.0)],
        )
    }

    /// cross entropy에서 `-log(prob)`를 만들기 위한 자연로그 연산이다.
    fn log(self) -> Self {
        let data = self.data();
        Self::with_children(data.ln(), vec![self], vec![1.0 / data])
    }

    /// softmax의 exp 단계다. 출력값 자체가 local derivative다.
    fn exp(self) -> Self {
        let data = self.data().exp();
        Self::with_children(data, vec![self], vec![data])
    }

    /// MLP non-linearity다. 원본 GPT 계열은 GELU를 쓰지만 여기서는 직접 구현이 쉬운 ReLU를 쓴다.
    fn relu(self) -> Self {
        let data = self.data();
        Self::with_children(data.max(0.0), vec![self], vec![f64::from(data > 0.0)])
    }

    /// 현재 값을 loss로 보고 그래프를 역방향으로 순회해 모든 leaf gradient를 채운다.
    fn backward(&self) {
        /// DFS로 부모를 먼저 넣는 위상 정렬을 만든다.
        fn build_topo(value: &Value, visited: &mut HashSet<AutogradNodeId>, topo: &mut Vec<Value>) {
            if visited.insert(value.id()) {
                // 부모 목록은 RefCell borrow를 짧게 끝내기 위해 clone해서 순회한다.
                let children = value.0.borrow().children.clone();
                for child in children {
                    build_topo(&child, visited, topo);
                }
                topo.push(value.clone());
            }
        }

        let mut topo = Vec::new();
        let mut visited = HashSet::new();
        build_topo(self, &mut visited, &mut topo);

        // loss 자신의 gradient는 d(loss)/d(loss)이므로 1에서 시작한다.
        self.0.borrow_mut().grad = 1.0;
        for value in topo.into_iter().rev() {
            // borrow 중첩을 피하려고 필요한 값들을 먼저 꺼낸 뒤 부모 gradient를 갱신한다.
            let (children, local_grads, grad) = {
                let node = value.0.borrow();
                (node.children.clone(), node.local_grads.clone(), node.grad)
            };
            // chain rule: downstream gradient * local derivative를 부모에 누적한다.
            for (child, local_grad) in children.into_iter().zip(local_grads) {
                child.add_grad(local_grad * grad);
            }
        }
    }
}

impl Add for Value {
    // Rust 연산자 trait의 결과 타입도 autograd 노드다.
    type Output = Value;

    /// `a + b`의 local derivative는 양쪽 모두 1이다.
    fn add(self, other: Value) -> Value {
        Value::with_children(
            self.data() + other.data(),
            vec![self, other],
            vec![1.0, 1.0],
        )
    }
}

impl Add<f64> for Value {
    // scalar 상수를 포함해도 결과는 autograd 노드다.
    type Output = Value;

    /// scalar 상수를 `Value`로 승격해 같은 autograd 경로를 탄다.
    fn add(self, other: f64) -> Value {
        self + Value::new(other)
    }
}

impl Add<Value> for f64 {
    // 왼쪽 scalar 상수도 `Value` 결과로 승격된다.
    type Output = Value;

    /// 왼쪽이 상수인 덧셈도 `Value + Value` 구현으로 모은다.
    fn add(self, other: Value) -> Value {
        Value::new(self) + other
    }
}

impl Mul for Value {
    // 곱셈 결과도 그래프에 남는 `Value`다.
    type Output = Value;

    /// `a * b`의 local derivative는 각각 `b`, `a`다.
    fn mul(self, other: Value) -> Value {
        let self_data = self.data();
        let other_data = other.data();
        Value::with_children(
            self_data * other_data,
            vec![self, other],
            vec![other_data, self_data],
        )
    }
}

impl Mul<f64> for Value {
    // scalar 곱셈 결과도 그래프에 남는 `Value`다.
    type Output = Value;

    /// scalar 곱도 그래프에 남도록 상수를 `Value`로 감싼다.
    fn mul(self, other: f64) -> Value {
        self * Value::new(other)
    }
}

impl Mul<Value> for f64 {
    // 왼쪽 scalar 상수 곱셈도 `Value` 결과를 만든다.
    type Output = Value;

    /// 왼쪽이 상수인 곱셈을 일반 곱셈으로 정규화한다.
    fn mul(self, other: Value) -> Value {
        Value::new(self) * other
    }
}

impl Neg for Value {
    // 부호 반전 결과도 그래프에 남는 `Value`다.
    type Output = Value;

    /// 부호 반전은 `-1`을 곱하는 연산으로 표현한다.
    fn neg(self) -> Value {
        self * -1.0
    }
}

impl Sub for Value {
    // 뺄셈 결과도 그래프에 남는 `Value`다.
    type Output = Value;

    /// 뺄셈은 덧셈과 부호 반전을 재사용한다.
    fn sub(self, other: Value) -> Value {
        self + (-other)
    }
}

impl Sub<f64> for Value {
    // scalar 뺄셈 결과도 그래프에 남는 `Value`다.
    type Output = Value;

    /// 오른쪽 scalar 상수를 `Value`로 승격한다.
    fn sub(self, other: f64) -> Value {
        self - Value::new(other)
    }
}

impl Sub<Value> for f64 {
    // 왼쪽 scalar 상수 뺄셈도 `Value` 결과를 만든다.
    type Output = Value;

    /// 왼쪽 scalar 상수를 `Value`로 승격한다.
    fn sub(self, other: Value) -> Value {
        Value::new(self) - other
    }
}

impl Div for Value {
    // 나눗셈 결과도 그래프에 남는 `Value`다.
    type Output = Value;

    /// 나눗셈은 `a * b^-1`로 표현해 `powf`의 미분을 재사용한다.
    fn div(self, other: Value) -> Value {
        self * other.powf(-1.0)
    }
}

impl Div<f64> for Value {
    // scalar 나눗셈 결과도 그래프에 남는 `Value`다.
    type Output = Value;

    /// 오른쪽 scalar 상수를 `Value`로 승격한다.
    fn div(self, other: f64) -> Value {
        self / Value::new(other)
    }
}

impl Div<Value> for f64 {
    // 왼쪽 scalar 상수 나눗셈도 `Value` 결과를 만든다.
    type Output = Value;

    /// 왼쪽 scalar 상수를 `Value`로 승격한다.
    fn div(self, other: Value) -> Value {
        Value::new(self) / other
    }
}

/// Karpathy makemore의 문자 vocabulary와 special token 처리를 단순화한 tokenizer다.
struct Tokenizer {
    // corpus에 등장한 실제 문자 목록이다. 정렬해서 token id가 재현 가능하게 만든다.
    chars: Vec<char>,
    // 문서의 시작과 끝을 모두 표시하는 sentinel token id다.
    bos: TokenId,
}

impl Tokenizer {
    /// 모든 문서에서 문자 집합을 모아 deterministic vocabulary를 만든다.
    fn new(docs: &[String]) -> Self {
        // 문자 단위 language model이므로 byte가 아니라 char 기준으로 vocabulary를 만든다.
        let mut chars: Vec<char> = docs.iter().flat_map(|doc| doc.chars()).collect();
        chars.sort_unstable();
        chars.dedup();
        // 실제 문자 다음 id를 BOS/EOS 겸용 sentinel로 예약한다.
        let bos = TokenId::new(chars.len());
        Self { chars, bos }
    }

    /// BOS/EOS 겸용 sentinel token id를 반환한다.
    fn bos(&self) -> TokenId {
        self.bos
    }

    /// 실제 문자 수에 sentinel 하나를 더한 vocabulary 크기다.
    fn vocab_size(&self) -> VocabSize {
        VocabSize::new(self.chars.len() + 1)
    }

    /// 한 문서를 `[BOS, 문자들..., BOS]` token sequence로 바꾼다.
    fn encode_doc(&self, doc: &str) -> Vec<TokenId> {
        // 양끝 sentinel까지 고려해 미리 capacity를 잡는다.
        let mut tokens = Vec::with_capacity(doc.chars().count() + 2);
        tokens.push(self.bos);
        // 학습 corpus에서 만든 vocabulary 밖의 문자는 모델 차원과 맞지 않으므로 즉시 실패한다.
        tokens.extend(doc.chars().map(|ch| {
            let token_id = self
                .chars
                .iter()
                .position(|known| *known == ch)
                .expect("토크나이저에 없는 문자가 입력되었습니다");
            TokenId::new(token_id)
        }));
        tokens.push(self.bos);
        tokens
    }

    /// 생성된 token sequence를 사람이 읽는 문자열로 되돌린다.
    fn decode(&self, tokens: &[TokenId]) -> String {
        tokens.iter().map(|token| self.char_at(*token)).collect()
    }

    /// sentinel이 아닌 token id를 실제 문자로 변환한다.
    fn char_at(&self, token: TokenId) -> char {
        *token.get(&self.chars)
    }
}

/// nanoGPT의 `GPT`/`Transformer` 구조를 작은 스칼라 autograd 버전으로 옮긴 모델이다.
struct Model {
    // token embedding: 원본의 `wte`, shape = vocab_size x hidden_size.
    wte: WeightMatrix,
    // position embedding: 원본의 `wpe`, shape = block_size x hidden_size.
    wpe: WeightMatrix,
    // Transformer block 목록이다. 여기서는 최소 실험을 위해 1 layer만 쓴다.
    layers: Vec<Layer>,
    // hidden state를 vocab logits로 투영하는 language model head다.
    lm_head: WeightMatrix,
}

/// nanoGPT Block의 attention projection과 MLP projection weight를 담는다.
struct Layer {
    // query projection weight, shape = hidden_size x hidden_size.
    attn_wq: WeightMatrix,
    // key projection weight, shape = hidden_size x hidden_size.
    attn_wk: WeightMatrix,
    // value projection weight, shape = hidden_size x hidden_size.
    attn_wv: WeightMatrix,
    // 여러 head 출력을 다시 hidden width로 섞는 output projection이다.
    attn_wo: WeightMatrix,
    // MLP 첫 projection: hidden_size -> intermediate_size.
    mlp_fc1: WeightMatrix,
    // MLP 둘째 projection: intermediate_size -> hidden_size.
    mlp_fc2: WeightMatrix,
}

impl Model {
    /// 모든 weight matrix를 정규분포로 초기화한다.
    fn new(vocab_size: VocabSize, rng: &mut impl Rng) -> Self {
        Self {
            // token/position embedding은 nanoGPT의 `wte`/`wpe`와 같은 역할이다.
            wte: WeightMatrix::normal(vocab_size, HIDDEN_SIZE, 0.08, rng),
            wpe: WeightMatrix::normal(BLOCK_SIZE, HIDDEN_SIZE, 0.08, rng),
            // 각 transformer layer는 attention과 MLP weight를 가진다.
            layers: NUM_HIDDEN_LAYERS
                .indices()
                .map(|_| Layer::new(rng))
                .collect(),
            // 이 구현은 weight tying 없이 별도 lm_head를 둔다.
            lm_head: WeightMatrix::normal(vocab_size, HIDDEN_SIZE, 0.08, rng),
        }
    }

    /// optimizer가 갱신할 모든 `Value` 파라미터를 평탄하게 모은다.
    fn params(&self) -> Vec<Value> {
        let mut params = Vec::new();
        // embedding과 head도 학습 대상이므로 빠짐없이 추가한다.
        self.wte.extend_params(&mut params);
        self.wpe.extend_params(&mut params);
        for layer in &self.layers {
            // attention projection 4개와 MLP projection 2개가 한 block의 학습 파라미터다.
            layer.attn_wq.extend_params(&mut params);
            layer.attn_wk.extend_params(&mut params);
            layer.attn_wv.extend_params(&mut params);
            layer.attn_wo.extend_params(&mut params);
            layer.mlp_fc1.extend_params(&mut params);
            layer.mlp_fc2.extend_params(&mut params);
        }
        self.lm_head.extend_params(&mut params);
        params
    }

    /// 한 token 위치를 causal GPT 방식으로 forward해서 다음 token logits를 만든다.
    fn gpt(
        &self,
        token_id: TokenId,
        pos_id: PositionId,
        keys: &mut KvCache,
        values: &mut KvCache,
    ) -> Vec<Value> {
        // 원본 GPT처럼 token embedding과 position embedding을 더해 hidden state를 만든다.
        let tok_emb = self.wte.row(token_id);
        let pos_emb = self.wpe.row(pos_id);
        let mut x: Vec<Value> = tok_emb
            .iter()
            .zip(pos_emb)
            .map(|(token, pos)| token.clone() + pos.clone())
            .collect();
        // 작은 스칼라 모델에서는 LayerNorm 대신 RMSNorm으로 scale만 맞춘다.
        x = rmsnorm(&x);

        for (layer_index, layer) in self.layers.iter().enumerate() {
            let layer_index = LayerIndex::new(layer_index);
            // attention sublayer의 residual 연결을 위해 입력을 보존한다.
            let x_residual = x.clone();
            x = rmsnorm(&x);
            // nanoGPT의 `c_attn`을 세 개의 독립 projection으로 풀어 쓴 형태다.
            let q = layer.attn_wq.linear(&x);
            let k = layer.attn_wk.linear(&x);
            let v = layer.attn_wv.linear(&x);
            // 한 token씩 forward하므로 과거 key/value를 cache에 누적하면 causal mask가 자연스럽게 된다.
            keys.push(layer_index, k.clone());
            values.push(layer_index, v.clone());

            let mut x_attn = Vec::new();
            for head in NUM_ATTENTION_HEADS.indices() {
                // hidden vector를 head별 slice로 나누어 scaled dot-product attention을 계산한다.
                let head_range = head.hidden_range(HEAD_DIM);
                let q_head = &q[head_range.clone()];
                let key_heads: Vec<&[Value]> = keys
                    .layer(layer_index)
                    .iter()
                    .map(|key| &key[head_range.clone()])
                    .collect();
                let value_heads: Vec<&[Value]> = values
                    .layer(layer_index)
                    .iter()
                    .map(|value| &value[head_range.clone()])
                    .collect();

                // attention score = q dot k / sqrt(head_dim). cache 길이만큼만 보므로 미래 token은 없다.
                let attn_logits: Vec<Value> = key_heads
                    .iter()
                    .map(|key_head| dot(q_head, key_head) / HEAD_DIM.attention_scale())
                    .collect();
                let attn_weights = softmax(&attn_logits);
                for dim in HEAD_DIM.indices() {
                    // 각 head 차원별로 attention weight를 value vector에 곱해 weighted sum을 만든다.
                    let head_out = value_heads
                        .iter()
                        .enumerate()
                        .map(|(time, value_head)| {
                            attn_weights[time].clone() * value_head[dim].clone()
                        })
                        .fold(Value::new(0.0), |acc, value| acc + value);
                    x_attn.push(head_out);
                }
            }

            // head들을 이어 붙인 뒤 output projection을 통과시키고 residual을 더한다.
            x = layer
                .attn_wo
                .linear(&x_attn)
                .into_iter()
                .zip(x_residual)
                .map(|(a, b)| a + b)
                .collect();

            // GPT block의 두 번째 sublayer: norm -> MLP -> residual.
            let x_residual = x.clone();
            x = rmsnorm(&x);
            x = layer.mlp_fc1.linear(&x);
            // 원본은 GELU 계열을 쓰지만 여기서는 스칼라 구현이 단순한 ReLU를 사용한다.
            x = x.into_iter().map(Value::relu).collect();
            x = layer
                .mlp_fc2
                .linear(&x)
                .into_iter()
                .zip(x_residual)
                .map(|(a, b)| a + b)
                .collect();
        }

        // 최종 hidden state를 vocabulary logits로 투영한다.
        self.lm_head.linear(&x)
    }
}

impl Layer {
    /// 한 transformer block의 attention/MLP weight를 초기화한다.
    fn new(rng: &mut impl Rng) -> Self {
        Self {
            // attention은 q/k/v/out projection을 모두 명시적으로 가진다.
            attn_wq: WeightMatrix::normal(HIDDEN_SIZE, HIDDEN_SIZE, 0.08, rng),
            attn_wk: WeightMatrix::normal(HIDDEN_SIZE, HIDDEN_SIZE, 0.08, rng),
            attn_wv: WeightMatrix::normal(HIDDEN_SIZE, HIDDEN_SIZE, 0.08, rng),
            attn_wo: WeightMatrix::normal(HIDDEN_SIZE, HIDDEN_SIZE, 0.08, rng),
            // MLP는 GPT 계열의 4배 확장 후 다시 hidden width로 축소하는 구조다.
            mlp_fc1: WeightMatrix::normal(INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.08, rng),
            mlp_fc2: WeightMatrix::normal(HIDDEN_SIZE, INTERMEDIATE_SIZE, 0.08, rng),
        }
    }
}

/// PyTorch Adam 대신 스칼라 `Value` 파라미터 위에서 직접 구현한 Adam optimizer다.
struct Adam {
    // optimizer가 직접 갱신할 모든 모델 파라미터다.
    params: Vec<Value>,
    // 1차 moment, 즉 gradient의 지수 이동 평균이다.
    m: Vec<f64>,
    // 2차 moment, 즉 gradient 제곱의 지수 이동 평균이다.
    v: Vec<f64>,
    // bias correction에 쓰는 1부터 시작하는 step 번호다.
    step: AdamStep,
}

impl Adam {
    /// 파라미터 개수에 맞춰 moment buffer를 0으로 준비한다.
    fn new(params: Vec<Value>) -> Self {
        Self {
            m: vec![0.0; params.len()],
            v: vec![0.0; params.len()],
            params,
            step: AdamStep::new(0),
        }
    }

    /// Adam update를 한 번 수행하고 각 파라미터 gradient를 비운다.
    fn update(&mut self, lr_t: f64) {
        self.step = self.step.next();
        for (index, param) in self.params.iter().enumerate() {
            // 현재 backward pass에서 누적된 gradient를 읽는다.
            let grad = param.grad();
            // Adam의 m, v 지수 이동 평균을 갱신한다.
            self.m[index] = BETA1 * self.m[index] + (1.0 - BETA1) * grad;
            self.v[index] = BETA2 * self.v[index] + (1.0 - BETA2) * grad * grad;
            // 초기 step에서 moment가 0 쪽으로 치우치는 문제를 보정한다.
            let m_hat = self.m[index] / (1.0 - BETA1.powi(self.step.as_i32()));
            let v_hat = self.v[index] / (1.0 - BETA2.powi(self.step.as_i32()));
            // 파라미터를 내려가는 방향으로 갱신하고 다음 step을 위해 gradient를 초기화한다.
            param.set_data(param.data() - lr_t * m_hat / (v_hat.sqrt() + EPS_ADAM));
            param.zero_grad();
        }
    }
}

/// 데이터 준비, 학습, 샘플 생성을 연결하는 CLI entrypoint다.
fn main() -> Result<(), Box<dyn Error>> {
    // 원본 실험처럼 같은 seed에서 데이터 shuffle, 초기화, sampling이 재현되게 한다.
    let mut rng = StdRng::seed_from_u64(RNG_SEED);
    let mut docs = load_docs(INPUT_PATH)?;
    docs.shuffle(&mut rng);
    println!("문서 수: {}", docs.len());

    // corpus 문자 집합으로 tokenizer와 모델 vocabulary 크기를 결정한다.
    let tokenizer = Tokenizer::new(&docs);
    println!("어휘 크기: {}", tokenizer.vocab_size());

    // 작은 GPT 모델을 만들고 평탄화된 파라미터 수를 출력한다.
    let model = Model::new(tokenizer.vocab_size(), &mut rng);
    let params = model.params();
    println!("파라미터 수: {}", params.len());

    // 각 문서를 순회하며 next-character prediction loss를 줄인다.
    train(&model, &tokenizer, &docs, TRAIN_STEPS, true);

    // 학습된 분포에서 BOS부터 autoregressive하게 새 이름을 생성한다.
    println!("\n--- 추론: 새로 생성한 이름 ---");
    for (sample_index, sample) in
        generate_samples(&model, &tokenizer, &mut rng, SAMPLE_COUNT, TEMPERATURE)
            .into_iter()
            .enumerate()
    {
        println!("샘플 {:2}: {}", sample_index + 1, sample);
    }

    Ok(())
}

/// 학습 문서를 로드한다. 없으면 Karpathy makemore names 데이터셋을 내려받아 cache한다.
fn load_docs(path: impl AsRef<Path>) -> Result<Vec<String>, Box<dyn Error>> {
    let path = path.as_ref();
    if !path.exists() {
        // URL은 고정값이라 사용자 입력이 네트워크 목적지를 바꾸지 않는다.
        println!("입력 파일이 없어 데이터셋을 다운로드합니다: {NAMES_URL}");
        let text = reqwest::blocking::get(NAMES_URL)?
            .error_for_status()?
            .text()?;
        // 다운로드한 공개 corpus를 다음 실행에서 재사용하도록 로컬 파일로 저장한다.
        fs::write(path, text)?;
    }
    // 로컬 파일을 읽은 뒤 빈 줄과 앞뒤 공백을 제거해 문서 목록으로 바꾼다.
    Ok(parse_docs(&fs::read_to_string(path)?))
}

/// 한 줄에 하나의 학습 문서가 들어 있는 makemore식 텍스트를 정리한다.
fn parse_docs(text: &str) -> Vec<String> {
    text.lines()
        // 사람이 만든 corpus에는 앞뒤 공백이나 빈 줄이 있을 수 있으므로 제거한다.
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// 문서들을 반복적으로 돌며 loss backward와 Adam update를 수행한다.
fn train(
    model: &Model,
    tokenizer: &Tokenizer,
    docs: &[String],
    steps: TrainSteps,
    print_progress: bool,
) -> f64 {
    // 모델에서 현재 파라미터 handle을 모아 optimizer state를 만든다.
    let mut adam = Adam::new(model.params());
    let mut last_loss = 0.0;
    for step in steps.indices() {
        // mini-batch 없이 한 step에 문서 하나를 사용한다. step 번호로 순환한다.
        let tokens = tokenizer.encode_doc(&docs[step % docs.len()]);
        let loss = document_loss(model, &tokens);
        last_loss = loss.data();
        // scalar autograd 그래프를 따라 모든 파라미터 gradient를 채운다.
        loss.backward();

        // 단순한 선형 learning-rate decay를 적용한다.
        let lr_t = LEARNING_RATE * (1.0 - steps.decay_fraction(step));
        adam.update(lr_t);

        if print_progress {
            // 긴 로그 대신 한 줄을 갱신해 작은 CLI 학습 상태만 보여준다.
            print!(
                "\r학습 단계 {:4} / {:4} | 손실 {:.4}",
                step + 1,
                steps,
                last_loss
            );
            let _ = io::stdout().flush();
        }
    }
    last_loss
}

/// 한 문서에서 next-token negative log likelihood 평균을 계산한다.
fn document_loss(model: &Model, tokens: &[TokenId]) -> Value {
    // block size를 넘는 뒷부분은 이 작은 실험에서 잘라낸다.
    let n = tokens.len() - 1;
    // 문서 안에서는 position이 증가할수록 과거 key/value가 누적된다.
    let mut keys = empty_kv_cache();
    let mut values = empty_kv_cache();
    let losses: Vec<Value> = BLOCK_SIZE
        .positions_up_to(n)
        .map(|pos_id| {
            // 현재 token으로 다음 token을 예측하는 Karpathy식 language modeling objective다.
            let token_id = *pos_id.get(tokens);
            let target_id = *pos_id.next().get(tokens);
            let logits = model.gpt(token_id, pos_id, &mut keys, &mut values);
            let probs = softmax(&logits);
            // cross entropy에서 정답 token 확률의 negative log를 취한다.
            -target_id.get(&probs).clone().log()
        })
        .collect();
    // 문서 길이에 따라 loss scale이 달라지지 않도록 평균을 낸다.
    sum_values(&losses) / losses.len() as f64
}

/// 학습된 모델에서 BOS부터 autoregressive하게 문자열 샘플을 만든다.
fn generate_samples(
    model: &Model,
    tokenizer: &Tokenizer,
    rng: &mut impl Rng,
    count: SampleCount,
    temperature: f64,
) -> Vec<String> {
    count
        .indices()
        .map(|_| {
            // 샘플 하나마다 빈 KV cache와 BOS token에서 시작한다.
            let mut keys = empty_kv_cache();
            let mut values = empty_kv_cache();
            let mut token_id = tokenizer.bos();
            let mut sample = Vec::new();
            for pos_id in BLOCK_SIZE.positions() {
                // 현재까지 생성한 prefix만 보고 다음 token 분포를 만든다.
                let logits = model.gpt(token_id, pos_id, &mut keys, &mut values);
                // temperature가 낮을수록 큰 logit에 확률이 더 몰린다.
                let scaled: Vec<Value> = logits
                    .into_iter()
                    .map(|logit| logit / temperature)
                    .collect();
                let probs = softmax(&scaled);
                token_id = sample_from_probs(&probs, rng);
                if token_id == tokenizer.bos() {
                    // BOS를 EOS로도 쓰므로 다시 나오면 샘플을 종료한다.
                    break;
                }
                // sentinel이 아닌 문자 token만 최종 문자열에 넣는다.
                sample.push(token_id);
            }
            tokenizer.decode(&sample)
        })
        .collect()
}

/// 각 layer가 아직 아무 token도 보지 않은 상태의 key/value cache를 만든다.
fn empty_kv_cache() -> KvCache {
    KvCache::empty(NUM_HIDDEN_LAYERS)
}

/// 두 `Value` vector의 dot product를 autograd 그래프 위에서 계산한다.
fn dot(a: &[Value], b: &[Value]) -> Value {
    a.iter()
        .zip(b)
        // 각 곱셈이 local gradient를 가진 노드로 기록된다.
        .map(|(ai, bi)| ai.clone() * bi.clone())
        .fold(Value::new(0.0), |acc, value| acc + value)
}

/// logits를 확률 분포로 바꾸는 안정화된 softmax다.
fn softmax(logits: &[Value]) -> Vec<Value> {
    // overflow를 줄이기 위해 가장 큰 logit을 빼는 표준 trick을 쓴다.
    let max_val = logits
        .iter()
        .map(Value::data)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<Value> = logits
        .iter()
        // max를 빼도 softmax 결과는 같고 exp 값만 안정화된다.
        .map(|logit| (logit.clone() - max_val).exp())
        .collect();
    let total = sum_values(&exps);
    // exp 값을 전체 합으로 나누어 확률 합이 1이 되게 한다.
    exps.into_iter().map(|exp| exp / total.clone()).collect()
}

/// LayerNorm을 단순화한 RMSNorm이다. 평균 제거 없이 root-mean-square scale만 맞춘다.
fn rmsnorm(x: &[Value]) -> Vec<Value> {
    // mean square를 scalar autograd 그래프 위에서 계산한다.
    let ms = x
        .iter()
        .map(|xi| xi.clone() * xi.clone())
        .fold(Value::new(0.0), |acc, value| acc + value)
        / x.len() as f64;
    // 작은 epsilon을 더해 0 벡터에서도 분모가 안전하게 유지되도록 한다.
    let scale = (ms + 1e-5).powf(-0.5);
    // 모든 hidden 차원에 같은 scale을 곱한다.
    x.iter().map(|xi| xi.clone() * scale.clone()).collect()
}

/// 여러 `Value`를 하나의 scalar 합으로 접는다.
fn sum_values(values: &[Value]) -> Value {
    values
        .iter()
        .cloned()
        .fold(Value::new(0.0), |acc, value| acc + value)
}

/// 확률 vector에서 하나의 token id를 뽑는 누적분포 sampling helper다.
fn sample_from_probs(probs: &[Value], rng: &mut impl Rng) -> TokenId {
    // 수치 오차로 음수가 된 확률은 sampling weight에서 0으로 clamp한다.
    let weights: Vec<f64> = probs.iter().map(|prob| prob.data().max(0.0)).collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        // 비정상 분포에서도 panic 대신 deterministic fallback을 쓴다.
        return TokenId::new(0);
    }

    // [0,total)에서 표를 하나 뽑고 앞에서부터 weight를 빼며 해당 bucket을 찾는다.
    let mut ticket = rng.random_range(0.0..total);
    for (index, weight) in weights.iter().enumerate() {
        if ticket <= *weight {
            return TokenId::new(index);
        }
        ticket -= weight;
    }
    // 부동소수점 경계 오차로 루프에서 못 잡은 경우 마지막 token으로 닫는다.
    TokenId::new(weights.len() - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// 테스트가 빠르게 끝나도록 아주 작은 이름 corpus를 만든다.
    fn tiny_docs() -> Vec<String> {
        vec!["ab".to_string(), "ba".to_string(), "aa".to_string()]
    }

    /// shape와 학습 경로를 반복 검증하기 위한 tiny tokenizer/model fixture다.
    fn tiny_tokenizer_and_model() -> (Tokenizer, Model, StdRng) {
        // fixture도 실제 생성 경로를 타게 해서 production 초기화와 테스트가 갈라지지 않게 한다.
        let tokenizer = Tokenizer::new(&tiny_docs());
        let mut rng = StdRng::seed_from_u64(RNG_SEED);
        let model = Model::new(tokenizer.vocab_size(), &mut rng);
        (tokenizer, model, rng)
    }

    #[test]
    /// LLM 도메인 값들이 일반 `usize`가 아니라 의미 있는 newtype으로 노출되는지 검증한다.
    fn llm_domain_newtypes_preserve_underlying_indices() {
        // 차원 타입은 matrix helper 경계에서만 원시 길이로 변환된다.
        assert_eq!(VocabSize::new(7).matrix_dim(), 7);
        assert_eq!(BlockSize::new(11).matrix_dim(), 11);
        assert_eq!(HiddenSize::new(13).matrix_dim(), 13);
        assert_eq!(IntermediateSize::new(32).matrix_dim(), 32);

        // 개수와 index 타입은 iterator/helper를 통해 의미 있는 id를 만든다.
        assert_eq!(
            NumHiddenLayers::new(2).indices().collect::<Vec<_>>(),
            vec![LayerIndex::new(0), LayerIndex::new(1)]
        );
        assert_eq!(
            NumAttentionHeads::new(2).indices().collect::<Vec<_>>(),
            vec![AttentionHeadIndex::new(0), AttentionHeadIndex::new(1)]
        );
        assert_eq!(TrainSteps::new(100).indices().count(), 100);
        assert_eq!(SampleCount::new(9).indices().count(), 9);
        assert_eq!(AdamStep::new(6).as_i32(), 6);
        assert_eq!(AutogradNodeId::new(123), AutogradNodeId::new(123));
    }

    #[test]
    /// LLM count newtype들이 사용자 출력에서 숫자로 표시되는지 검증한다.
    fn llm_count_newtypes_display_as_numbers() {
        // CLI 출력에서는 count newtype이 내부 숫자처럼 읽혀야 한다.
        assert_eq!(format!("{}", VocabSize::new(7)), "7");
        assert_eq!(format!("{}", BlockSize::new(11)), "11");
        assert_eq!(format!("{}", HiddenSize::new(13)), "13");
        assert_eq!(format!("{}", TrainSteps::new(100)), "100");
    }

    #[test]
    /// LLM newtype들이 호출부에서 원시 숫자로 풀리지 않고 도메인 helper로 쓰이는지 검증한다.
    fn llm_domain_newtypes_provide_semantic_helpers() {
        // token/position id는 직접 `usize`로 바꾸지 않고 collection 접근에 사용할 수 있어야 한다.
        let values = vec![10, 20, 30];

        assert_eq!(*TokenId::new(1).get(&values), 20);
        assert_eq!(*PositionId::new(2).get(&values), 30);
        assert_eq!(PositionId::new(1).next(), PositionId::new(2));

        // block/head 크기는 도메인 index iterator를 만들어 forward loop에서 그대로 사용할 수 있어야 한다.
        let positions: Vec<PositionId> = BlockSize::new(4).positions_up_to(2).collect();
        let heads: Vec<AttentionHeadIndex> = NumAttentionHeads::new(2).indices().collect();

        assert_eq!(positions, vec![PositionId::new(0), PositionId::new(1)]);
        assert_eq!(
            heads,
            vec![AttentionHeadIndex::new(0), AttentionHeadIndex::new(1)]
        );
        assert_eq!(
            AttentionHeadIndex::new(2).hidden_range(HeadDim::new(4)),
            8..12
        );
    }

    #[test]
    /// 공유된 `Value` 노드에서 gradient가 덮어써지지 않고 누적되는지 검증한다.
    fn backward_accumulates_gradients_through_shared_value() {
        // 같은 값 `x`가 그래프에서 여러 번 쓰일 때 각 경로의 미분이 모두 더해져야 한다.
        let x = Value::new(3.0);

        let y = x.clone() * x.clone() + x.clone();
        y.backward();

        assert!((x.grad() - 7.0).abs() < 1e-9);
    }

    #[test]
    /// 기본 scalar 연산들의 local gradient가 backward 경로에 연결되는지 검증한다.
    fn scalar_ops_propagate_expected_local_gradients() {
        // log, exp, relu, 나눗셈을 조합해도 스칼라 autograd가 유한한 gradient를 만든다.
        let x = Value::new(2.0);
        let y = ((x.clone().log().exp() / 4.0) + x.clone().relu()).powf(2.0);

        y.backward();

        assert!(y.data().is_finite());
        assert!(x.grad().is_finite());
        assert!(x.grad() > 0.0);
    }

    #[test]
    /// 왼쪽 scalar 상수 연산도 `Value` 그래프에 연결되는지 검증한다.
    fn scalar_left_hand_ops_produce_value_nodes() {
        // scalar가 왼쪽에 있어도 `Value` 결과가 만들어져 같은 autograd 경로를 타야 한다.
        let x = Value::new(2.0);
        let y = (3.0 + x.clone()) + (3.0 * x.clone()) + (3.0 - x.clone()) + (8.0 / x.clone());

        y.backward();

        assert!((y.data() - 16.0).abs() < 1e-9);
        assert!(x.grad().is_finite());
    }

    #[test]
    /// softmax forward 결과가 확률 분포로 정규화되는지 검증한다.
    fn softmax_outputs_sum_to_one() {
        // softmax는 어떤 logits가 들어와도 확률 합을 1로 정규화해야 한다.
        let logits = vec![Value::new(1.0), Value::new(2.0), Value::new(3.0)];
        let probs = softmax(&logits);
        let total: f64 = probs.iter().map(Value::data).sum();

        assert!((total - 1.0).abs() < 1e-9);
    }

    #[test]
    /// cross entropy 형태 손실에서 logits까지 gradient가 돌아오는지 검증한다.
    fn softmax_backward_reaches_logits() {
        // cross entropy 형태의 손실에서 softmax 입력 logits까지 gradient가 흘러야 학습이 가능하다.
        let logits = vec![Value::new(0.2), Value::new(-0.1), Value::new(0.5)];
        let probs = softmax(&logits);
        let loss = -probs[2].clone().log();

        loss.backward();

        assert!(logits.iter().all(|logit| logit.grad().is_finite()));
        assert!(logits[2].grad() < 0.0);
    }

    #[test]
    /// RMSNorm이 hidden vector의 scale을 안정화하는지 검증한다.
    fn rmsnorm_keeps_vector_scale_near_one() {
        // RMSNorm은 벡터의 root-mean-square 크기를 거의 1로 맞춘다.
        let x = vec![Value::new(3.0), Value::new(4.0)];
        let y = rmsnorm(&x);
        let rms = ((y[0].data() * y[0].data() + y[1].data() * y[1].data()) / 2.0).sqrt();

        assert!((rms - 1.0).abs() < 1e-5);
    }

    #[test]
    /// `WeightMatrix::linear`가 row별 dot product를 계산하는지 검증한다.
    fn linear_computes_matrix_vector_product() {
        // linear는 각 row와 입력 벡터의 dot product를 반환해야 한다.
        let x = vec![Value::new(2.0), Value::new(3.0)];
        let w = WeightMatrix::from_rows(vec![
            vec![Value::new(1.0), Value::new(2.0)],
            vec![Value::new(-1.0), Value::new(0.5)],
        ]);

        let y = w.linear(&x);

        assert_eq!(y.len(), 2);
        assert!((y[0].data() - 8.0).abs() < 1e-9);
        assert!((y[1].data() + 0.5).abs() < 1e-9);
    }

    #[test]
    /// `WeightMatrix`가 학습 파라미터 행렬의 row 접근, linear, params 수집을 맡는지 검증한다.
    fn weight_matrix_owns_rows_linear_and_params() {
        // 학습 가능한 행렬은 `Vec<Vec<Value>>`를 밖으로 노출하지 않고 자체 API로 사용되어야 한다.
        let x = vec![Value::new(2.0), Value::new(3.0)];
        let w = WeightMatrix::from_rows(vec![
            vec![Value::new(1.0), Value::new(2.0)],
            vec![Value::new(-1.0), Value::new(0.5)],
        ]);
        let mut params = Vec::new();

        let y = w.linear(&x);
        w.extend_params(&mut params);

        assert_eq!(w.row(TokenId::new(1)).len(), 2);
        assert_eq!(y.len(), 2);
        assert!((y[0].data() - 8.0).abs() < 1e-9);
        assert!((y[1].data() + 0.5).abs() < 1e-9);
        assert_eq!(params.len(), 4);
    }

    #[test]
    /// tokenizer가 makemore식 문자 token과 양끝 sentinel을 유지하는지 검증한다.
    fn tokenizer_wraps_documents_with_bos_and_decodes_characters() {
        // 문서는 Python 원본처럼 BOS 토큰으로 시작하고 BOS 토큰으로 끝나야 한다.
        let docs = vec!["ab".to_string(), "ba".to_string()];
        let tokenizer = Tokenizer::new(&docs);
        let tokens = tokenizer.encode_doc("ab");

        assert_eq!(
            tokens,
            vec![
                tokenizer.bos(),
                TokenId::new(0),
                TokenId::new(1),
                tokenizer.bos()
            ]
        );
        assert_eq!(tokenizer.decode(&tokens[1..3]), "ab");
    }

    #[test]
    /// corpus parser가 사람이 만든 텍스트 파일의 공백/빈 줄을 제거하는지 검증한다.
    fn parse_docs_trims_and_drops_empty_lines() {
        // 입력 파일 파서는 빈 줄을 학습 문서로 취급하지 않아야 한다.
        let docs = parse_docs("  anna\n\nbob  \n   \n");

        assert_eq!(docs, vec!["anna".to_string(), "bob".to_string()]);
    }

    #[test]
    /// `input.txt`가 이미 있으면 네트워크를 타지 않는 cache 경로를 검증한다.
    fn load_docs_reads_existing_file_without_downloading() {
        // 이미 input 파일이 있으면 네트워크 대신 로컬 파일만 읽는다.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("시계는 UNIX epoch 이후여야 합니다")
            .as_nanos();
        // 테스트끼리 충돌하지 않게 timestamp 기반 임시 디렉터리를 쓴다.
        let dir = std::env::temp_dir().join(format!("microgpt-rs-test-{stamp}"));
        fs::create_dir_all(&dir).expect("테스트 임시 디렉터리를 만들 수 있어야 합니다");
        let path = dir.join("input.txt");
        fs::write(&path, "amy\nbob\n").expect("테스트 입력 파일을 쓸 수 있어야 합니다");

        let docs = load_docs(&path).expect("기존 입력 파일은 바로 읽혀야 합니다");

        assert_eq!(docs, vec!["amy".to_string(), "bob".to_string()]);
        fs::remove_dir_all(dir).expect("테스트 임시 디렉터리를 지울 수 있어야 합니다");
    }

    #[test]
    /// 모델 파라미터 수가 embedding, attention, MLP, head shape 계산과 맞는지 검증한다.
    fn model_has_expected_parameter_count() {
        // Python 원본과 같은 차원에서 파라미터 수가 구조 계산과 일치해야 한다.
        let (tokenizer, model, _) = tiny_tokenizer_and_model();
        let vocab = tokenizer.vocab_size().matrix_dim();
        let hidden = HIDDEN_SIZE.matrix_dim();
        let intermediate = INTERMEDIATE_SIZE.matrix_dim();
        let expected = vocab * hidden
            + BLOCK_SIZE.matrix_dim() * hidden
            + vocab * hidden
            + NUM_HIDDEN_LAYERS.indices().count()
                * (4 * hidden * hidden + intermediate * hidden + hidden * intermediate);

        assert_eq!(model.params().len(), expected);
    }

    #[test]
    /// 한 token forward가 logits와 KV cache shape를 올바르게 만드는지 검증한다.
    fn gpt_returns_one_logit_per_token_and_extends_cache() {
        // 한 토큰 forward는 vocab 크기만큼 logits를 만들고 layer별 KV cache를 한 칸 늘린다.
        let (tokenizer, model, _) = tiny_tokenizer_and_model();
        let mut keys = empty_kv_cache();
        let mut values = empty_kv_cache();

        let logits = model.gpt(tokenizer.bos(), PositionId::new(0), &mut keys, &mut values);

        let first_layer = LayerIndex::new(0);
        assert_eq!(logits.len(), tokenizer.vocab_size().matrix_dim());
        assert_eq!(keys.layer(first_layer).len(), 1);
        assert_eq!(values.layer(first_layer).len(), 1);
        assert_eq!(keys.layer(first_layer)[0].len(), HIDDEN_SIZE.matrix_dim());
        assert_eq!(values.layer(first_layer)[0].len(), HIDDEN_SIZE.matrix_dim());
    }

    #[test]
    /// 문서 loss가 finite이고 모델 파라미터까지 gradient를 전파하는지 검증한다.
    fn document_loss_is_finite_and_backpropagates_to_parameters() {
        // 문서 손실은 유한해야 하며 backward 후 최소 하나 이상의 파라미터 gradient가 생겨야 한다.
        let (tokenizer, model, _) = tiny_tokenizer_and_model();
        let tokens = tokenizer.encode_doc("ab");
        let loss = document_loss(&model, &tokens);

        loss.backward();

        assert!(loss.data().is_finite());
        assert!(model.params().iter().any(|param| param.grad().abs() > 0.0));
    }

    #[test]
    /// Adam update가 파라미터와 gradient buffer를 동시에 갱신하는지 검증한다.
    fn adam_update_changes_parameter_and_clears_gradient() {
        // Adam update는 gradient가 있는 파라미터 값을 바꾸고 다음 step을 위해 gradient를 0으로 지운다.
        let param = Value::new(1.0);
        let loss = param.clone() * param.clone();
        loss.backward();
        let before = param.data();
        let mut adam = Adam::new(vec![param.clone()]);

        adam.update(LEARNING_RATE);

        assert_ne!(param.data(), before);
        assert_eq!(param.grad(), 0.0);
    }

    #[test]
    /// 실제 `train` entrypoint 한 step이 loss 계산과 optimizer를 연결하는지 검증한다.
    fn one_training_step_changes_model_loss_path() {
        // 실제 train 경로 한 step이 모델 파라미터를 갱신하고 유한한 loss를 반환하는지 확인한다.
        let docs = tiny_docs();
        let (tokenizer, model, _) = tiny_tokenizer_and_model();
        let first_param = model.params()[0].data();

        let loss = train(&model, &tokenizer, &docs, TrainSteps::new(1), false);

        assert!(loss.is_finite());
        assert_ne!(model.params()[0].data(), first_param);
    }

    #[test]
    /// 학습 진행 출력 경로가 한 step 학습과 함께 동작하는지 검증한다.
    fn one_training_step_can_print_progress() {
        // CLI entrypoint가 쓰는 진행 출력 경로도 같은 학습 루프에서 유한한 loss를 반환해야 한다.
        let docs = tiny_docs();
        let (tokenizer, model, _) = tiny_tokenizer_and_model();

        let loss = train(&model, &tokenizer, &docs, TrainSteps::new(1), true);

        assert!(loss.is_finite());
    }

    #[test]
    /// 확률 합이 0인 비정상 분포에서 sampling fallback이 안전한지 검증한다.
    fn sample_from_probs_respects_zero_weight_fallback() {
        // 모든 확률이 0이면 panic 없이 첫 토큰으로 fallback한다.
        let mut rng = StdRng::seed_from_u64(RNG_SEED);
        let probs = vec![Value::new(0.0), Value::new(0.0)];

        assert_eq!(sample_from_probs(&probs, &mut rng), TokenId::new(0));
    }

    #[test]
    /// 0 weight token이 sampling 결과로 나오지 않는지 검증한다.
    fn sample_from_probs_never_selects_zero_weight_token() {
        // 0 가중치 토큰은 선택되지 않아야 하므로 확률 샘플러가 비활성 토큰을 건너뛰는지 확인한다.
        let mut rng = StdRng::seed_from_u64(RNG_SEED);
        let probs = vec![Value::new(0.0), Value::new(1.0), Value::new(0.0)];

        for _ in 0..16 {
            assert_eq!(sample_from_probs(&probs, &mut rng), TokenId::new(1));
        }
    }

    #[test]
    /// autoregressive 샘플 생성 루프가 요청한 개수와 block limit을 지키는지 검증한다.
    fn generate_samples_returns_requested_count() {
        // 추론 루프는 요청한 개수만큼 문자열 샘플을 반환해야 한다.
        let (tokenizer, model, mut rng) = tiny_tokenizer_and_model();

        let samples = generate_samples(
            &model,
            &tokenizer,
            &mut rng,
            SampleCount::new(3),
            TEMPERATURE,
        );

        assert_eq!(samples.len(), 3);
        assert!(
            samples
                .iter()
                .all(|sample| sample.len() <= BLOCK_SIZE.positions().count())
        );
    }
}
