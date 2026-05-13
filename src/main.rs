use rand::prelude::*;
use rand_distr::{Distribution, Normal};
use std::cell::RefCell;
use std::collections::HashSet;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::path::Path;
use std::rc::Rc;

const INPUT_PATH: &str = "input.txt";
const NAMES_URL: &str = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt";
const RNG_SEED: u64 = 42;

const N_LAYER: usize = 1;
const N_EMBD: usize = 16;
const BLOCK_SIZE: usize = 16;
const N_HEAD: usize = 4;
const HEAD_DIM: usize = N_EMBD / N_HEAD;

const NUM_STEPS: usize = 1000;
const LEARNING_RATE: f64 = 0.01;
const BETA1: f64 = 0.85;
const BETA2: f64 = 0.99;
const EPS_ADAM: f64 = 1e-8;
const TEMPERATURE: f64 = 0.5;
const NUM_SAMPLES: usize = 20;

type Matrix = Vec<Vec<Value>>;
type KvCache = Vec<Vec<Vec<Value>>>;

#[derive(Clone)]
struct Value(Rc<RefCell<Node>>);

struct Node {
    data: f64,
    grad: f64,
    children: Vec<Value>,
    local_grads: Vec<f64>,
}

impl Value {
    fn new(data: f64) -> Self {
        Self::with_children(data, Vec::new(), Vec::new())
    }

    fn with_children(data: f64, children: Vec<Value>, local_grads: Vec<f64>) -> Self {
        Self(Rc::new(RefCell::new(Node {
            data,
            grad: 0.0,
            children,
            local_grads,
        })))
    }

    fn data(&self) -> f64 {
        self.0.borrow().data
    }

    fn set_data(&self, data: f64) {
        self.0.borrow_mut().data = data;
    }

    fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    fn add_grad(&self, grad: f64) {
        self.0.borrow_mut().grad += grad;
    }

    fn zero_grad(&self) {
        self.0.borrow_mut().grad = 0.0;
    }

    fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }

    fn powf(self, power: f64) -> Self {
        let data = self.data();
        Self::with_children(
            data.powf(power),
            vec![self],
            vec![power * data.powf(power - 1.0)],
        )
    }

    fn log(self) -> Self {
        let data = self.data();
        Self::with_children(data.ln(), vec![self], vec![1.0 / data])
    }

    fn exp(self) -> Self {
        let data = self.data().exp();
        Self::with_children(data, vec![self], vec![data])
    }

    fn relu(self) -> Self {
        let data = self.data();
        Self::with_children(data.max(0.0), vec![self], vec![f64::from(data > 0.0)])
    }

    fn backward(&self) {
        fn build_topo(value: &Value, visited: &mut HashSet<usize>, topo: &mut Vec<Value>) {
            if visited.insert(value.id()) {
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

        self.0.borrow_mut().grad = 1.0;
        for value in topo.into_iter().rev() {
            let (children, local_grads, grad) = {
                let node = value.0.borrow();
                (node.children.clone(), node.local_grads.clone(), node.grad)
            };
            for (child, local_grad) in children.into_iter().zip(local_grads) {
                child.add_grad(local_grad * grad);
            }
        }
    }
}

impl Add for Value {
    type Output = Value;

    fn add(self, other: Value) -> Value {
        Value::with_children(
            self.data() + other.data(),
            vec![self, other],
            vec![1.0, 1.0],
        )
    }
}

impl Add<f64> for Value {
    type Output = Value;

    fn add(self, other: f64) -> Value {
        self + Value::new(other)
    }
}

impl Add<Value> for f64 {
    type Output = Value;

    fn add(self, other: Value) -> Value {
        Value::new(self) + other
    }
}

impl Mul for Value {
    type Output = Value;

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
    type Output = Value;

    fn mul(self, other: f64) -> Value {
        self * Value::new(other)
    }
}

impl Mul<Value> for f64 {
    type Output = Value;

    fn mul(self, other: Value) -> Value {
        Value::new(self) * other
    }
}

impl Neg for Value {
    type Output = Value;

    fn neg(self) -> Value {
        self * -1.0
    }
}

impl Sub for Value {
    type Output = Value;

    fn sub(self, other: Value) -> Value {
        self + (-other)
    }
}

impl Sub<f64> for Value {
    type Output = Value;

    fn sub(self, other: f64) -> Value {
        self - Value::new(other)
    }
}

impl Sub<Value> for f64 {
    type Output = Value;

    fn sub(self, other: Value) -> Value {
        Value::new(self) - other
    }
}

impl Div for Value {
    type Output = Value;

    fn div(self, other: Value) -> Value {
        self * other.powf(-1.0)
    }
}

impl Div<f64> for Value {
    type Output = Value;

    fn div(self, other: f64) -> Value {
        self / Value::new(other)
    }
}

impl Div<Value> for f64 {
    type Output = Value;

    fn div(self, other: Value) -> Value {
        Value::new(self) / other
    }
}

struct Tokenizer {
    chars: Vec<char>,
    bos: usize,
}

impl Tokenizer {
    fn new(docs: &[String]) -> Self {
        let mut chars: Vec<char> = docs.iter().flat_map(|doc| doc.chars()).collect();
        chars.sort_unstable();
        chars.dedup();
        let bos = chars.len();
        Self { chars, bos }
    }

    fn bos(&self) -> usize {
        self.bos
    }

    fn vocab_size(&self) -> usize {
        self.chars.len() + 1
    }

    fn encode_doc(&self, doc: &str) -> Vec<usize> {
        let mut tokens = Vec::with_capacity(doc.chars().count() + 2);
        tokens.push(self.bos);
        tokens.extend(doc.chars().map(|ch| {
            self.chars
                .iter()
                .position(|known| *known == ch)
                .expect("토크나이저에 없는 문자가 입력되었습니다")
        }));
        tokens.push(self.bos);
        tokens
    }

    fn decode(&self, tokens: &[usize]) -> String {
        tokens.iter().map(|token| self.char_at(*token)).collect()
    }

    fn char_at(&self, token: usize) -> char {
        self.chars[token]
    }
}

struct Model {
    wte: Matrix,
    wpe: Matrix,
    layers: Vec<Layer>,
    lm_head: Matrix,
}

struct Layer {
    attn_wq: Matrix,
    attn_wk: Matrix,
    attn_wv: Matrix,
    attn_wo: Matrix,
    mlp_fc1: Matrix,
    mlp_fc2: Matrix,
}

impl Model {
    fn new(vocab_size: usize, rng: &mut impl Rng) -> Self {
        Self {
            wte: matrix(vocab_size, N_EMBD, 0.08, rng),
            wpe: matrix(BLOCK_SIZE, N_EMBD, 0.08, rng),
            layers: (0..N_LAYER).map(|_| Layer::new(rng)).collect(),
            lm_head: matrix(vocab_size, N_EMBD, 0.08, rng),
        }
    }

    fn params(&self) -> Vec<Value> {
        let mut params = Vec::new();
        extend_params(&mut params, &self.wte);
        extend_params(&mut params, &self.wpe);
        for layer in &self.layers {
            extend_params(&mut params, &layer.attn_wq);
            extend_params(&mut params, &layer.attn_wk);
            extend_params(&mut params, &layer.attn_wv);
            extend_params(&mut params, &layer.attn_wo);
            extend_params(&mut params, &layer.mlp_fc1);
            extend_params(&mut params, &layer.mlp_fc2);
        }
        extend_params(&mut params, &self.lm_head);
        params
    }

    fn gpt(
        &self,
        token_id: usize,
        pos_id: usize,
        keys: &mut KvCache,
        values: &mut KvCache,
    ) -> Vec<Value> {
        let tok_emb = &self.wte[token_id];
        let pos_emb = &self.wpe[pos_id];
        let mut x: Vec<Value> = tok_emb
            .iter()
            .zip(pos_emb)
            .map(|(token, pos)| token.clone() + pos.clone())
            .collect();
        x = rmsnorm(&x);

        for (layer_index, layer) in self.layers.iter().enumerate() {
            let x_residual = x.clone();
            x = rmsnorm(&x);
            let q = linear(&x, &layer.attn_wq);
            let k = linear(&x, &layer.attn_wk);
            let v = linear(&x, &layer.attn_wv);
            keys[layer_index].push(k.clone());
            values[layer_index].push(v.clone());

            let mut x_attn = Vec::with_capacity(N_EMBD);
            for head in 0..N_HEAD {
                let start = head * HEAD_DIM;
                let q_head = &q[start..start + HEAD_DIM];
                let key_heads: Vec<&[Value]> = keys[layer_index]
                    .iter()
                    .map(|key| &key[start..start + HEAD_DIM])
                    .collect();
                let value_heads: Vec<&[Value]> = values[layer_index]
                    .iter()
                    .map(|value| &value[start..start + HEAD_DIM])
                    .collect();

                let attn_logits: Vec<Value> = key_heads
                    .iter()
                    .map(|key_head| dot(q_head, key_head) / (HEAD_DIM as f64).sqrt())
                    .collect();
                let attn_weights = softmax(&attn_logits);
                for dim in 0..HEAD_DIM {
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

            x = linear(&x_attn, &layer.attn_wo)
                .into_iter()
                .zip(x_residual)
                .map(|(a, b)| a + b)
                .collect();

            let x_residual = x.clone();
            x = rmsnorm(&x);
            x = linear(&x, &layer.mlp_fc1);
            x = x.into_iter().map(Value::relu).collect();
            x = linear(&x, &layer.mlp_fc2)
                .into_iter()
                .zip(x_residual)
                .map(|(a, b)| a + b)
                .collect();
        }

        linear(&x, &self.lm_head)
    }
}

impl Layer {
    fn new(rng: &mut impl Rng) -> Self {
        Self {
            attn_wq: matrix(N_EMBD, N_EMBD, 0.08, rng),
            attn_wk: matrix(N_EMBD, N_EMBD, 0.08, rng),
            attn_wv: matrix(N_EMBD, N_EMBD, 0.08, rng),
            attn_wo: matrix(N_EMBD, N_EMBD, 0.08, rng),
            mlp_fc1: matrix(4 * N_EMBD, N_EMBD, 0.08, rng),
            mlp_fc2: matrix(N_EMBD, 4 * N_EMBD, 0.08, rng),
        }
    }
}

struct Adam {
    params: Vec<Value>,
    m: Vec<f64>,
    v: Vec<f64>,
    step: usize,
}

impl Adam {
    fn new(params: Vec<Value>) -> Self {
        Self {
            m: vec![0.0; params.len()],
            v: vec![0.0; params.len()],
            params,
            step: 0,
        }
    }

    fn update(&mut self, lr_t: f64) {
        self.step += 1;
        for (index, param) in self.params.iter().enumerate() {
            let grad = param.grad();
            self.m[index] = BETA1 * self.m[index] + (1.0 - BETA1) * grad;
            self.v[index] = BETA2 * self.v[index] + (1.0 - BETA2) * grad * grad;
            let m_hat = self.m[index] / (1.0 - BETA1.powi(self.step as i32));
            let v_hat = self.v[index] / (1.0 - BETA2.powi(self.step as i32));
            param.set_data(param.data() - lr_t * m_hat / (v_hat.sqrt() + EPS_ADAM));
            param.zero_grad();
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut rng = StdRng::seed_from_u64(RNG_SEED);
    let mut docs = load_docs(INPUT_PATH)?;
    docs.shuffle(&mut rng);
    println!("문서 수: {}", docs.len());

    let tokenizer = Tokenizer::new(&docs);
    println!("어휘 크기: {}", tokenizer.vocab_size());

    let model = Model::new(tokenizer.vocab_size(), &mut rng);
    let params = model.params();
    println!("파라미터 수: {}", params.len());

    train(&model, &tokenizer, &docs, NUM_STEPS, true);

    println!("\n--- 추론: 새로 생성한 이름 ---");
    for (sample_index, sample) in
        generate_samples(&model, &tokenizer, &mut rng, NUM_SAMPLES, TEMPERATURE)
            .into_iter()
            .enumerate()
    {
        println!("샘플 {:2}: {}", sample_index + 1, sample);
    }

    Ok(())
}

fn load_docs(path: impl AsRef<Path>) -> Result<Vec<String>, Box<dyn Error>> {
    let path = path.as_ref();
    if !path.exists() {
        println!("입력 파일이 없어 데이터셋을 다운로드합니다: {NAMES_URL}");
        let text = reqwest::blocking::get(NAMES_URL)?
            .error_for_status()?
            .text()?;
        fs::write(path, text)?;
    }
    Ok(parse_docs(&fs::read_to_string(path)?))
}

fn parse_docs(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn train(
    model: &Model,
    tokenizer: &Tokenizer,
    docs: &[String],
    steps: usize,
    print_progress: bool,
) -> f64 {
    let mut adam = Adam::new(model.params());
    let mut last_loss = 0.0;
    for step in 0..steps {
        let tokens = tokenizer.encode_doc(&docs[step % docs.len()]);
        let loss = document_loss(model, &tokens);
        last_loss = loss.data();
        loss.backward();

        let lr_t = LEARNING_RATE * (1.0 - step as f64 / steps as f64);
        adam.update(lr_t);

        if print_progress {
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

fn document_loss(model: &Model, tokens: &[usize]) -> Value {
    let n = BLOCK_SIZE.min(tokens.len() - 1);
    let mut keys = empty_kv_cache();
    let mut values = empty_kv_cache();
    let losses: Vec<Value> = (0..n)
        .map(|pos_id| {
            let token_id = tokens[pos_id];
            let target_id = tokens[pos_id + 1];
            let logits = model.gpt(token_id, pos_id, &mut keys, &mut values);
            let probs = softmax(&logits);
            -probs[target_id].clone().log()
        })
        .collect();
    sum_values(&losses) / n as f64
}

fn generate_samples(
    model: &Model,
    tokenizer: &Tokenizer,
    rng: &mut impl Rng,
    count: usize,
    temperature: f64,
) -> Vec<String> {
    (0..count)
        .map(|_| {
            let mut keys = empty_kv_cache();
            let mut values = empty_kv_cache();
            let mut token_id = tokenizer.bos();
            let mut sample = Vec::new();
            for pos_id in 0..BLOCK_SIZE {
                let logits = model.gpt(token_id, pos_id, &mut keys, &mut values);
                let scaled: Vec<Value> = logits
                    .into_iter()
                    .map(|logit| logit / temperature)
                    .collect();
                let probs = softmax(&scaled);
                token_id = sample_from_probs(&probs, rng);
                if token_id == tokenizer.bos() {
                    break;
                }
                sample.push(token_id);
            }
            tokenizer.decode(&sample)
        })
        .collect()
}

fn empty_kv_cache() -> KvCache {
    vec![Vec::new(); N_LAYER]
}

fn matrix(nout: usize, nin: usize, std: f64, rng: &mut impl Rng) -> Matrix {
    let normal = Normal::new(0.0, std).expect("정규분포 표준편차는 양수여야 합니다");
    (0..nout)
        .map(|_| (0..nin).map(|_| Value::new(normal.sample(rng))).collect())
        .collect()
}

fn extend_params(params: &mut Vec<Value>, matrix: &Matrix) {
    params.extend(matrix.iter().flat_map(|row| row.iter().cloned()));
}

fn linear(x: &[Value], w: &Matrix) -> Vec<Value> {
    w.iter().map(|row| dot(row, x)).collect()
}

fn dot(a: &[Value], b: &[Value]) -> Value {
    a.iter()
        .zip(b)
        .map(|(ai, bi)| ai.clone() * bi.clone())
        .fold(Value::new(0.0), |acc, value| acc + value)
}

fn softmax(logits: &[Value]) -> Vec<Value> {
    let max_val = logits
        .iter()
        .map(Value::data)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<Value> = logits
        .iter()
        .map(|logit| (logit.clone() - max_val).exp())
        .collect();
    let total = sum_values(&exps);
    exps.into_iter().map(|exp| exp / total.clone()).collect()
}

fn rmsnorm(x: &[Value]) -> Vec<Value> {
    let ms = x
        .iter()
        .map(|xi| xi.clone() * xi.clone())
        .fold(Value::new(0.0), |acc, value| acc + value)
        / x.len() as f64;
    let scale = (ms + 1e-5).powf(-0.5);
    x.iter().map(|xi| xi.clone() * scale.clone()).collect()
}

fn sum_values(values: &[Value]) -> Value {
    values
        .iter()
        .cloned()
        .fold(Value::new(0.0), |acc, value| acc + value)
}

fn sample_from_probs(probs: &[Value], rng: &mut impl Rng) -> usize {
    let weights: Vec<f64> = probs.iter().map(|prob| prob.data().max(0.0)).collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return 0;
    }

    let mut ticket = rng.random_range(0.0..total);
    for (index, weight) in weights.iter().enumerate() {
        if ticket <= *weight {
            return index;
        }
        ticket -= weight;
    }
    weights.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tiny_docs() -> Vec<String> {
        vec!["ab".to_string(), "ba".to_string(), "aa".to_string()]
    }

    fn tiny_tokenizer_and_model() -> (Tokenizer, Model, StdRng) {
        let tokenizer = Tokenizer::new(&tiny_docs());
        let mut rng = StdRng::seed_from_u64(RNG_SEED);
        let model = Model::new(tokenizer.vocab_size(), &mut rng);
        (tokenizer, model, rng)
    }

    #[test]
    fn backward_accumulates_gradients_through_shared_value() {
        // 같은 값 `x`가 그래프에서 여러 번 쓰일 때 각 경로의 미분이 모두 더해져야 한다.
        let x = Value::new(3.0);

        let y = x.clone() * x.clone() + x.clone();
        y.backward();

        assert!((x.grad() - 7.0).abs() < 1e-9);
    }

    #[test]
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
    fn softmax_outputs_sum_to_one() {
        // softmax는 어떤 logits가 들어와도 확률 합을 1로 정규화해야 한다.
        let logits = vec![Value::new(1.0), Value::new(2.0), Value::new(3.0)];
        let probs = softmax(&logits);
        let total: f64 = probs.iter().map(Value::data).sum();

        assert!((total - 1.0).abs() < 1e-9);
    }

    #[test]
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
    fn rmsnorm_keeps_vector_scale_near_one() {
        // RMSNorm은 벡터의 root-mean-square 크기를 거의 1로 맞춘다.
        let x = vec![Value::new(3.0), Value::new(4.0)];
        let y = rmsnorm(&x);
        let rms = ((y[0].data() * y[0].data() + y[1].data() * y[1].data()) / 2.0).sqrt();

        assert!((rms - 1.0).abs() < 1e-5);
    }

    #[test]
    fn linear_computes_matrix_vector_product() {
        // linear는 각 row와 입력 벡터의 dot product를 반환해야 한다.
        let x = vec![Value::new(2.0), Value::new(3.0)];
        let w = vec![
            vec![Value::new(1.0), Value::new(2.0)],
            vec![Value::new(-1.0), Value::new(0.5)],
        ];

        let y = linear(&x, &w);

        assert_eq!(y.len(), 2);
        assert!((y[0].data() - 8.0).abs() < 1e-9);
        assert!((y[1].data() + 0.5).abs() < 1e-9);
    }

    #[test]
    fn tokenizer_wraps_documents_with_bos_and_decodes_characters() {
        // 문서는 Python 원본처럼 BOS 토큰으로 시작하고 BOS 토큰으로 끝나야 한다.
        let docs = vec!["ab".to_string(), "ba".to_string()];
        let tokenizer = Tokenizer::new(&docs);
        let tokens = tokenizer.encode_doc("ab");

        assert_eq!(tokens, vec![tokenizer.bos(), 0, 1, tokenizer.bos()]);
        assert_eq!(tokenizer.decode(&tokens[1..3]), "ab");
    }

    #[test]
    fn parse_docs_trims_and_drops_empty_lines() {
        // 입력 파일 파서는 빈 줄을 학습 문서로 취급하지 않아야 한다.
        let docs = parse_docs("  anna\n\nbob  \n   \n");

        assert_eq!(docs, vec!["anna".to_string(), "bob".to_string()]);
    }

    #[test]
    fn load_docs_reads_existing_file_without_downloading() {
        // 이미 input 파일이 있으면 네트워크 대신 로컬 파일만 읽는다.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("시계는 UNIX epoch 이후여야 합니다")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("microgpt-rs-test-{stamp}"));
        fs::create_dir_all(&dir).expect("테스트 임시 디렉터리를 만들 수 있어야 합니다");
        let path = dir.join("input.txt");
        fs::write(&path, "amy\nbob\n").expect("테스트 입력 파일을 쓸 수 있어야 합니다");

        let docs = load_docs(&path).expect("기존 입력 파일은 바로 읽혀야 합니다");

        assert_eq!(docs, vec!["amy".to_string(), "bob".to_string()]);
        fs::remove_dir_all(dir).expect("테스트 임시 디렉터리를 지울 수 있어야 합니다");
    }

    #[test]
    fn model_has_expected_parameter_count() {
        // Python 원본과 같은 차원에서 파라미터 수가 구조 계산과 일치해야 한다.
        let (tokenizer, model, _) = tiny_tokenizer_and_model();
        let vocab = tokenizer.vocab_size();
        let expected = vocab * N_EMBD
            + BLOCK_SIZE * N_EMBD
            + vocab * N_EMBD
            + N_LAYER * (4 * N_EMBD * N_EMBD + 2 * (4 * N_EMBD * N_EMBD));

        assert_eq!(model.params().len(), expected);
    }

    #[test]
    fn gpt_returns_one_logit_per_token_and_extends_cache() {
        // 한 토큰 forward는 vocab 크기만큼 logits를 만들고 layer별 KV cache를 한 칸 늘린다.
        let (tokenizer, model, _) = tiny_tokenizer_and_model();
        let mut keys = empty_kv_cache();
        let mut values = empty_kv_cache();

        let logits = model.gpt(tokenizer.bos(), 0, &mut keys, &mut values);

        assert_eq!(logits.len(), tokenizer.vocab_size());
        assert_eq!(keys[0].len(), 1);
        assert_eq!(values[0].len(), 1);
        assert_eq!(keys[0][0].len(), N_EMBD);
        assert_eq!(values[0][0].len(), N_EMBD);
    }

    #[test]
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
    fn one_training_step_changes_model_loss_path() {
        // 실제 train 경로 한 step이 모델 파라미터를 갱신하고 유한한 loss를 반환하는지 확인한다.
        let docs = tiny_docs();
        let (tokenizer, model, _) = tiny_tokenizer_and_model();
        let first_param = model.params()[0].data();

        let loss = train(&model, &tokenizer, &docs, 1, false);

        assert!(loss.is_finite());
        assert_ne!(model.params()[0].data(), first_param);
    }

    #[test]
    fn sample_from_probs_respects_zero_weight_fallback() {
        // 모든 확률이 0이면 panic 없이 첫 토큰으로 fallback한다.
        let mut rng = StdRng::seed_from_u64(RNG_SEED);
        let probs = vec![Value::new(0.0), Value::new(0.0)];

        assert_eq!(sample_from_probs(&probs, &mut rng), 0);
    }

    #[test]
    fn sample_from_probs_never_selects_zero_weight_token() {
        // 0 가중치 토큰은 선택되지 않아야 하므로 확률 샘플러가 비활성 토큰을 건너뛰는지 확인한다.
        let mut rng = StdRng::seed_from_u64(RNG_SEED);
        let probs = vec![Value::new(0.0), Value::new(1.0), Value::new(0.0)];

        for _ in 0..16 {
            assert_eq!(sample_from_probs(&probs, &mut rng), 1);
        }
    }

    #[test]
    fn generate_samples_returns_requested_count() {
        // 추론 루프는 요청한 개수만큼 문자열 샘플을 반환해야 한다.
        let (tokenizer, model, mut rng) = tiny_tokenizer_and_model();

        let samples = generate_samples(&model, &tokenizer, &mut rng, 3, TEMPERATURE);

        assert_eq!(samples.len(), 3);
        assert!(samples.iter().all(|sample| sample.len() <= BLOCK_SIZE));
    }
}
