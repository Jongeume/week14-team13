# 13팀 - NumPy 2층 신경망 손글씨 숫자 인식

- 구조 : `784 -> Affine 128 -> ReLU -> Affine 10 -> Softmax + Cross Entropy`
- 결과 : 전체 테스트 36 passed · gradient check 상대 오차 ~1e-10 · MNIST 정확도 97.05%

---

## 1. 전체 흐름

![2층 신경망](docs/images/two-layer-nn.svg)

- 선 하나 = 가중치 하나 (W1 : 784 × 128 · W2 : 128 × 10)

```mermaid
flowchart LR
    X["입력 x<br/>(B, 784)"] --> A1["Affine 1<br/>(B, 128)"] --> R["ReLU<br/>(B, 128)"] --> A2["Affine 2<br/>logits (B, 10)"] --> L["Softmax + CE<br/>loss"]
    L -. "(y - t) / B" .-> A2 -. "dout" .-> R -. "mask" .-> A1
    A2 -. "dW2, db2" .-> U["Update : SGD<br/>W -= lr * dW"]
    A1 -. "dW1, db1" .-> U

    classDef fwd fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef loss fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef upd fill:#dcfce7,stroke:#16a34a,color:#14532d
    class X,A1,R,A2 fwd
    class L loss
    class U upd
```

- 실선 : Forward · 점선 : Backward (역전파) · 초록 : Update (경사하강법, Backward 와 별도 단계)
- 미니배치마다 `Forward -> Loss -> Backward -> Update`

---

## 2. 층마다 저장하는 것

forward 때 저장한 값 = backward 의 재료

| Layer | forward | 저장 | backward 에서 만드는 것 |
| --- | --- | --- | --- |
| Affine | `x @ W + b` | `x` | dW, db, dx |
| ReLU | `max(0, x)` | `mask` (`x <= 0`) | mask 칸은 0 |
| SoftmaxWithLoss | logits -> loss | `y_prob`, `y_true` | `(y_prob - one-hot) / B` |
| SGD (Update) | - | - | `W -= lr * dW` (제자리) |

---

## 3. 학습 기록에서 원리 이해까지

- 구현 · 테스트 통과와 원리 이해는 따로였다
- Day 별 막힌 지점을 이으면 하나의 학습 흐름

```mermaid
flowchart LR
    A["3.1 ReLU<br/>값의 전달"] --> B["3.2 역전파<br/>변화율의 전달"] --> C["3.3 경사하강법<br/>파라미터 갱신"]

    classDef step fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    class A,B,C step
```

<sub>표 : [학습 로그](docs/learning-log/jongeume.md) "막힌 지점" 요약 · "해석" 은 기록이 아닌 사후 분석</sub>

---
### 3.1 ReLU — 값의 전달

**핵심** 
- 원소를 제거하지 않고 값만 0. forward 때 저장한 mask 를 backward 가 재사용해, 같은 자리에서 forward 는 값을 · backward 는 gradient 를 막는다

| Day | ❌ 처음 생각                         | ✅ 바로잡은 것               |
| --: | ------------------------------- | ---------------------- |
|   1 | 30칸이 꺼지면 98칸만 다음 층으로 간다         | 값만 0. shape 그대로        |
|   2 | backward 에도 dout 에 `np.maximum` | 막을 자리는 forward 입력이 정한다 |
|   2 | mask 는 정답이 아닌 뉴런을 끈다            | 기준은 `x <= 0`. 정답과 무관   |


**왜 헷갈렸나** 
- 기록 (당시 가설) : "비활성화된 뉴런은 다음 계층으로 전달되지 않는다" · "forward 처럼 `np.maximum` 을 쓰면 된다"
- 해석 : 비활성화를 원소 제거로 봤고, forward 와 backward 가 막는 대상(값 / gradient)과 기준(입력 / 정답)을 구분하지 못했다


**신경망에서 역할** 
- 어떤 값이 다음 층으로 갈지, 어떤 gradient 가 앞 층으로 돌아갈지를 같은 mask 로 정한다


- 참고 : `x == 0` 에서 gradient 를 0 으로 두는 것은 구현 관례 (ReLU 는 0 에서 미분 불가)
- 다음 : mask 를 지나는 gradient 는 어디서 시작하나 → 3.2

---
### 3.2 역전파 — 변화율의 전달

**핵심** 
- 손실값(숫자)이 아니라 손실을 만든 함수를 미분한다. 
- 출발점 `(y - t) / B` 를 층마다 미분값과 곱해 앞 층으로 보내고, 그 과정에서 파라미터마다 gradient 를 만든다

| 단계    | 상태                                                      |
| ----- | ------------------------------------------------------- |
| 구현    | 테스트 3개 실패 (인덱싱 재할당 · 연산자 우선순위) → 수정 → 11개 통과            |
| 수식    | 결합 손실 `-x_k + log Σ e^{x_j}` 직접 정리, 항별 편미분은 AI 설명 참고    |
| 남은 질문 | 그래도 "backward 에서 왜 `y - t` 를 계산하나" 를 여러 번 질문            |
| 연결    | logits 의 gradient 가 Affine 2 → ReLU → Affine 1 역전파의 시작점 |

| Day | ❌ 처음 생각                  | ✅ 바로잡은 것                       |
| --: | ------------------------ | ------------------------------ |
|   2 | Backward = Forward 의 역연산 | 값을 되돌리지 않고, 함수의 미분값으로 gradient 를 계산 |
|   2 | 손실값(숫자)을 미분              | 손실을 만든 함수 전체를 logits 로 미분 → `y - t` |
|   2 | 테스트는 통과했지만 왜 `y - t` 를 계산하는지 모름 | logits 의 gradient = 역전파의 시작점 |
|   2 | 중간 연산이 있으니까 연쇄법칙이 필요     | 중간 미분값을 곱해서 잇는다 (`4 x 5 = 20`) |

**왜 헷갈렸나** 
- 기록 (당시 가설) : "중간 연산 과정이 있으니까 필요하다" · "Forward 에서 계산한 손실값을 미분하는 것이다"
- 해석 : 계산 방법에만 집중하고, 계산의 목적과 결과의 사용처를 놓쳤다


**신경망에서 역할** 
- 파라미터마다 "손실을 얼마나 바꾸는가"(dW, db)를 구한다


- 참고 : 실제 층에서는 곱셈이 행렬곱 + 배치 합으로 일어난다 (`dW = x.T @ dout`, `db = sum(dout, axis=0)`)
- 다음 : 이 gradient 로 파라미터를 어떻게 바꾸나 → 3.3

---
### 3.3 경사하강법 — 파라미터 갱신

**핵심**
- gradient 는 갱신량이 아니라 손실의 변화율. 
- 손실이 가장 가파르게 증가하는 방향이라 반대로 간다. 실제 갱신량 = `lr * gradient`

| Day | ❌ 처음 생각                                  | ✅ 바로잡은 것                       |
| --: | ---------------------------------------- | ------------------------------ |
|   1 | 손실값이 가중치를 늘릴지 줄일지 알려 준다                  | 방향은 gradient                   |
|   2 | −0.3 = 확률을 0.3 올리라는 뜻                    | 손실의 순간 변화율                     |
|   3 | gradient = 손실의 방향                        | 손실이 가장 가파르게 증가하는 방향 → 반대로      |
|   3 | 파라미터에서 gradient 를 그대로 뺀다 (`[1.5, -0.7]`) | `lr` 을 곱해 뺀다 (`[1.95, -0.97]`) |

**왜 헷갈렸나**
- 기록 (당시 가설) : "손실값이 가중치를 늘릴지 줄일지 알려 준다" · "정답 확률 1 에 닿으려면 0.3 만큼 올려야 한다" · "파라미터에서 gradient 를 그대로 빼면 된다"
- 해석 : 손실값과 변화율, 변화율과 실제 갱신량을 구분하지 못했다


**신경망에서 역할** : 역전파가 만든 gradient 를 실제 파라미터 변화로 바꾼다 → loss 0.4561 → 0.0903

---

## 4. 검증 결과

| 검증 | 결과 |
| --- | --- |
| 전체 테스트 | 36 passed |
| gradient check | 상대 오차 ~1e-10 (허용 1e-6) |
| MNIST baseline | loss 0.4561 -> 0.0903 · 정확도 97.05% |
| 학습 전 -> 후 (테스트 앞 10장) | 1/10 -> 9/10 |

MNIST baseline : hidden 128 · SGD lr 0.1 · batch 128 · 10 epoch

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| loss | 0.4561 | 0.2478 | 0.1990 | 0.1681 | 0.1464 | 0.1300 | 0.1169 | 0.1067 | 0.0979 | 0.0903 |

![MNIST baseline loss](docs/images/mnist-baseline-loss.png)

---

## 5. 문서

- [REPORT.md](REPORT.md) : 판단 근거 · 검증 · 오류와 해결
- [docs/learning-log/](docs/learning-log/) : 사람별 하루 학습 기록

---

## 6. 빠른 시작

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py

pytest tests/ -v
python tools/selfcheck.py --day 1
```

처음 전체 테스트가 실패하는 것은 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### 6.1 Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### 6.2 Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\mnist-lab
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### 6.3 Colab

`mnist_lab.ipynb`를 Colab에서 열고 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/mnist-lab`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 6.4 데이터

`python download_mnist.py`가 MNIST를 `data/mnist.npz`에 저장합니다. 노트북이나 `load_mnist()`를 처음 실행할 때도 파일이 없으면 자동으로 내려받습니다. `data/mnist.npz`는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

---

## 7. 과제 안내

딥러닝 프레임워크 없이 NumPy로 2층 신경망의 핵심 계산을 직접 구현하는 교육용 과제입니다.

목표는 MNIST 정확도 경쟁이 아닙니다. 다음 흐름을 코드, 수식, 배열 shape으로 설명하고 핵심 forward/backward 계산을 직접 작성하는 것이 목표입니다.

```text
입력 -> Affine -> ReLU -> Affine -> logits -> Softmax + Cross Entropy
     <-   dx   <-  dx  <-   dx   <- gradient

Forward -> Loss -> Backward -> Update
```

세부 과제 안내는 함께 배포된 과제 문서 「과제 - 신경망을 이용한 손글씨 숫자 인식」을 먼저 읽으세요.

### 7.1 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 1 | `src/layers.py` | `Affine.forward` |
| 1 | `src/activations.py` | `ReLU.forward` |
| 1 | `src/losses.py` | `SoftmaxWithLoss.forward` |
| 2 | `src/losses.py` | `SoftmaxWithLoss.backward` |
| 2 | `src/activations.py` | `ReLU.backward` |
| 2 | `src/layers.py` | `Affine.backward` |
| 3 | `src/optimizers.py` | `SGD.update` |
| 3 | `src/training.py` | `train()`의 Forward, Loss, Backward, Update 연결 |

`TwoLayerNet`, 데이터 처리, 미니배치, Adam, BatchNorm, Dropout, gradient check, 평가와 그래프 코드는 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

### 7.2 3일 진행

| Day | 주제 | 주요 검증 |
| ---: | --- | --- |
| 1 | Forward, logits, loss | 작은 배열 값, shape, 초기 loss |
| 2 | Backward와 chain rule | backward 실제 값, gradient check |
| 3 | SGD와 end-to-end 학습 | Synthetic Smoke, 전체 테스트, MNIST baseline 1회 |

- 정확도 임계값과 learning-rate·optimizer·hidden-size 비교는 필수가 아닙니다.
- 테스트를 빨리 통과했다면 추가 실험보다 수식, shape, 중간값, gradient 흐름을 먼저 설명하세요.
- 실제 MNIST에서는 고정 baseline을 한 번 실행해 loss 감소와 관찰 정확도만 기록합니다.

### 7.3 AI 활용

AI는 수식과 shape 설명, NumPy API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다. 받은 설명은 작은 배열, 단위 테스트, gradient check 중 하나로 직접 검증하고 `LEARNING_LOG.md`와 `REPORT.md`에 기록합니다.

### 7.4 완료 기준

```bash
python tools/selfcheck.py --all
```

다음을 모두 완료하면 과제를 마친 것입니다.

- 전체 테스트와 gradient check 통과
- Synthetic Smoke에서 loss 감소와 parameter 변화 확인
- MNIST baseline 1회 실행과 loss 변화 기록
- `REPORT.md`와 AI·참고 기록 작성
- 핵심 계산을 코드 없이 수식과 shape으로 설명

높은 정확도나 여러 설정 실험은 완료 기준이 아닙니다.
