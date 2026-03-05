# VLA Action Tokenizer Research

> VLA 모델의 action tokenizer 방식을 체계적으로 비교하고,
> 더 나은 tokenization 방법을 탐색한다.

---

## 배경 및 동기

**Action Tokenizer란?**
VLA 모델이 로봇의 움직임을 출력할 때, "숫자"를 바로 출력하는 게 아니라 **"토큰(token)"** 형태로 변환해서 출력합니다.
예를 들어 `"팔을 3cm 오른쪽으로"` 같은 연속적인 값을, 언어 모델이 이해할 수 있는 이산적인 기호로 바꾸는 과정이 **action tokenization**입니다.

**왜 이게 중요한가?**
- 너무 거칠게 토크나이즈하면 → 로봇 동작이 부정확해짐 (컵 못 잡음)
- 너무 세밀하게 하면 → 학습이 어려워짐
- **언어 명령**에 따라 필요한 정밀도가 달라질 수 있는데, 현재 모델들은 이를 고려하지 않음

> 이것이 이 연구의 핵심 동기입니다.

---

## 핵심 연구 질문

1. 현재 주요 VLA 모델들은 어떤 action tokenization 방식을 쓰는가?
2. 어떤 방식이 어떤 태스크에 더 유리한가?
3. **언어 명령(instruction)에 따라 tokenization을 동적으로 조절**하면 성능이 올라가는가?

---

## Action Tokenization 방식 개요

> 처음 보는 개념이라 낯설 수 있습니다. 아래 그림으로 이해해 보세요.

```
로봇 움직임 값 (연속)          Action Token (이산)
─────────────────────────────────────────────────
  팔 x축: 0.0312m    →    [bin_27]   ← "몇 번째 칸?"으로 표현
  팔 y축: -0.0089m   →    [bin_14]
  손목 회전: 1.23rad  →    [bin_84]
```

### 주요 방식 비교

| 방식 | 대표 모델 | 핵심 아이디어 | 장점 | 단점 |
|---|---|---|---|---|
| **Discrete Binning** | OpenVLA | 값을 N개의 구간으로 나눔 (예: 256개) | LLM과 잘 맞음, 구현 단순 | 정밀도 손실 큼 |
| **Continuous Regression** | RT-2 변형 | 숫자를 직접 예측 | 정밀함 | 분포 학습이 어려움 |
| **Diffusion/Flow Matching** | π0, Octo | 노이즈에서 점진적으로 action 생성 | 표현력 최고 | 속도 느림, 복잡함 |
| **VQ-VAE Codebook** | 일부 연구 | 학습된 이산 코드 사용 | 압축 효율 좋음 | 학습 단계 추가 필요 |

---

## 사용할 모델 및 환경

### 모델
- **OpenVLA** - Discrete Binning 방식, 비교 실험의 기준점
- (추후) Octo - Diffusion 방식과 비교

### 시뮬레이션 환경
- **ManiSkill3** - GPU 가속 지원, 다양한 조작 태스크 포함
- (초기 탐색) SimplerEnv - 환경에 익숙해지기 위한 용도

---

## 실험 계획

> **중요**: 이 계획은 실험하면서 계속 수정됩니다.
> 처음부터 완벽한 계획이 필요하지 않습니다. 실험 → 발견 → 수정의 반복이 목표입니다.

---

### Phase 0: 환경 세팅 및 기반 이해

**목표**: OpenVLA를 시뮬레이터에서 돌려보고, action tokenizer가 실제로 어떻게 작동하는지 들여다본다.

**할 일**:
- [ ] ManiSkill3 (또는 SimplerEnv) 설치
- [ ] OpenVLA 로딩 및 기본 태스크 실행
- [ ] OpenVLA의 action tokenizer 코드 읽기
  - 어떻게 연속값 → 토큰으로 변환하는가?
  - bin의 개수는? 범위는?
- [ ] 기본 성공률 기록 (Baseline)

**확인할 것**:
- action 값의 분포가 어떻게 생겼는가?
- tokenization 전후로 값이 얼마나 달라지는가? (양자화 오류)

---

### Phase 1: 비교 실험 (Tokenizer Comparison)

**목표**: 동일한 백본 모델에서 tokenizer만 바꿔서 성능을 비교한다.

> 공정한 비교를 위해 **모델 구조, 학습 데이터, 태스크는 동일**하게 유지합니다.

#### 비교 대상

| 실험군 | Tokenizer 방식 | 설정 |
|---|---|---|
| A (기준) | Discrete Binning | bin 256개 (OpenVLA 기본) |
| B | Discrete Binning | bin 수 변경 (64, 128, 512) |
| C | Continuous | 직접 회귀 |
| D | Adaptive Binning | 태스크 유형에 따라 bin 수 조절 (아이디어) |

#### 평가 태스크 분류

정밀도 요구 수준에 따라 태스크를 나눕니다:

```
낮은 정밀도 필요           높은 정밀도 필요
────────────────────────────────────────────
큰 물체 이동               작은 나사 잡기
넓은 공간 이동             좁은 틈에 끼우기
대략적 위치 지정           정확한 위치 접촉
```

**예상 가설**: 정밀도가 필요한 태스크에서 bin 수가 많을수록 유리할 것. 하지만 무작정 늘리면 학습이 어려워질 것.

#### 측정 지표
- Task success rate (태스크 성공률)
- Action smoothness (동작의 부드러움)
- Position error (목표 위치와의 오차)

---

### Phase 2: 실패 분석 (Failure Mode Analysis)

**목표**: Phase 1의 실패 케이스를 분석하여 tokenizer의 병목 지점을 찾는다.

**분석 방법**:

#### 2-A. 양자화 오류 측정
```
원래 action 값: 0.0312
토크나이즈 후:  0.0300  ← 이 차이(0.0012)가 실제 실패에 얼마나 영향을?
```
- bin 수에 따라 양자화 오류(quantization error)가 어떻게 달라지는가?
- 어떤 action 차원(x, y, z, 회전...)이 가장 민감한가?

#### 2-B. 언어 명령과의 상관관계
```
"살살 집어줘" → 정밀한 action 필요 → 현재 tokenizer가 표현 가능한가?
"옮겨줘"     → 대략적 action 가능 → 충분한가?
```
- 언어 명령의 종류에 따라 필요한 action 정밀도가 다른가?
- 이를 현재 tokenizer가 감당하는가?

> **Note**: 이 분석이 Phase 3의 개선 방향을 결정합니다.

---

### Phase 3: 개선 방안 탐색

**목표**: Phase 2에서 발견한 문제를 해결하는 새로운 tokenization 방법을 실험한다.

> 이 Phase는 Phase 2 결과에 따라 방향이 크게 달라질 수 있습니다.

#### 아이디어 1: Adaptive Binning
- **개념**: 고정된 bin 수 대신, 태스크에 따라 자동으로 bin 수 조절
- **방법**: 학습 데이터에서 action 분포를 분석하여 중요한 구간을 더 세밀하게 나눔

```
현재 (균일 bin):  |  |  |  |  |  |  |  |  |
개선 (적응 bin):  |    |    | || | |    |    |
                        ↑ 자주 쓰이는 구간은 더 세밀하게
```

#### 아이디어 2: Language-Conditioned Tokenization (핵심 아이디어)
- **개념**: 언어 명령을 읽고, 필요한 정밀도를 판단하여 tokenization 방식을 동적으로 결정
- **동기**: "살살 집어" vs "그냥 집어"는 요구되는 정밀도가 다름

```
instruction 입력
      ↓
"정밀 동작 필요?" 판단
      ↓
  예: fine-grained tokenization
  아니오: coarse tokenization
```

#### 아이디어 3: Hierarchical Tokenization (계층적)
- **개념**: 큰 동작(방향)은 coarse하게, 세밀한 동작(위치 정확도)은 fine하게 분리

**어떤 아이디어를 진행할지는 Phase 2 결과를 보고 결정합니다.**

---

### Phase 4: 결과 정리 및 contribution 정의

**목표**: 실험 결과를 정리하고, 연구의 핵심 기여를 명확히 한다.

- 어떤 tokenizer가 어떤 상황에 적합한가? (가이드라인)
- Language-conditioned tokenization의 효과가 있는가?
- 다른 VLA 연구 (language sensitivity 레포)와의 연결점은?

---

## 예상 도전 과제

| 도전 | 설명 |
|---|---|
| 공정한 비교 | 백본 모델이 같아도 fine-tuning 세팅이 달라지면 비교가 어려움 |
| 재학습 필요 | tokenizer를 바꾸면 모델을 다시 학습해야 할 수 있음 (비용 큼) |
| 지표 선택 | "성공/실패" 이분법 외에 더 세밀한 지표 필요 |
| Language-conditioned 구현 | 언어 입력으로 tokenizer를 제어하는 방법이 명확하지 않음 |

---

## 다른 연구와의 연결

이 연구는 [vla-language-sensitivity](../vla-language-sensitivity/) 연구와 연결됩니다.

```
vla-language-sensitivity         vla-action-tokenizer
─────────────────────────────────────────────────────
"언어 표현이 달라지면          "왜 실패하는가? → action
 성능이 달라진다"     →        tokenizer의 언어 미연결이
                               원인일 수 있다"
```

두 연구를 합치면 하나의 스토리가 됩니다:
> *언어 sensitivity 분석 → 실패 원인 발견 → tokenizer 개선*

---

## 참고 자료

- [OpenVLA](https://github.com/openvla/openvla) - 주 모델 (Discrete Binning)
- [ManiSkill3](https://github.com/haosulab/ManiSkill) - 실험 환경
- [Octo](https://github.com/octo-models/octo) - Diffusion 기반 비교 모델
- OpenVLA 논문: *OpenVLA: An Open-Source Vision-Language-Action Model* (2024)
- π0 논문: *π0: A Vision-Language-Action Flow Model for General Robot Control* (2024)
- SimplerEnv 논문: *Evaluating Real-World Robot Manipulation Policies in Simulation* (2024)

---

## 실험 로그

> 실험을 진행하면서 여기에 결과를 기록합니다.

| 날짜 | 실험 | 결과 | 다음 단계 |
|---|---|---|---|
| - | - | - | - |
