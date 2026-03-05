# VLA Action Tokenizer Research

## 연구 질문

VLA 모델의 action tokenizer 방식은 태스크 성능에 어떤 영향을 주는가?
그리고 언어 명령(instruction)에 따라 tokenization을 동적으로 조절하면 성능이 개선되는가?

---

## 연구 동기

VLA 모델은 연속적인 로봇 action 값(관절 각도, 위치 등)을 언어 모델이 처리할 수 있는 이산적인 토큰으로 변환해야 한다.
이 변환 방식이 **action tokenizer**이며, 모델이 얼마나 정밀하게 행동할 수 있는지를 직접적으로 제한한다.

현재 OpenVLA 같은 모델은 단순한 **discrete binning** 방식을 쓴다.
전체 action 범위를 균일하게 256개 구간으로 나누고, 각 구간에 토큰을 할당하는 방식이다.
이는 LLM과 통합하기 쉽지만, 정밀한 조작이 필요한 태스크에서는 정보 손실이 크다.

흥미로운 점은, **요구되는 action 정밀도가 언어 명령에 따라 달라진다**는 것이다.
예를 들어 "살살 집어줘"는 정밀한 force control이 필요하지만 "컵 옮겨줘"는 대략적인 위치 이동으로 충분하다.
현재 tokenizer는 이런 맥락을 전혀 고려하지 않는다.

이 연구는 [vla-language-sensitivity](https://github.com/surisurikim/vla-language-sensitivity)의 발견,
즉 "언어 표현에 따라 VLA 성능이 달라진다"는 관찰에서 출발하여,
그 원인 중 하나로 action tokenizer의 구조적 한계를 탐색한다.

---

## Action Tokenizer 방식 정리

비교 실험에 앞서, 주요 방식을 정리한다.

| 방식 | 대표 모델 | 핵심 아이디어 | 장점 | 단점 |
|---|---|---|---|---|
| Discrete Binning | OpenVLA | 값 범위를 N개 균일 구간으로 분할 | LLM 통합 용이, 구현 단순 | 정밀도 손실, 균일 분할의 비효율 |
| Continuous Regression | RT-2 변형 | 숫자를 직접 회귀로 예측 | 정밀도 높음 | 분포 학습 어려움, LLM 통합 복잡 |
| Diffusion / Flow Matching | π0, Octo | 노이즈에서 action 점진적 생성 | 표현력 최고, 다봉 분포 처리 가능 | 추론 느림, 구조 복잡 |
| VQ-VAE Codebook | 일부 연구 | 데이터에서 학습한 이산 코드 사용 | 압축 효율 높음 | 사전 학습 단계 추가 필요 |

이 연구에서는 주로 **Discrete Binning의 변형들**을 비교하고,
마지막 단계에서 language-conditioned 방식을 탐색한다.

---

## 실험 셋업

### 모델
- **OpenVLA**: Discrete Binning 방식의 기준 모델. 코드 수준 접근이 용이하여 tokenizer 교체 실험에 적합.
- (Phase 3 이후) Octo와 π0는 tokenizer 구조가 근본적으로 달라 직접 교체가 어려우므로, 성능 비교 참고값으로만 활용.

### 시뮬레이션 환경
- **ManiSkill3**: GPU 병렬화 지원으로 반복 실험 속도가 빠름. 정밀도 요구 수준이 다른 다양한 조작 태스크 포함.
- **SimplerEnv**: Phase 0에서 OpenVLA 동작 확인 및 코드 파악 용도로 활용.

### 태스크 분류 기준
실험 전에 태스크를 정밀도 요구 수준으로 나눈다. 이 분류가 Phase 1 비교의 핵심 축이 된다.

```
Low-precision tasks          High-precision tasks
─────────────────────────────────────────────────
큰 물체 이동                  작은 물체 집기
넓은 공간 내 이동             좁은 틈에 삽입
대략적 위치 지정              정확한 접촉 필요
```

### 평가 지표
- **Task success rate**: 태스크 완료 여부 (primary)
- **Position error**: 목표 위치와 실제 action 위치의 오차 (정밀도 측정)
- **Action smoothness**: 연속된 action 간 변화량의 분산 (떨림/불안정성 측정)
- **Quantization error**: tokenize 전후 action 값의 차이 (직접 측정 가능)

---

## 실험 계획

### Phase 0: 코드 파악 및 Baseline 측정

**목적**: OpenVLA의 action tokenizer 구조를 코드 수준에서 파악하고, 이후 비교를 위한 기준값 확보.

**진행 방법**:
1. SimplerEnv에서 OpenVLA 기본 실행 및 성공률 기록
2. OpenVLA 코드에서 action tokenizer 구현 부분 확인
   - 어느 파일/클래스에서 tokenization을 담당하는가?
   - bin 수(256)와 값 범위는 어떻게 설정되어 있는가?
   - tokenize → detokenize 과정에서 실제 오차(quantization error)는 얼마인가?
3. action 값의 실제 분포를 시각화 (어떤 구간에 값이 몰려 있는가?)

**기록할 것**:
- 태스크별 baseline 성공률
- action 차원별(x, y, z, roll, pitch, yaw, gripper) quantization error
- action 값 분포 히스토그램

---

### Phase 1: Tokenizer 비교 실험

**목적**: bin 수와 분할 방식을 바꿨을 때 성공률이 어떻게 달라지는지 측정.

**전제**: 공정한 비교를 위해 모델 백본, 학습 데이터, 태스크는 동일하게 유지.
tokenizer 변경 후 fine-tuning이 필요한 경우 동일한 조건으로 진행.

| 실험군 | Tokenizer 방식 | 설정 |
|---|---|---|
| A (기준) | Discrete Binning (균일) | 256 bins (OpenVLA 기본값) |
| B-1 | Discrete Binning (균일) | 64 bins |
| B-2 | Discrete Binning (균일) | 512 bins |
| C | Non-uniform Binning | action 분포에 따라 자주 쓰이는 구간을 더 세밀하게 분할 |
| D | Per-dimension Binning | 각 action 차원마다 독립적인 bin 범위 설정 |

실험군 C와 D는 Phase 0에서 얻은 action 분포 데이터를 기반으로 설계한다.

**비교 축**:
- 전체 태스크 평균 성공률
- 정밀도 요구 수준(low/high)별 성공률 차이
- position error 및 action smoothness

**가설**:
- bin 수 증가는 정밀 태스크에서 유효하지만, 일정 이상에서는 학습 난이도 증가로 효과가 감소할 것이다.
- non-uniform binning은 uniform binning 대비 동일 bin 수에서 더 나은 성능을 보일 것이다.

---

### Phase 2: 실패 분석 — Tokenizer의 병목 지점 탐색

**목적**: Phase 1의 실패 케이스를 분석하여 tokenizer가 실제로 병목인지 확인하고, 어느 action 차원에서 손실이 큰지 파악.

**분석 방법**:

**2-A: Quantization Error와 성공률의 상관관계**
- Phase 0에서 측정한 차원별 quantization error를 Phase 1 성공률과 비교
- quantization error가 큰 차원이 실패와 연관되어 있는가?

**2-B: 언어 명령과 필요 정밀도의 상관관계**
- vla-language-sensitivity 실험의 instruction 변형을 여기서 재활용
- 특정 instruction(예: "살살", "정확하게")에서 요구되는 action 정밀도가 더 높은가?
- 높다면, 현재 tokenizer가 이를 표현할 수 있는가?

**2-C: Action Token 분포 시각화**
- 다양한 instruction에 대해 생성된 action token의 분포를 시각화
- instruction이 달라져도 token 분포가 유사하다면 → tokenizer가 언어 맥락을 반영하지 못함을 시사

> Phase 2의 결과에 따라 Phase 3의 방향이 결정된다.
> 만약 tokenizer가 병목이 아닌 것으로 나온다면, 다른 원인(예: visual encoder, action head)을 탐색하는 것으로 방향을 수정한다.

---

### Phase 3: 개선 방안 실험

**목적**: Phase 2에서 확인된 문제를 해결하는 새로운 tokenization 방식을 구현하고 검증.

진행할 아이디어는 Phase 2 결과를 보고 우선순위를 정한다. 현재 고려 중인 방향:

**아이디어 A: Adaptive Binning (데이터 기반)**
- action 학습 데이터의 분포를 분석하여, 자주 쓰이는 값 구간은 더 세밀하게, 드문 구간은 굵게 분할
- Phase 0에서 얻은 distribution 데이터를 직접 활용 가능

```
균일 bin:     |  |  |  |  |  |  |  |  |
적응형 bin:   |    |    | || | |    |    |
                        ↑ 자주 쓰이는 구간
```

**아이디어 B: Language-Conditioned Tokenization**
- instruction을 파싱하여 예상 정밀도 수준을 결정하고, 그에 맞게 bin resolution을 동적으로 조절
- 정밀 동작이 필요한 instruction → fine-grained tokenization
- 대략적 동작으로 충분한 instruction → coarse tokenization

구현 방향: LLM이 이미 instruction을 처리하므로, 해당 hidden state에서 "정밀도 요구 수준"을 추가로 예측하는 head를 붙이는 방식 탐색.

**아이디어 C: Hierarchical Tokenization**
- action을 coarse level(대략적 방향)과 fine level(세밀한 보정)로 분리하여 순차적으로 생성
- 기존 autoregressive 생성 방식과 자연스럽게 결합 가능

---

### Phase 4: 결과 정리 및 contribution 정의

**정리할 내용**:
- tokenizer 방식별 성능 비교표 (태스크 유형 × tokenizer 방식)
- quantization error와 성능의 실증적 관계
- language-conditioned tokenization의 실현 가능성 및 효과
- 이 연구에서 실험적으로 제안할 수 있는 구체적인 개선안

---

## 열린 질문들

- OpenVLA의 tokenizer를 교체할 때 fine-tuning이 반드시 필요한가, 아니면 inference-time에만 변경 가능한가?
- language-conditioned tokenization을 구현하려면 어떤 학습 데이터가 필요한가?
- bin 수를 늘리면 vocabulary size가 커져 LLM 학습에 영향을 주는데, 이를 어떻게 처리할 것인가?
- ManiSkill3에서 OpenVLA를 사용하려면 어떤 추가 작업이 필요한가?

---

## 다른 연구와의 연결

```
vla-language-sensitivity                  vla-action-tokenizer
──────────────────────────────────────────────────────────────
언어 표현이 달라지면         →    그 이유 중 하나:
성능이 달라진다                   action tokenizer가
                                  언어 맥락을 반영하지 않음

                                         ↓
                             Language-conditioned tokenization
                             으로 개선 가능한가?
```

---

## 실험 로그

| 날짜 | Phase | 실험 내용 | 결과 요약 | 다음 단계 |
|---|---|---|---|---|
| - | - | - | - | - |
