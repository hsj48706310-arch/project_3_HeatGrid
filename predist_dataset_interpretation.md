# PREDIST 데이터셋 해석 가이드

## 한눈에 보는 데이터셋

PREDIST는 지역난방 서브스테이션(district heating substations)의 운영 시계열 데이터와, 실제 고객 신고 및 유지보수 이력을 함께 제공하는 데이터셋입니다.  
핵심 목적은 "정상 상태를 학습한 뒤 이상을 조기에 감지할 수 있는가?"를 검증하는 데 있습니다.

이 데이터셋을 읽어보면 다음을 알 수 있습니다.

- 단순 센서 로그 모음이 아니라, 실제 현장에서 발생한 고장과 작업 이력이 붙어 있는 반(半)라벨링 산업 데이터입니다.
- 정상 데이터와 이상 데이터가 완전히 분리되어 있지 않습니다.
- "고객이 불편을 느껴 신고한 고장"만 `faults.csv`에 들어가므로, 로그상 이상이 있어도 신고가 없으면 고장 라벨이 없을 수 있습니다.
- 따라서 이 데이터는 "고장 분류"뿐 아니라 "약한 라벨(weak label) 기반 이상 탐지", "조기경보", "정상행동 모델링"에 더 적합합니다.

README와 실제 파일을 기준으로 보면 전체 데이터는 두 제조사 묶음으로 나뉩니다.

- `manufacturer 1`: 35개 서브스테이션
- `manufacturer 2`: 58개 서브스테이션
- 총 93개 서브스테이션

운영 데이터는 대체로 10분 간격 시계열로 보입니다.  
즉, 이 데이터셋은 이벤트 로그보다 "연속적인 설비 상태 변화"를 추적하는 데 강점이 있습니다.

## 폴더 구조 해석

각 제조사 폴더 안에는 다음 파일들이 있습니다.

- `operational_data/substation_<id>.csv`
- `disturbances.csv`
- `faults.csv`
- `normal_events.csv`
- `feature_descriptions.csv`
- `configuration_types.csv`

실무적으로는 이 6종 파일을 각각 따로 보기보다, 아래처럼 연결해서 읽는 것이 좋습니다.

1. `configuration_types.csv`로 설비 구조를 이해한다.
2. `feature_descriptions.csv`로 각 센서/제어값 의미를 해석한다.
3. `operational_data/*.csv`로 시계열 패턴을 본다.
4. `disturbances.csv`로 작업/장애/활동 시점을 본다.
5. `faults.csv`로 실제 고장 신고와 원인 라벨을 본다.
6. `normal_events.csv`로 정상 구간 평가셋을 만든다.

## 제조사별 전체 성격

### Manufacturer 1

- 서브스테이션 수: 35
- 운영 데이터 기간: 2012-03-28 ~ 2020-07-28
- 고장 보고 수: 33
- 고장 발생 서브스테이션 수: 21
- disturbances 수: 165
- normal events 수: 35
- 서브스테이션당 평균 측정 컬럼 수: 약 15.5개
- 서브스테이션당 평균 행 수: 약 197,965행

이 묶음은 비교적 긴 기간을 갖고 있고, 구성도 상대적으로 단순합니다.

- `SH + DHW`: 28개
- `SH + DHW with sub-circuits`: 7개

즉, 대부분이 난방 + 급탕(DHW) 구조이며, 일부는 하위 난방 회로까지 포함합니다.

### Manufacturer 2

- 서브스테이션 수: 58
- 운영 데이터 기간: 2015-10-13 ~ 2020-04-02
- 고장 보고 수: 40
- 고장 발생 서브스테이션 수: 23
- disturbances 수: 163
- normal events 수: 30
- 서브스테이션당 평균 측정 컬럼 수: 약 18.2개
- 서브스테이션당 평균 행 수: 약 86,240행

이 묶음은 기간은 더 짧지만, 설비 구성이 더 다양합니다.

- `SH + DHW`: 22개
- `SH`: 20개
- `SH with buffer tank`: 13개
- `SH + DHW with sub-circuits`: 1개
- `SH with sub-circuits`: 1개
- 구성 미확인(`NaN`): 1개

즉, Manufacturer 2는 "난방만 있는 설비", "버퍼탱크가 있는 설비", "급탕이 없는 설비"가 섞여 있어, 데이터를 한 덩어리로 분석하면 왜곡이 생길 가능성이 큽니다.

## 파일별 해석

## 1. `configuration_types.csv`

이 파일은 각 서브스테이션이 어떤 물리적 구성을 갖는지 알려줍니다.

주요 타입:

- `SH`: 난방 회로만 있음
- `SH + DHW`: 난방 + 급탕
- `SH + DHW with sub-circuits`: 난방 + 급탕 + 하위 회로
- `SH with buffer tank`: 난방 + 버퍼 탱크
- `SH with sub-circuits`: 난방 + 하위 회로

### 이 파일로 알 수 있는 것

- 어떤 센서가 있어야 정상인지 판단할 수 있습니다.
- 어떤 fault가 특정 설비에서만 가능한지 좁힐 수 있습니다.
- 서브스테이션 간 직접 비교 가능성을 판별할 수 있습니다.

예를 들어:

- `SH` 설비에는 DHW 관련 센서가 없거나 의미가 약할 수 있습니다.
- `SH + DHW` 설비에서만 `no DHW` 문제를 논리적으로 해석할 수 있습니다.
- sub-circuit가 있는 설비는 공급/환수 온도 구조가 더 복잡해서 단순 임계값 탐지가 잘 안 맞을 수 있습니다.

### 다른 파일과 함께 보면 좋은 점

- `faults.csv`와 결합하면: 특정 fault가 어떤 구성에서 주로 발생하는지 볼 수 있습니다.
- `operational_data`와 결합하면: 어떤 센서 조합이 특정 구성에만 나타나는지 알 수 있습니다.
- `feature_descriptions.csv`와 결합하면: 컬럼이 빠진 이유가 "결측"인지 "원래 없는 센서"인지 구분할 수 있습니다.

### 해석 시 주의점

- Manufacturer 2에는 구성 값이 비어 있는 서브스테이션이 1개 있습니다.
- 구성 타입이 다르면 동일 모델이나 동일 feature engineering을 바로 적용하기 어렵습니다.

## 2. `feature_descriptions.csv`

이 파일은 운영 데이터 컬럼의 의미를 설명합니다.

컬럼명은 대체로 아래 규칙을 따릅니다.

- `p_`: 1차측(primary side)
- `s_`: 2차측(secondary side)
- `hc1`, `hc1.1`, `hc1.2`: 난방 회로 및 하위 회로
- `dhw`: 급탕(domestic hot water)
- `supply`, `return`: 공급/환수
- `temperature`, `flow`, `power`, `status`, `mode`, `setpoint`: 측정값 종류

예:

- `p_net_supply_temperature`: 1차측 네트워크 공급 온도
- `p_net_return_temperature`: 1차측 네트워크 환수 온도
- `s_hc1_supply_temperature`: 2차측 난방 회로 공급 온도
- `s_hc1_supply_temperature_setpoint`: 난방 회로 목표 공급 온도
- `p_net_meter_flow`: 네트워크 유량
- `p_net_meter_heat_power`: 열출력

### 이 파일로 알 수 있는 것

- 단순 숫자열이 아니라, 센서값과 제어 목표값이 함께 들어 있습니다.
- 따라서 이상탐지는 "절대값이 이상한가?"보다 "실측값이 setpoint를 제대로 따라가는가?"로 보는 편이 더 적절합니다.
- 온도, 유량, 열출력, 밸브 개도율, 펌프 상태, 제어 모드까지 포함되므로, 고장의 전조 패턴을 만들기 좋습니다.

### 제조사 차이

- Manufacturer 1: 설명 컬럼(`description`)이 존재
- Manufacturer 2: 설명 컬럼 없이 `column`, `unit`만 제공

즉, Manufacturer 2는 센서 의미를 README 규칙과 컬럼명 패턴으로 더 많이 추론해야 합니다.

### 다른 파일과 함께 보면 좋은 점

- `operational_data`와 결합하면: 어떤 서브스테이션에 어떤 센서가 실제로 존재하는지 알 수 있습니다.
- `configuration_types.csv`와 결합하면: 급탕 회로가 없는 설비에서 DHW 관련 컬럼이 없는 것이 정상인지 판단할 수 있습니다.
- `faults.csv`와 결합하면: 특정 고장에 반응하는 핵심 센서 후보를 좁힐 수 있습니다.

## 3. `operational_data/substation_<id>.csv`

이 파일들이 실제 핵심 데이터입니다.  
각 서브스테이션별 시계열 로그가 들어 있습니다.

### 데이터 성격

- 시간축 기반 연속 데이터
- 대체로 10분 간격
- 서브스테이션마다 컬럼 구성이 다름
- 시계열 길이도 제각각

### 이 파일로 알 수 있는 것

- 외기 온도 변화에 따라 난방 공급 온도 setpoint가 어떻게 반응하는지
- 실제 공급 온도가 목표 온도를 잘 따라가는지
- 네트워크 유량과 열출력이 정상적인 관계를 갖는지
- 급탕 저장조 상/하부 온도가 정상 범위에서 유지되는지
- 제어 밸브/펌프/제어모드가 특정 문제 전에 어떤 패턴을 보이는지

### 데이터만 봤을 때 기대 가능한 대표 패턴

- 외기 온도가 내려가면 난방 공급 setpoint가 올라가는 경향
- 유량이 증가하면 열출력도 커지는 경향
- 공급/환수 온도는 물리적으로 연관되어 움직이는 경향
- DHW 저장조 상부/하부 온도는 서로 연동되지만, 고장 시 분리된 움직임을 보일 수 있음

기존 요약 결과에서도 이런 상관이 실제로 보입니다.

- `p_net_meter_flow` 와 `p_net_meter_heat_power`: 매우 강한 양의 상관
- `p_net_meter_energy` 와 `p_net_meter_volume`: 강한 양의 상관
- `s_hc1_supply_temperature_setpoint` 와 `s_hc1_supply_temperature`: 강한 양의 상관
- `outdoor_temperature` 와 난방 공급 관련 온도: 음의 상관

즉, 물리적으로 말이 되는 구조가 들어 있는 데이터라서, 설명 가능한 모델을 만들기 좋습니다.

### 해석 시 주의점

- README에 따르면 초기 1개월은 시운전/설정 변경 영향이 있어 제거하는 편이 좋습니다.
- 큰 데이터 공백이 있을 수 있습니다.
- 일부 구간은 미터 데이터만 없거나 컨트롤러 데이터만 없을 수 있습니다.
- 라벨 없는 이상 구간이 존재합니다.
- 제조사 2의 일부 외기온도는 비현실적이거나 결측일 수 있습니다.

즉, 운영 데이터는 "깨끗한 센서 데이터"가 아니라 "실제 현장 운영 흔적"으로 읽어야 합니다.

## 4. `disturbances.csv`

이 파일은 유지보수/활동/고장 신고 이벤트 목록입니다.

컬럼:

- `substation ID`
- `Event start`
- `type`

`type` 값은 보통 다음 셋으로 구성됩니다.

- `fault`: 장애/고장 신고
- `task`: 유지보수 작업
- `activity`: 활동 기록

### 제조사별 성격

Manufacturer 1:

- 총 165건
- `fault`: 67
- `activity`: 55
- `task`: 43

Manufacturer 2:

- 총 163건
- `fault`: 88
- `task`: 47
- `activity`: 28

### 이 파일로 알 수 있는 것

- 특정 시계열 구간이 정말 "순수 정상"인지 확인할 수 있습니다.
- 장애 신고 직전/직후에 작업이 있었는지 볼 수 있습니다.
- 어떤 설비는 고장보다 예방/점검 작업이 자주 있었는지 파악할 수 있습니다.

### `faults.csv`와의 관계

README 설명상 `disturbances.csv`는 더 넓은 이벤트 로그이고, `faults.csv`는 그중 실제 고장으로 판명된 고객 신고만 담는 더 정제된 파일입니다.

즉:

- 모든 `faults.csv` 사건은 분석상 `disturbances.csv`와 연결해서 읽는 것이 좋습니다.
- 하지만 `disturbances.csv`의 모든 `fault`가 `faults.csv`의 상세 fault label을 갖는 것은 아닐 수 있습니다.

### 분석적으로 중요한 쓰임

- 정상 학습 구간 선정 시, disturbance 전후 buffer를 두고 제외 구간을 만들 수 있습니다.
- 예를 들어 `Event start` 전후 1일 또는 7일을 제외하는 식으로 보수적인 학습셋을 만들 수 있습니다.

## 5. `faults.csv`

이 파일은 고객 신고 기반의 실제 고장 사례 목록입니다.  
이 데이터셋에서 가장 중요한 라벨 파일입니다.

컬럼:

- `Event ID`
- `substation ID`
- `Report date`
- `Problem EN`
- `Event description EN`
- `Possible anomaly start`
- `Possible anomaly end`
- `Training start`
- `Training end`
- `efd_possible`
- `Fault label`
- `Monitoring potential`

### 각 컬럼의 실질적 의미

`Problem EN`

- 고객이 느낀 증상에 가까운 상위 분류입니다.
- 예: `no heat`, `no DHW`, `leakage`, `not enough heat`

`Event description EN`

- 실제 정비 내용, 원인, 조치가 자연어로 들어 있습니다.
- 원인 분석과 라벨 품질 점검에 매우 중요합니다.

`Possible anomaly start` / `Possible anomaly end`

- 로그 상에서 이상 징후가 보였다고 판단한 구간입니다.
- 즉, 신고 시점보다 더 앞선 "전조"가 기록될 수 있습니다.

`Training start` / `Training end`

- 해당 고장을 보기 전에 정상 모델 학습에 추천되는 구간입니다.

`efd_possible`

- early fault detection이 실질적으로 가능하고 유용한지에 대한 판단값입니다.

`Fault label`

- 더 구체적인 고장 원인 라벨입니다.
- 예: 펌프 고장, 밸브 문제, 압력조절기 설정 오류 등

`Monitoring potential`

- 센서만으로 탐지 가능성이 얼마나 높은지에 대한 점수입니다.
- 값이 높을수록 조기 탐지가 상대적으로 유리하다고 볼 수 있습니다.

### 제조사별 요약

Manufacturer 1:

- 총 고장 33건
- `efd_possible=True`: 29건
- `efd_possible=False`: 4건
- 평균 monitoring potential: 약 3.36
- 주요 증상:
  - `no heat`: 11
  - `not enough heat`: 8
  - `no DHW`: 7
  - `leakage`: 4

Manufacturer 2:

- 총 고장 40건
- `efd_possible=True`: 26건
- `efd_possible=False`: 14건
- 평균 monitoring potential: 약 2.95
- 주요 증상:
  - `no heat`: 16
  - `leakage`: 8
  - `Noise`/`noise`: 6
  - `no DHW`: 3
  - `not enough heat`: 3

### 실제로 읽히는 해석

1. 가장 흔한 고객 증상은 "난방 문제"입니다.

- `no heat`
- `not enough heat`

즉, 이 데이터셋은 난방 성능 저하 탐지에 특히 유리합니다.

2. 고객 증상과 실제 원인은 다릅니다.

예를 들어 고객은 "난방이 안 된다"고 신고했지만 실제 라벨은 아래처럼 나뉠 수 있습니다.

- 펌프 고장
- 밸브 고착
- 파라미터 설정 오류
- 압력조절기 문제
- 누수

즉, `Problem EN`은 증상, `Fault label`은 원인에 더 가깝습니다.

3. 조기탐지 가능성은 제조사/고장별로 다릅니다.

- Manufacturer 1은 `efd_possible=True` 비율이 높습니다.
- Manufacturer 2는 조기탐지가 어려운 케이스가 더 많습니다.

이는 센서 구성 차이, 운영 기간 차이, 기록 품질 차이, 고장 유형 차이 때문일 수 있습니다.

4. 모든 fault가 머신러닝에 좋은 학습 샘플은 아닙니다.

`efd_possible=False`인 경우는:

- 학습 데이터가 부족하거나
- 이상 전조가 로그에 잘 남지 않거나
- 이미 신고 이후에만 뚜렷해지는 유형일 가능성이 큽니다.

따라서 모든 고장을 동일한 가치의 학습 데이터로 다루면 안 됩니다.

## 6. `normal_events.csv`

이 파일은 "정상으로 간주할 수 있는 대표 구간"을 따로 뽑아둔 파일입니다.

### 제조사별 규모

Manufacturer 1:

- 35개 normal event
- 22개 서브스테이션에 분포

Manufacturer 2:

- 30개 normal event
- 20개 서브스테이션에 분포

### 이 파일로 알 수 있는 것

- 모델이 정상 상태에서 과잉 경보를 내지 않는지 평가할 수 있습니다.
- 고장 탐지보다 더 어려운 "오탐(false positive) 억제" 테스트에 유용합니다.
- `faults.csv`와 달리, 여기서는 "아무 일도 없어야 한다"가 정답입니다.

### 다른 파일과 함께 보면 좋은 점

- `disturbances.csv`와 겹쳐서, normal event 근처에 실제 작업/활동이 있는지 점검할 수 있습니다.
- `operational_data`와 함께, 외기 변화/부하 변화는 있지만 고장은 없는 구간을 찾아낼 수 있습니다.

### 해석 시 주의점

- normal event는 "이상치가 전혀 없다"가 아니라 "모델이 경보를 내면 안 되는 평가 구간"으로 해석하는 편이 안전합니다.
- 산업 데이터 특성상, 경미한 비정상이나 제어 변화가 있어도 고객 불편이 없으면 정상 취급될 수 있습니다.

## 파일들을 함께 비교했을 때 도출할 수 있는 것

## 1. 이 데이터셋은 "고장 분류"보다 "조기 이상 감지"에 더 적합하다

이유:

- `Possible anomaly start`가 별도로 있음
- `efd_possible`가 제공됨
- `Training start/end`가 추천됨
- `normal_events.csv`가 별도로 있음

즉, 설계 의도 자체가 "고장 발생 전 신호를 잡아낼 수 있는가"에 가깝습니다.

## 2. 증상 기반 라벨과 원인 기반 라벨을 분리해서 봐야 한다

- `Problem EN`: 사용자 증상
- `Fault label`: 실제 원인

이 둘을 섞으면 모델 목적이 흐려집니다.

예:

- 증상 예측 모델: "고객이 곧 no heat를 느낄 것인가?"
- 원인 분류 모델: "이 패턴은 펌프 고장인가, 제어 파라미터 문제인가?"

둘은 입력 특성, 학습 방식, 평가 방법이 달라질 수 있습니다.

## 3. 제조사별 분리 분석이 거의 필수다

이유:

- 컬럼 구성이 다름
- 설비 구성 분포가 다름
- 데이터 기간이 다름
- 설명 메타데이터 완성도가 다름
- 조기탐지 가능 비율도 다름

특히 Manufacturer 2는 `SH`, `SH + DHW`, `SH with buffer tank`가 섞여 있어 하나의 정상 기준선을 만들기 어렵습니다.

## 4. configuration 유형별로 정상 패턴이 다를 가능성이 높다

예를 들어:

- `SH`는 급탕 센서가 없거나 의미가 적음
- `SH + DHW`는 급탕 저장조/공급온도/급탕 밸브가 중요
- `sub-circuits`가 있으면 난방 하위 회로 간 상호작용이 생김
- `buffer tank`가 있으면 열 저장/지연 특성이 달라짐

즉, 서브스테이션을 모두 섞어서 평균적인 정상 모델을 만들면 설명력과 성능이 둘 다 떨어질 수 있습니다.

## 5. disturbance가 없는 구간도 무조건 정상은 아니다

README의 핵심 메시지 중 하나입니다.

- 신고되지 않은 고장이 있을 수 있음
- 고객 불편이 없어서 보고되지 않았을 수 있음
- 제어 파라미터 변경이나 사용 패턴 변화가 존재할 수 있음

즉, "라벨이 없으면 정상"이라는 가정은 위험합니다.

## 6. 외기온도는 매우 중요하지만, 항상 신뢰할 수 있는 기준은 아니다

README에 따르면 Manufacturer 2의 일부 서브스테이션에서는 외기온도가 부정확하거나 의미가 약합니다.

따라서:

- 외기온도를 공통 기준 feature로 쓸지
- 이상치 보정할지
- 일부 설비에서는 제외할지

이 판단이 필요합니다.

## 7. 고장 전조는 "실측값 자체"보다 "목표값 대비 이탈"에서 더 잘 드러날 가능성이 있다

이 데이터는 setpoint와 measurement가 같이 들어 있습니다.

따라서 좋은 파생변수 후보는:

- `actual - setpoint`
- 공급/환수 온도 차
- 저장조 상/하부 온도 차
- 유량 대비 열출력 비율
- 밸브 개도 대비 실제 온도 반응

즉, 원시값보다 제어 관점의 feature engineering이 중요합니다.

## 8. Manufacturer 1과 2는 고장의 "탐지 난이도"도 달라 보인다

간단 비교:

- M1 평균 monitoring potential: 약 3.36
- M2 평균 monitoring potential: 약 2.95

이 값만으로 단정할 수는 없지만, M2 쪽이 더 탐지 어려운 상황이나 설비가 섞였을 가능성이 있습니다.

## 실제 분석/모델링 전에 의사결정이 필요한 부분

아래는 이 데이터셋을 본 뒤 반드시 정해야 하는 포인트들입니다.

## 1. 제조사를 합칠지, 분리할지

권장:

- 처음에는 제조사별로 완전히 분리해서 분석

이유:

- 컬럼 구성과 설비 구성이 달라서, 합치면 결측 처리와 의미 해석이 복잡해집니다.

## 2. configuration type별로 또 나눌지

권장:

- 최소한 `SH`, `SH + DHW`, `buffer tank`, `sub-circuit` 여부는 분리 고려

이유:

- 정상 패턴이 다르고, 존재해야 하는 센서 자체가 다릅니다.

## 3. 학습용 정상 구간을 얼마나 보수적으로 고를지

선택지:

- `normal_events.csv`만 사용
- `disturbances.csv` 전후 일정 기간 제외 후 추가 정상 구간 확장
- README에 적힌 known anomalies까지 제외

권장:

- 처음 실험은 `normal_events.csv` 중심
- 이후 disturbance buffer와 known anomaly 제외 규칙을 추가

## 4. `Problem EN` 기준으로 볼지, `Fault label` 기준으로 볼지

권장:

- 1차 단계: `Problem EN` 기반 증상 탐지
- 2차 단계: `Fault label` 기반 세부 원인 분석

이유:

- `Fault label`은 클래스가 더 세분화되어 표본 수가 적습니다.

## 5. `efd_possible=False` 사건을 학습에서 어떻게 처리할지

선택지:

- 제외
- 테스트셋으로만 사용
- 별도 "탐지 어려운 사건" 카테고리로 관리

권장:

- 초기 조기탐지 모델에서는 제외하거나 별도 평가셋으로 관리

## 6. 표기 정규화를 할지

실제 데이터에는 다음처럼 정규화 이슈가 있습니다.

- `Noise` 와 `noise`
- 누락 설명 컬럼
- 구성값 결측 1건

권장:

- 텍스트 라벨은 소문자/표준 표기로 정규화

## 7. README의 known anomaly를 수동 규칙으로 반영할지

권장:

- 반드시 반영 후보에 올리는 것이 좋음

이유:

- 이 구간들은 공식 fault 라벨이 없어도 분포를 크게 흔들 수 있습니다.

## 이 데이터셋으로 현실적으로 할 수 있는 분석

### 좋은 주제

- 정상행동 모델링
- 조기 고장 감지
- 고장 전조 구간 탐색
- 증상(`Problem EN`) 예측
- 원인(`Fault label`) 분류
- 서브스테이션 유형별 정상 패턴 비교
- 제어 setpoint 추종 실패 탐지

### 어려운 주제

- 완전한 지도학습 기반 다중 클래스 분류
- 서브스테이션 전체를 한 모델로 묶는 범용 모델
- 라벨 없는 구간을 모두 정상으로 보는 평가

## 빠른 실무 해석

이 데이터셋은 "고장이 명확히 라벨링된 깨끗한 벤치마크"라기보다, "현실 운영 흔적과 불완전 라벨이 함께 있는 산업 현장 데이터"에 가깝습니다.

그래서 가장 좋은 접근은 보통 아래 순서입니다.

1. 제조사별 분리
2. configuration별 분리
3. normal event 중심 정상 기준선 구축
4. disturbance/fault 전후 exclusion rule 추가
5. setpoint 대비 실측 오차 기반 feature 생성
6. `efd_possible=True` 사건부터 조기탐지 실험

## 추천 후속 작업

- `faults.csv`와 `configuration_types.csv`를 조인해 "구성별 주요 고장 유형" 표 만들기
- `faults.csv`의 `Possible anomaly start` 기준으로 고장 전 1일/3일/7일 window 통계 비교
- `normal_events.csv`와 동일 길이의 fault window를 맞춰 정상 vs 이상 비교
- 외기온도/공급온도/setpoint/유량/열출력 중심 파생변수 사전 만들기
- README의 known anomaly 구간을 별도 마스킹 테이블로 정리

## 함께 보면 좋은 파일

- 시각화 노트북: [predist_non_operational_visualization.ipynb](/C:/project3.0_data/predist_non_operational_visualization.ipynb)
- 데이터셋 원본 README: [README.md](/C:/project3.0_data/data/predist_dataset/README.md)
- 기존 요약 파일: [predist_analysis_summary.json](/C:/project3.0_data/predist_analysis_summary.json)

