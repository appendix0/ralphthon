# total_jeff · 세 과제의 실행 흐름

공용 진입점은 [Wrapper.predict](wrapper.py)다. 과제를 고른 뒤 해당 모듈만 실행한다. 같은 관측에서 OpenWAM은 한 번만 호출한다. Astra로 계획을 새로 생성하는 단계는 없다. 채점 단계와 성공 여부는 정책 입력에 포함되지 않는다.

| 과제 | 지시문으로 구분하는 기준 | OpenWAM 입력 | 기본 보정 |
|---|---|---|---|
| [L1](task_l1.py) | 대소문자와 공백을 정리한 봉투·토트 지시문 일치 | 원문 | 손을 펴는 구간에서 왼쪽 어깨 두 축의 회전 보완 |
| [R2](wrapper_r2.py) | refrigerator 또는 fridge | 원문과 현재 단계의 한 문장 | 손을 펼 때 오른팔 회수 감속, 손끝과 캔이 겹쳐 보이면 팔 이동 제한 |
| [M5](task_m5.py) | yellow parts bin과 kit box가 모두 있음 | 원문 | OpenWAM 원안 유지 |
| 모호하거나 알 수 없는 지시문 | 조건이 중복되거나 일치하지 않음 | 원문 | OpenWAM 원안 유지 |

과제나 원문이 바뀌면 직전 모듈의 상태를 초기화한다. 단계 지시는 원문을 바꾸지 않고 그 뒤에 덧붙이므로 구간이 바뀌어도 목표 캔과 선반 정보는 남는다. 원문 변경 판단에는 추가 문장을 쓰지 않는다.

## R2에서 다음 관측으로 이어지는 흐름

각 화살표는 한 번의 관측 처리 또는 다음 관측으로의 전환이다. 로봇이 실행한 동작의 결과는 다음 카메라 영상에서 확인한다.

```mermaid
flowchart TD
    obs["새 영상 4장 · 실측 관절 62개 · 원래 과제"] --> phase["Python이 관절과 직전 상태로 단계 추정"]
    phase --> verify{"손을 편 직후 또는 직전 팔 제한?"}
    verify -->|아니요| hint["단계별 지시 선택"]
    verify -->|예| check["손목 파란색 비율 검사 · 남은 기회가 있으면 Luna도 호출"]
    check --> hit{"검사 기회가 있고 한쪽 이상 감지?"}
    hit -->|예| pending["팔 제한 예약 · 손을 펴고 기다리기"]
    hit -->|기준 미달| retreat["회수 지시"]
    hit -->|기회 소진| limit["미확인 기록 · 파란색이 계속 보이면 개방 지시 유지"]
    pending --> hint
    retreat --> hint
    limit --> hint
    hint --> wam["OpenWAM 한 번 · 원문 + 해당 단계 지시"]
    wam --> action{"어떤 보정이 필요한가?"}
    action -->|팔 제한 예약| pause["pause_with_open_hand"]
    action -->|그 외 손 펴기 시작| slow["release_then_retreat"]
    action -->|그 외| keep["기본 목표 유지"]
    pause --> guard["출력 검증 · 32행 중 앞 16행 실행"]
    slow --> guard
    keep --> guard
    guard -->|약 0.53초 뒤| obs
```

- 단계 판정은 [guards_r2.py](guards_r2.py)에 있다. 파란색이 적어도 분리 확인 단계에서는 Luna를 사용할 수 있다. 손목 영상의 대상 영역에서 파란색이 2.5%를 넘거나, Luna가 손끝과 캔의 겹침 확률을 75% 이상으로 판단하면 팔 제한을 예약한다. 두 값은 접촉을 추정하는 단서다.
- [두 스킬](skills_r2.py) 모두 OpenWAM의 손가락 명령을 유지한다. 팔 제한은 현재 실측 자세에서 관절별 ±0.035rad 안으로 목표를 제한한다. 보정 직후에는 새 관측으로 다시 판단한다.
- 기본 검사 기회는 두 번이다. 두 번 연속 팔을 제한했을 때에만 세 번째 검사까지 가능하다. 키 누락이나 오류로 Luna 응답이 없으면 코드만 쓴다. 검사 기회를 다 쓴 뒤에는 Luna와 추가 팔 제한을 중지한다. 분리 확인 자세에서 파란색이 계속 검출되면 손을 펴라는 지시를 유지한다. 이때 OpenWAM의 동작 자체를 강제로 멈추지는 않는다.
- `below_threshold`는 영상의 두 신호가 모두 기준 미달이라는 뜻이다. `unverified`는 한쪽 증거가 없다는 뜻이고 `budget_exhausted`는 검사 한도 소진이다. 어느 값도 최종 안착을 뜻하지 않는다.
- 보정이 실패하면 보관한 원래 관절 목표로 돌아간다. 형상이 잘못됐거나 유한하지 않은 원본은 실측 자세 유지로 대체한다.

## 실제 요청과 기록

[HINTS](wrapper_r2.py)는 접근·파지·인출·운반·내려놓기·개방 대기·분리 확인·팔 회수에 쓸 문장을 정의한다. 원래 지시문은 평가기가 준다. 예를 들어 분리 확인 중에는 원문 끝에 다음 문장이 붙는다.

> Keep the hand open above the basket until the can separates.

`--option total_trace=1`을 켜면 실제 OpenWAM에 전달한 문장을 `TOTAL_TRACE.prompt`로 출력한다. `task`, `edited`, `fallback`도 기록한다. R2는 추가로 `skill`, `blue`, `luna`, `release_verdict`, `follow_up`과 검사 횟수를 남긴다. `phase`는 출력 생성 후의 단계이므로 입력 지시는 `prompt`에서 확인한다. 이미지와 키는 출력하지 않는다.

## 비교 설정

- `--option r2_hints=0 --option r2_recheck=0`으로 이전 R2의 원문 유지 및 두 번 검사 설정을 선택할 수 있다. 통합판의 새 지시와 세 번째 검사 효과는 시뮬레이터에서 따로 검증해야 한다.
- L1은 팀 인계본의 방출 보정만 사용한다. [l1.json](l1.json)에서 `sweep_gain`이 1.0이며 0이면 보정이 꺼진다. 복귀 실험은 비활성화했다.
- M5는 `m5-2`의 실험 코드를 분리했다. 기본 상태는 원안 유지다. 헛손질 재시도(`m5_empty_retry=1` 또는 `2`), 중지 풀림 완화(`m5_lift_hold=1`, `2`, `decision`), 닫힘 앞당김(`m5_grasp_lead=1`) 순으로 하나만 선택한다. `decision` 모드에서만 Luna를 OpenWAM과 병렬 호출한다.
