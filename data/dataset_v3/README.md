
v3 은 MOFClassifier 판정에 csv 점수 대신 ASR CIF 8,856개 전부를 직접 채점한 점수를 쓴 데이터셋이다 (자세한 것은 `R01_full_rebuild/v3_all_direct/README.md`).
논문 데이터셋 (noOMS 2,611) 대비 **65개 추가, 2개 제외**, v3 noOMS 2,674개 / 그룹 2,023개.

## 내용
| 경로 | 내용 |
|---|---|
| `dataset/` | v3 데이터셋 표 (`ASR_data_without_error*.csv` 3개, `id_prop_{noOMS,withOMS}_{binary,quaternary}.csv`), `filter_log.txt`, `filter_summary.csv`, 직접 채점표 `mofclassifier_direct_scores.csv` |
| `lists/added_65_vs_paper.csv` | 추가 65개: `coreid`, `cif_file`, `original_cif_name` (CoRE MOF 2024 의 원래 CIF 이름 = 데이터셋 `refcode` 열, 예: `WIFGUP_ASR_pacman`), `common_name` (데이터셋 `name` 열, 없으면 `-`), `group_id` (v3 split 번호), 라벨, `K_H_mmol_g_Pa`, `log10_KH`, v3 `split_8_1_1`, v3 `cv5_test_fold`, MOFClassifier 직접 점수, `mofid-v1`, `mofid-v2` |
| `lists/removed_2_vs_paper.csv` | 제외 2개: 같은 열. `group_id`, split, `cv5_test_fold` 는 **논문 (원본) split** 값 (`group_numbering = original`) |
| `cifs_added65/` | 추가 65개 CIF, `0_dataset_preparation/ASR/<coreid>.cif` 를 그대로 복사 (PACMAN DDEC6 전하 포함) |
| `mofid/mofid_v3_noOMS.csv` | v3 noOMS 2,674개의 `mofid-v1`, `mofid-v2` (MOFormer 는 `mofid-v1` 사용), `in_paper_noOMS` (1 = 논문 데이터셋에 있던 구조) |
| `splits/<noOMS,withOMS>/split_8_1_1/` | v3 `split_dataset.py` 출력: `split_assignment.csv` (`coreid, group_id, split, …`), `split.json`, `labels_KH_Label_binary.csv`, id_prop 3개 등 |
| `splits/noOMS/split_8_1_1/labels_logKH.csv` | v3 noOMS 2,674개의 `mof_id, log_KH` (log10, K_H 단위 mmol g⁻¹ Pa⁻¹). `make_logkh_labels.py` 와 같은 형식 |
| `splits/<noOMS,withOMS>/cv5_folds/` | v3 5-fold `split_fold0..4.json` (seed 42, StratifiedGroupKFold, test 1/5, 나머지의 1/8 이 val) |
| `MANIFEST.tsv` | 묶음 안 파일별 크기·sha256 |

## 주의
- `group_id` 번호는 split 실행마다 새로 매겨진다. v3 의 `group_id` 는 원본 split 의 번호와 다르다.
- v3 cv5 fold 는 원본 cv5 와 배정이 크게 다르다 (공통 2,609개 중 1,873개 test fold 변경). 원본 fold 결과와 fold 단위로 비교하지 않는다.
- log10 K_H 출처: `0_dataset_preparation/ASR_water.csv` 의 `K_H(mmol/g) Pa)` 열 (논문 Figure 1·`fig_data_slim.csv` 와 같은 값). 65개 모두 `log10_KH > -3` ⇔ `KH_Label_binary = 1` 이 성립한다.
