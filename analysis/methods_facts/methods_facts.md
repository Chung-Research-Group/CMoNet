# 지시 29: 원고 방법 절 사실 확인 (조회만, 2026-11-30)
경로는 revision/ 기준. B = stageB, I = stageB_input/mefnet_v3_stageB_20261125.

| # | 항목 | 확인값 | 근거 |
|---|---|---|---|
| 1 | 보조 손실(patch 재구성) | 사용, λ = patch_aux_weight 0.20, cls_weight 1.0. grid를 쓰는 모델만(use_grid). 단계 B run config 전부 0.2 | code/configs/config.py:46-47; B/code/train_reg_B.py:178-186; B/runs/*/*/config.json |
| 1 | 보조 손실 형태 | 접근 가능 patch만 smooth L1(β 기본 1), 구조별 평균 후 구조 평균 | code/models/model.py:26-37 |
| 1 | 회귀 손실 β | SmoothL1Loss(beta=1.0), (group_id,label) group 가중치, class 가중치 없음 | B/code/train_reg_B.py:293, 163-176 |
| 1 | 타깃 정규화 | 없음(raw log10 K_H). label과 −3 기준 일치 assert | B/code/train_reg_B.py:13, 267-272 |
| 2 | accumulation 실제 batch(완료 trial, 전체 study 합) | 256→128×2: 265, 256→64×4: 16, 128→64×2: 23, 64→32×2: 1, 32→16×2: 2. ×8(32×8)은 0회 | B/studies/*/study.db user_attr grad_accum·micro_batch; B/code/tune_reg_fold.py:283-298 |
| 2 | 최종 선택 trial이 accumulation | T3_gate_f3, T8_nochg_gcca_f1·f3 | B/params_final2, B/gcca_main/params_final |
| 2 | R28 규칙 | best lr·wd의 log10 범위 양 끝 5%(fr ≤ 0.05 또는 ≥ 0.95) → 그쪽 경계만 10배 확장 → 새 study 50 COMPLETE(TPE seed 42) → val AUC가 더 높을 때만 채택. 맞음 | B/code/fill_B.py:66-80; B/code/tune_gcca_abl_B.py |
| 2 | R28 적용 | 5 study(C_cgcnn_f3 wd, T2_gcca_f1 wd, T3_gate_f0·f1 wd, T5_nograph_f3 lr). 채택은 T5_nograph_f3 1개 | B/studies/*/fill_summary.json |
| 3 | CGCNN | 1-output 선형, SmoothL1 β 1, 타깃 정규화 없음, group 1/n, 300 epoch/patience 30, val 물질 AUC 선택. 원본: MSE + train 평균·SD 정규화(옵션으로만 남김) | B/code/cgcnn_reg_B.py:1-17, 55-60, 89; B/jobs_B_final.tsv |
| 3 | MOFormer | 사전학습 Transformer + regressoionHead 512-256-128-64-1(ReLU), 첫 token. MSE, train 평균·SD 정규화, group 1/n, max 200 epoch/patience 10, val 물질 AUC 선택(원본: val MAE). 원본 config 파일은 로컬 사본에 없어 epoch 등 비교 불가 | stageA_regression/code/moformer_reg_A.py 문서; B/code/moformer_reg_B.py:46-71; cv5_work/.../2_MOFormer/MOFormer/model/transformer.py:34-41 |
| 3 | PMTransformer | RegressionHead Linear(hid,1), cls token. MSE, train 평균·SD 정규화, group 1/n(compute_regression 패치), 20 epoch(조기 종료 없음), batch 32(GPU당 8), lr 1e-4, wd 1e-2 = moftransformer 기본값. checkpoint = val 물질 AUC 최대(원본: val/the_metric) | stageA_regression/code/pmt_reg_A.py 문서·195-197; envs/ysh_pmt3/.../moftransformer/config.py:55-75; code/pmt/train_pmt.py:199 |
| 4 | "원자 근처 19%, 분산 1%" 정의 | IRMOF-1(1999[Zn][pcu]3[ASR]2) 1개 구조. 채널 φ(grid 채널 0). 0.5 Å 고정 grid 37³ = 50,653점 전부(접근 불가 점은 0으로 저장된 그대로). 각 점에서 가장 가까운 원자 중심까지 주기 거리 < 1.5 Å인 점 비율 = 19.04%, 그 점들의 Σ(φ−평균φ)² 비율 = 0.53%. 이 점들의 φ는 100% 0(접근 불가). rev2 30³ grid는 19.56% / 96.53% | stageB_final/scripts/values_B.py:284-292; stageB_final/scripts/make_irmof1_grid.py; stageB_final/figures/figure_data/FigureS8_fixed05/irmof1_grid_fixed05.npz |
| 4 | 그림 | Figure S8 변형 `FigureS8_fixed05`(원래 Figure S8은 rev2 30³ grid) | stageB_final/figures/FigureS8_fixed05.pdf |
| 5 | 네 방법 통과 CR | 6,594 (ASR 8,856에서 2,262 제거) | I/dataset/filter_summary.csv |
| 5 | 라벨 없음 제거 | 1,462 (none 1,221, unknown 240, KH_1 1) → 5,132 | 같음 |
| 5 | OMS 제외 | 2,458개. hydrophilic 1,036/1,755 = 59.0%, hydrophobic 1,422/3,377 = 42.1% 제거 | I/dataset/ASR_data_without_error_unlabeled*.csv |
| 5 | hydrophilic 비율 | 제외 전 34.2%(5,132), 제외 후 26.9%(2,674) | 같음 |
| 5 | 최종 2,674 | hydrophobic 1,955, hydrophilic 719 | 같음 |
| 5 | MOFid topology unknown | 1,225개(45.8%), 규칙 = mofid-v1 topology 필드가 없거나 UNKNOWN/ERROR/NA/MISMATCH/UNSTABLE 등. 같은 규칙으로 논문 데이터는 1,188(45.5%)이라 rev2 값 1,038(39.8%)은 재현 안 됨 | stageB_final/scripts/dataset_numbers_B.py:108-111; stageB_final/rev2_comparison/dataset_numbers.csv |
| 5 | RCSR 이름 / topological genome | 1,931 / 743 | dataset_numbers_B.py:105-106 |
| 5 | MOFid 없는 구조(formula key) | 139 | dataset_numbers_B.py:107 |
| 5 | 그룹 수 | 1,626 (2,674 기준; 그룹 파일 groups_2676은 제외 2개 포함 2,676행) | dataset_numbers.csv; stageB_input/grouping_cn/groups_2676/split_assignment_new.csv |
| 5 | 단일 구조 그룹 | 1,338개 = 82.3% | dataset_numbers.csv |
| 5 | 두 라벨 혼합 그룹 | 33 (구조 228개, 동수 8개) | dataset_numbers.csv |
| 5 | 평가 단위((group,label)) | 1,659 = 1,626 + 33 | B/runs/group/best_gcca_f?_s42/test_predictions.csv |
| 5 | 직접 채점 2,246개(csv 점수 없던 구조) | 그중 CR 324, 라벨 있음 228, 최종 noOMS 65 (= 추가 65개) | I/dataset/mofclassifier_direct_scores.csv (sample = mc_missing) |
| 5 | 제외 2개의 원래 class | 2024[Co][nan]3[ASR]2, 2024[Zn][pcu]3[ASR]2 모두 KH_Classes "weak", 4분류 1, 2분류 0(hydrophobic). 직접 점수 0.328, 0.322 | I/lists/removed_2_vs_paper.csv |
| 6 | GCCA 구조 단위 ROC-AUC | 0.8964 (SD 0.0180), n 2,674 | B/analysis/evaluation_units/r35_units.csv |
| 6 | GCCA 그룹 다수결 ROC-AUC | 동수 제외 0.8907 (0.0095), n 1,618; 동수 = hydrophilic 0.8893 (0.0083), n 1,626. 참고: 물질 단위 0.8837 (0.0124) | 같음 |
