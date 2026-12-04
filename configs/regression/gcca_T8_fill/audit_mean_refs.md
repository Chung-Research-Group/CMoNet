# 지시 28-4: Mean 결과를 읽는 곳 (파일별)

| file                                                       |   lines | handling                                                                                                | item             |
|:-----------------------------------------------------------|--------:|:--------------------------------------------------------------------------------------------------------|:-----------------|
| stageB/analysis/moformer_subset/r07_subset_B.py        |       5 | GCCA 사본: GCCA vs MOFormer                                                                               | 4 (추가 항목: R07)   |
| stageB/analysis/predictions/make_predictions_B.py      |       0 | registry로 자동 (GCCA 예측 포함)                                                                               | 3 R13            |
| stageB/analysis/leakage/lookup_pairs_B.py      |       0 | registry로 자동                                                                                            | 3 R15            |
| stageB/analysis/leakage/r15_leakage_B.py       |       3 | GCCA 사본: GCCA (ungrouped GCCA run)                                                                      | 3 R15/R26/R53    |
| stageB/analysis/mixed_label_groups/r21_mixed_excluded_B.py |       2 | GCCA 사본                                                                                                 | 3 R21            |
| stageB/analysis/R33_lnysc/r33_lnysc_B.py                   |       2 | registry(OMS_MODELS)로 GCCA (a)/(b)                                                                      | 3 R33 Ln/Y/Sc    |
| stageB/analysis/evaluation_units/r35_eval_units_B.py         |       0 | registry(T1)로 자동                                                                                        | 3 R35            |
| stageB/analysis/main_comparison/aggregate_cv_B.py        |       3 | GCCA 사본: reference = MEFNet (GCCA), GCCA ablation 추가                                                    | 3 R36            |
| stageB/analysis/main_comparison/aggregate_ungrouped_B.py |       2 | GCCA 사본: ungrouped_best_gcca 추가                                                                         | 2 ungrouped      |
| stageB/analysis/main_comparison/make_tables_B.py         |       3 | GCCA 사본: 표 순서 GCCA 첫 줄, Table 2 기준 GCCA                                                                 | 5                |
| stageB/analysis/main_comparison/paper_extras_B.py        |      11 | GCCA 사본: ORDER·쌍·Figure 3b/3.4 = GCCA                                                                   | 3 R36            |
| stageB/analysis/main_comparison/r36_significance_B.py    |       5 | GCCA 사본: 쌍 기준 GCCA                                                                                      | 3 R36            |
| stageB/analysis/main_comparison/section_numbers_B.py     |       1 | GCCA 사본: GCCA 첫 줄                                                                                       | 3 파라미터 수         |
| stageB/analysis/main_comparison/stats_cv5_B.py           |       6 | GCCA 사본: 비교 쌍의 기준을 GCCA로; 3.4 ungrouped = GCCA                                                          | 3 R36            |
| stageB/analysis/operating_point/r40_operating_B.py     |      15 | GCCA 사본: GCCA vs PMTransformer                                                                          | 3 R40            |
| stageB/analysis/shared_metal_linker/r43_polymorph_B.py           |       2 | GCCA 사본                                                                                                 | 3 R43            |
| stageB/analysis/duplicate_label_effects/r47_mechanism_B.py           |       2 | GCCA 사본                                                                                                 | 3 R47            |
| stageB/analysis/prefilter_gas/r50_analyze_B.py          |       3 | GCCA 사본                                                                                                 | 3 R50            |
| stageB/analysis/prefilter_gas/repredict_val_B.py        |       1 | GCCA 사본: best_gcca run의 val 재예측 (CPU)                                                                   | 3 R50            |
| stageB/analysis/R59_4_thresholds/r59_4_thresholds.py       |       0 | registry로 자동                                                                                            | 3 R59-4          |
| stageB/analysis/R59_5_cls_vs_reg/r59_5_cls_vs_reg.py       |       0 | registry로 자동; GCCA 분류 run(runs_v3)은 있음, w/o volume·w/o charge GCCA 분류 run은 없음 → 계산 불가                   | 4 (추가 항목: R59-5) |
| stageB/analysis/R60_grid_rule/r60_grid_rule.py             |       7 | 다시 적용하지 않음: 판정 파일 복사 + GCCA 참고 계산(r60_keep_and_gcca_ref.py)                                             | 결정               |
| stageB/analysis/common_B.py                                |       8 | GCCA 사본: 주 모델 GCCA, w/o volume·w/o charge = GCCA run, ungrouped/time/R33 = GCCA run; Mean은 비교·참고 행으로 남김 | 2, 3             |
| stageB/analysis/compare_vs_incomplete/compare_B.py         |       4 | 지시 25 비교(07:04 대 채운 튜닝)라 GCCA 사본에서 뺌                                                                    | 해당 없음            |
| stageB/analysis/pooling_selection/instr27_main_model.py   |       7 | 지시 27 표 그대로 다시 계산                                                                                       | 근거               |
| stageB/analysis/inventory/inventory_B.py                   |       4 | GCCA 사본: 새 GCCA run 추가                                                                                  | 4 (추가 항목)        |
| stageB/analysis/summary_tables/main_tables_B.py               |       4 | GCCA 사본: Table 1·2, ungrouped, time, R33, R48 표가 GCCA 기준 (registry)                                     | 5                |
| stageB/analysis/run_all_B.sh                               |       1 | GCCA 사본: R50 재예측 대상 best_gcca, 관문 GCCA_TRAIN_END                                                        | 4                |
| stageB/analysis/clipping/step7_clip.py                   |       0 | Graph only만 사용 → 변경 없음                                                                                  | 해당 없음            |
| stageB/analysis/hyperparameter_tuning/tuning_fill_B.py               |       4 | 변경 없음 (지시 25 튜닝 채우기 요약; T8 튜닝은 REPORT의 별도 표)                                                            | 4 (추가 항목, 변경 불요) |
| stageB_final/_rev2_src/scripts/descriptor_baseline.py      |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/_rev2_src/scripts/fig_roc_threshold.py        |       2 | GCCA 사본(_rev2_src): 색 키 추가                                                                              | 5 그림 S9          |
| stageB_final/_rev2_src/scripts/figstyle.py                 |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/_rev2_src/scripts/make_main.py                |      11 | GCCA 사본(_rev2_src): Figure 2 기준·Figure 3 Full·Figure 4 = GCCA                                           | 5 그림             |
| stageB_final/_rev2_src/scripts/make_scheme.py              |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/_rev2_src/scripts/make_si.py                  |       3 | GCCA 사본(_rev2_src): S5/S6/S7 = GCCA                                                                     | 5 그림             |
| stageB_final/_rev2_src/scripts/make_toc.py                 |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/_rev2_src/scripts/render_irmof1.py            |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/scripts/collect_figs_B.py                     |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/scripts/dataset_numbers_B.py                  |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/scripts/extract_rev2_numbers.py               |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/scripts/make_comparison.py                    |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/scripts/make_irmof1_grid.py                   |       0 | Mean 참조 없음                                                                                              | -                |
| stageB_final/scripts/make_tables_B.py                      |       5 | GCCA 사본: 표 순서 GCCA 첫 줄, Table 2 기준 GCCA                                                                 | 5                |
| stageB_final/scripts/prep_figbuild_B.py                    |       4 | GCCA 사본: common set·leakage·S9 = GCCA                                                                   | 5 그림             |
| stageB_final/scripts/rev2_mapping.py                       |       6 | GCCA 사본: rev2 문장의 Mean 값을 GCCA 값과 대조 (세 pooling 비교는 세 모델 그대로)                                           | 5 rev2 대조        |
| stageB_final/scripts/run_figs_B.py                         |       3 | GCCA 사본: S5/S6/S9 = GCCA                                                                                | 5 그림             |
| stageB_final/scripts/values_B.py                           |       6 | GCCA 사본: 파라미터 비율·leakage 기준 GCCA                                                                        | 5 rev2 대조        |
