#!/usr/bin/env python3
"""Instruction 28 step 4: every line of the stage B analysis scripts (stageB/analysis/**.py, *.sh), the deliverable scripts
(stageB_final/scripts/*.py, build_all.sh) and the rev2 figure scripts used by them (stageB_final/_rev2_src/scripts/*.py) that
refers to a Mean run / Mean result (run prefixes best_none, abl_*_mean, ungrouped_best_none; labels CMoNet/MEFNet (Mean);
short name 'Mean'), with how it is handled in the GCCA copies (stageB/analysis_gcca/, stageB_final_gcca/).
Output: audit_mean_refs.csv, audit_mean_refs.md (per file)."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import re
from pathlib import Path
import pandas as pd
REV = legacy('revision')
PAT = re.compile(r"best_none|abl_novol_mean|abl_nochg_mean|CMoNet \(Mean\)|MEFNet \(Mean\)|['\"]Mean['\"]|CMoNet\\n\(Mean\)")
H = {  # file (relative to revision/) -> (handling, covered by instruction 28 item)
 'common_B.py': ('GCCA 사본: 주 모델 GCCA, w/o volume·w/o charge = GCCA run, ungrouped/time/R33 = GCCA run; Mean은 비교·참고 행으로 남김', '2, 3'),
 'inventory_B.py': ('GCCA 사본: 새 GCCA run 추가', '4 (추가 항목)'),
 'tuning_fill_B.py': ('변경 없음 (지시 25 튜닝 채우기 요약; T8 튜닝은 REPORT의 별도 표)', '4 (추가 항목, 변경 불요)'),
 'main_tables_B.py': ('GCCA 사본: Table 1·2, ungrouped, time, R33, R48 표가 GCCA 기준 (registry)', '5'),
 'make_predictions_B.py': ('registry로 자동 (GCCA 예측 포함)', '3 R13'),
 'stats_cv5_B.py': ('GCCA 사본: 비교 쌍의 기준을 GCCA로; 3.4 ungrouped = GCCA', '3 R36'),
 'paper_extras_B.py': ('GCCA 사본: ORDER·쌍·Figure 3b/3.4 = GCCA', '3 R36'),
 'section_numbers_B.py': ('GCCA 사본: GCCA 첫 줄', '3 파라미터 수'),
 'aggregate_cv_B.py': ('GCCA 사본: reference = MEFNet (GCCA), GCCA ablation 추가', '3 R36'),
 'aggregate_ungrouped_B.py': ('GCCA 사본: ungrouped_best_gcca 추가', '2 ungrouped'),
 'make_tables_B.py': ('GCCA 사본: 표 순서 GCCA 첫 줄, Table 2 기준 GCCA', '5'),
 'r36_significance_B.py': ('GCCA 사본: 쌍 기준 GCCA', '3 R36'),
 'r07_subset_B.py': ('GCCA 사본: GCCA vs MOFormer', '4 (추가 항목: R07)'),
 'lookup_pairs_B.py': ('registry로 자동', '3 R15'),
 'r15_leakage_B.py': ('GCCA 사본: GCCA (ungrouped GCCA run)', '3 R15/R26/R53'),
 'r21_mixed_excluded_B.py': ('GCCA 사본', '3 R21'),
 'r35_eval_units_B.py': ('registry(T1)로 자동', '3 R35'),
 'r40_operating_B.py': ('GCCA 사본: GCCA vs PMTransformer', '3 R40'),
 'r43_polymorph_B.py': ('GCCA 사본', '3 R43'),
 'r47_mechanism_B.py': ('GCCA 사본', '3 R47'),
 'repredict_val_B.py': ('GCCA 사본: best_gcca run의 val 재예측 (CPU)', '3 R50'),
 'r50_analyze_B.py': ('GCCA 사본', '3 R50'),
 'r33_lnysc_B.py': ('registry(OMS_MODELS)로 GCCA (a)/(b)', '3 R33 Ln/Y/Sc'),
 'r59_4_thresholds.py': ('registry로 자동', '3 R59-4'),
 'r59_5_cls_vs_reg.py': ('registry로 자동; GCCA 분류 run(runs_v3)은 있음, w/o volume·w/o charge GCCA 분류 run은 없음 → 계산 불가', '4 (추가 항목: R59-5)'),
 'r60_grid_rule.py': ('다시 적용하지 않음: 판정 파일 복사 + GCCA 참고 계산(r60_keep_and_gcca_ref.py)', '결정'),
 'step7_clip.py': ('Graph only만 사용 → 변경 없음', '해당 없음'),
 'compare_B.py': ('지시 25 비교(07:04 대 채운 튜닝)라 GCCA 사본에서 뺌', '해당 없음'),
 'instr27_main_model.py': ('지시 27 표 그대로 다시 계산', '근거'),
 'run_all_B.sh': ('GCCA 사본: R50 재예측 대상 best_gcca, 관문 GCCA_TRAIN_END', '4'),
 'prep_figbuild_B.py': ('GCCA 사본: common set·leakage·S9 = GCCA', '5 그림'),
 'run_figs_B.py': ('GCCA 사본: S5/S6/S9 = GCCA', '5 그림'),
 'values_B.py': ('GCCA 사본: 파라미터 비율·leakage 기준 GCCA', '5 rev2 대조'),
 'rev2_mapping.py': ('GCCA 사본: rev2 문장의 Mean 값을 GCCA 값과 대조 (세 pooling 비교는 세 모델 그대로)', '5 rev2 대조'),
 'make_main.py': ('GCCA 사본(_rev2_src): Figure 2 기준·Figure 3 Full·Figure 4 = GCCA', '5 그림'),
 'make_si.py': ('GCCA 사본(_rev2_src): S5/S6/S7 = GCCA', '5 그림'),
 'fig_roc_threshold.py': ('GCCA 사본(_rev2_src): 색 키 추가', '5 그림 S9'),
}
roots = [REV / 'stageB/analysis', REV / 'stageB_final/scripts', REV / 'stageB_final/_rev2_src/scripts']
rows = []
for r in roots:
    for f in sorted(list(r.rglob('*.py')) + list(r.rglob('*.sh'))):
        if '_partial' in f.parts or '__pycache__' in f.parts:
            continue
        for i, l in enumerate(f.read_text(errors='replace').split('\n'), 1):
            if PAT.search(l):
                h, item = H.get(f.name, ('확인 필요', '?'))
                rows.append(dict(file=str(f.relative_to(REV)), line=i, text=l.strip()[:160], handling=h, item=item))
for f in sorted({p for r in roots for p in list(r.rglob('*.py')) if '_partial' not in p.parts and '__pycache__' not in p.parts}):
    if not any(x['file'] == str(f.relative_to(REV)) for x in rows):
        h, item = H.get(f.name, ('Mean 참조 없음', '-'))
        rows.append(dict(file=str(f.relative_to(REV)), line=0, text='(no Mean reference)', handling=h, item=item))
T = pd.DataFrame(rows); O = legacy('revision/stageB_final_gcca/tuning'); T.to_csv(O / 'audit_mean_refs.csv', index=False)
S = T.groupby('file').agg(lines=('line', lambda x: int((x > 0).sum())), handling=('handling', 'first'), item=('item', 'first')).reset_index()
(O / 'audit_mean_refs.md').write_text('# 지시 28-4: Mean 결과를 읽는 곳 (파일별)\n\n' + S.to_markdown(index=False) + '\n')
print(S.to_string()); print('unhandled:', S[S.handling == '확인 필요'].file.tolist())
