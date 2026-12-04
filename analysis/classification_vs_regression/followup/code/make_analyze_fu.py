#!/usr/bin/env python3
"""analyze_fu.py <- instr35/code/analyze.py (asserted replacements): output followup/analysis, runs from followup/runs_merged
(instr35 runs, replaced by follow-up runs where they exist), stop rule read from followup/tuning/choice/*.json."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
F = legacy('revision/stageB_final_gcca/instr35/followup'); H = F.parent
s = (H / 'code/analyze.py').read_text()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep("H = Path(os.environ.get('I35_OUT', legacy('revision/stageB_final_gcca/instr35/followup'))); RUNS = Path(os.environ.get('I35_RUNS', H / 'runs'))   # env: smoke test only",
    "FU = legacy('revision/stageB_final_gcca/instr35/followup'); H = FU / 'analysis'; RUNS = FU / 'runs_merged'; H.mkdir(exist_ok=True)   # follow-up")
rep("""    STOPPED = {}
    for k in range(5):  # stop rule: a study with < 100 COMPLETE trials -> that model goes no further
        bp = _j.load(open(H / f'tuning/studies/tune_C_cgcnn_f{k}/best_params.json'))
        if bp['n_complete'] < 100:
            STOPPED.setdefault('CGCNN', []).append(f'split {k + 1}: {bp["n_complete"]} COMPLETE / {bp["n_fail"]} FAIL(OOM)')""",
"""    STOPPED = {}   # follow-up: stop rule from the choice files (base < 100 COMPLETE or R28 < 50 COMPLETE)
    S2M = {'T1_none': ['CMoNet (Mean)', 'w/o volume (Mean)'], 'T2_gcca': ['CMoNet (GCCA)'], 'T3_gate': ['CMoNet (Gate)'],
           'T4_nogrid': ['w/o grid', 'Graph only'], 'T5_nograph': ['w/o graph', 'Grid only'], 'T6_nochg_mean': ['w/o charge (Mean)'],
           'T7_graphonly_nochg': ['Graph only w/o charge'], 'C_cgcnn': ['CGCNN']}
    for t, ms in S2M.items():
        for k in range(5):
            ch = _j.load(open(FU / f'tuning/choice/tune_{t}_f{k}.json'))
            if ch.get('stop'):
                for m in ms:
                    STOPPED.setdefault(m, []).append(f'split {k + 1}: {ch["decision"]}')""")
s = '# [Instruction 35 follow-up copy, made by followup/code/make_analyze_fu.py]\n' + s
(F / 'code/analyze_fu.py').write_text(s); print('ok')
