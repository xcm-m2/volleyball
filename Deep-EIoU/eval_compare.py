#!/usr/bin/env python3
"""通用评估对比工具
用法:
  python eval_compare.py setup <variant>    # 把 DeepEIoU-xcm-number/data 拷贝到 <variant>/data
  python eval_compare.py eval <variant>     # 跑 TrackEval 对 <variant>
  python eval_compare.py compare A B [C..]  # 对比多个 variant 的 per-seq + 聚合
"""
import os, sys, csv, shutil, subprocess

TR_ROOT = '/sdd/xcm/TrackEval/data/trackers/mot_challenge'
EVAL_PY = '/home/soft/miniconda3/envs/trackeval/bin/python'

def setup(variant):
    src = os.path.join(TR_ROOT, 'DeepEIoU-xcm-number', 'data')
    dst_root = os.path.join(TR_ROOT, variant)
    dst = os.path.join(dst_root, 'data')
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f.endswith('.txt'):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    print(f'copied to {dst}')

def evaluate(variant):
    cmd = [EVAL_PY, 'scripts/run_mot_challenge.py',
           '--BENCHMARK', 'Volleyball', '--SPLIT_TO_EVAL', 'train',
           '--TRACKERS_TO_EVAL', variant,
           '--METRICS', 'HOTA', 'CLEAR', 'Identity',
           '--USE_PARALLEL', 'False', '--DO_PREPROC', 'False', '--SKIP_SPLIT_FOL', 'True']
    subprocess.run(cmd, cwd='/sdd/xcm/TrackEval', stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = os.path.join(TR_ROOT, variant, 'pedestrian_summary.txt')
    with open(p) as f: lines = f.read().strip().split('\n')
    head = lines[0].split(); vals = lines[1].split()
    summary = {h: v for h, v in zip(head, vals)}
    return summary

def load_detailed(variant):
    p = os.path.join(TR_ROOT, variant, 'pedestrian_detailed.csv')
    d = {}
    with open(p) as f:
        rd = csv.reader(f); head = next(rd); cols = {n:i for i,n in enumerate(head)}
        for row in rd:
            d[row[cols['seq']]] = {
                'HOTA': float(row[cols['HOTA___AUC']])*100,
                'DetA': float(row[cols['DetA___AUC']])*100,
                'AssA': float(row[cols['AssA___AUC']])*100,
                'MOTA': float(row[cols['MOTA']]),
                'IDF1': float(row[cols['IDF1']])*100,
                'IDSW': int(float(row[cols['IDSW']])),
            }
    return d

def compare(variants):
    data = {v: load_detailed(v) for v in variants}
    seqs = sorted([s for s in data[variants[0]] if s != 'COMBINED'], key=lambda s: int(s.split('-')[1])) + ['COMBINED']
    hdr = f'{"seq":<13}'
    for v in variants: hdr += f' | {v[:18]:<18}'
    print(hdr)
    print('  ' + 'HOTA       AssA       IDF1       IDSW')
    for s in seqs:
        line = f'{s:<13}'
        for v in variants:
            d = data[v][s]
            line += f' | {d["HOTA"]:5.2f} {d["AssA"]:5.2f} {d["IDF1"]:5.2f} {d["IDSW"]:>3}'
        print(line)

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'setup': setup(sys.argv[2])
    elif cmd == 'eval':
        s = evaluate(sys.argv[2])
        print(f'{sys.argv[2]}: HOTA={s["HOTA"]} AssA={s["AssA"]} IDF1={s["IDF1"]} IDSW={s["IDSW"]}')
    elif cmd == 'compare': compare(sys.argv[2:])
