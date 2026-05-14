#!/bin/bash
# 完整迭代流程: 批跑 -> 转5fps -> 裁剪 -> eval -> 对比
# 用法: run_iter.sh <variant_name>
set -e
VARIANT=$1
cd /sdd/xcm/Deep-EIoU/Deep-EIoU
echo "=== $VARIANT: batch run 1-10 ==="
/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python run_volleyball_batch.py 10 > /tmp/batch_$VARIANT.log 2>&1
echo "=== $VARIANT: convert + clip + eval ==="
/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python run_volleyball_eval.py 10 > /tmp/eval_$VARIANT.log 2>&1
# Clip to seqLength
/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python << 'PYEOF'
import os, configparser
GT_DIR='/sdd/xcm/TrackEval/data/gt/mot_challenge'
TR_DIR='/sdd/xcm/TrackEval/data/trackers/mot_challenge/DeepEIoU-xcm-number/data'
for n in range(1,11):
    ini=configparser.ConfigParser(); ini.read(os.path.join(GT_DIR,f'volleyball-{n}','seqinfo.ini'))
    sl=int(ini['Sequence']['seqLength'])
    src=os.path.join(TR_DIR,f'volleyball-{n}.txt')
    kept=[]
    with open(src) as f:
        for L in f:
            L=L.strip()
            if not L: continue
            if int(L.split(',')[0]) <= sl: kept.append(L)
    with open(src,'w') as f: f.write('\n'.join(kept)+'\n')
PYEOF
# Snapshot + eval
/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python eval_compare.py setup DeepEIoU-xcm-$VARIANT
/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python eval_compare.py eval DeepEIoU-xcm-$VARIANT
echo "=== $VARIANT: compare to baseline ==="
/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python eval_compare.py compare DeepEIoU-xcm-baseline-clipped DeepEIoU-xcm-$VARIANT
