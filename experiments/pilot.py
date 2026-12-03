"""Availability-only pilot. Never computes retention or certificate gaps."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import numpy as np
from src.cdp.config import CFG,CONFIG_PATH,output_dir
from src.cdp.benchmarks import cloud
from src.cdp.cdp import exact_cdp

def main():
    out=output_dir('pilot');out.mkdir(parents=True,exist_ok=True); rows=[]; chosen=None
    for ncal in CFG['calibration']['pilot_sizes']:
        passed=True
        for b in CFG['benchmarks']:
            for seed in CFG['pilot_seeds']:
                _,X,t=cloud(b,CFG['calibration']['n_fit'],seed)
                f=exact_cdp(X,knn=CFG['knn'])
                _,C,_=cloud(b,ncal,seed,True,t)
                c=exact_cdp(C,knn=CFG['knn'],retain=True)
                cutoff=float(np.quantile(c['pairs']['r'],CFG['calibration']['strong_quantile'])) if c['n_admissible'] else float('nan')
                ns=int(np.sum(c['pairs']['r']<=cutoff))
                ok=f['n_components']==1 and c['n_components']==1 and c['n_admissible']>=CFG['calibration']['min_pairs'] and ns>=CFG['calibration']['min_strong_pairs']
                passed &= ok
                row=dict(benchmark=b,seed=seed,n_fit=len(X),n_cal=ncal,fit_components=f['n_components'],cal_components=c['n_components'],admissible=c['n_admissible'],strong_pairs=ns,excluded_num=c['n_excluded_num'],eligible=ok)
                rows.append(row);pd.DataFrame(rows).to_csv(out/'availability.csv',index=False)
                print(json.dumps(row),flush=True)
        if passed:chosen=ncal;break
    decision={'chosen_n_cal':chosen,'criterion':CFG['calibration']['decision_rule'],'gap_statistics_used':False,'pilot_seeds':CFG['pilot_seeds']}
    (out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    if chosen is None:raise RuntimeError('No prespecified pilot size passed availability. Design requires further consideration.')
    print('AVAILABILITY DESIGN SELECTED',chosen,flush=True)
if __name__=='__main__':main()
