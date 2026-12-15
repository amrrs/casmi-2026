"""Private validation only, never submit this script. Run the frozen V38, V43, V44 and V46 rankers on a new set of candidate lists."""
from pathlib import Path
import os,sys,json,shutil,hashlib
import numpy as np,pandas as pd
def _fresh_file(name):return next(Path('/kaggle/input').rglob(name))
assert not os.getenv('KAGGLE_IS_COMPETITION_RERUN')
_pack=_fresh_file('casmi26-gold-sub-v46.ipynb').read_bytes()
assert hashlib.sha256(_pack).hexdigest()=='13697a2975bf890342a4aa2f3cf2fb685c55dd51aaa7ac853c409d631fd0200f'
_cells38=json.loads(_pack)['cells']
def _read38(i):return ''.join(_cells38[i]['source'])
def _run38(i):exec(compile(_read38(i),f'cell{i}','exec'),globals())
for _ix38 in (2,3,7,8,32):_run38(_ix38)
BUNDLE=materialise_sources()
shutil.copytree(_v66ag_input,ROOT/'analog_src',dirs_exist_ok=True)
sys.path.insert(0,str(ROOT/'analog_src'))
# Use our private offline validation directory. The contest inputs stay untouched.
_orig_comp=COMP
COMP=Path('/tmp/fresh_replay')
COMP.mkdir(exist_ok=True)
(COMP/'train.parquet').symlink_to(_orig_comp/'train.parquet')
_test38=pd.read_parquet(_fresh_file('test46_spectra.parquet'))
_candidates38=pd.read_parquet(_fresh_file('test46_lists.parquet')).sort_values(['molecule_id','base_pos'])
assert set(_test38.molecule_id)==set(_candidates38.molecule_id)
assert not {'truth_key','scorer_key','smiles','cls','inchikey14'}&set(_test38.columns)
_test38.to_parquet(COMP/'test.parquet',index=False)
_pre38=_candidates38.groupby('molecule_id').smiles.agg(';'.join).reset_index()
_pre38.assign(smiles='C').to_csv(COMP/'sample_submission.csv',index=False)
_pre38.to_csv(ROOT/'submission.csv',index=False)
_pre38.to_csv(ROOT/'submission_pre_overlay.csv',index=False)
SAMPLE_IDS=_pre38.molecule_id.tolist()
LIB_MAX=_candidates38.groupby('molecule_id').library_max.max().to_dict()
pd.DataFrame({'molecule_id':SAMPLE_IDS,'library_max':[LIB_MAX[m] for m in SAMPLE_IDS]}).to_parquet(ROOT/'frozen_candidate_evidence.parquet',index=False)
# The notebook uses this switch to cap the visible example to 12. Use the full panel for validation.
IS_RERUN=True
print('Offline comparison',len(SAMPLE_IDS),'lists',len(_test38),'observations',flush=True)
for _ix38 in (37,38,39):_run38(_ix38)
_score_ids=set(_pre38.loc[_pre38.smiles.str.contains(';'),'molecule_id'])
assert _C2_E160_STATE and set(_C2_E160_STATE['_top25_by_mid'])==_score_ids
exec(_read38(41).split('exec(compile(_checked_source.decode()')[0],globals())
_rank38=_checked_source.decode()
_used40={}
_old43={};_new43={};_before44={};_before46={}
def _edit43(key,add):
    global _rank38
    assert _rank38.count(key)==1,key
    _rank38=_rank38.replace(key,key+'\n'+add)
_edit43('    # Save V38 before the optional last step so any failed check retains its rankings.',"    _old43.update(ranked_by_mid)")
_edit43('    # Write updated submission.csv cleanly!',"    _new43.update(ranked_by_mid)")
_edit43('    # The second search can insert one entrant below first place. Keep all V43 rankings on failure.',"    _before44.update(ranked_by_mid)")
_edit43('    # Confirm only unchanged original pairs, and never move a new database insertion.',"    _before46.update(ranked_by_mid)")
_fold40=pd.read_parquet(_fresh_file('test46_folds.parquet')).set_index('mid').cvfold.to_dict()
assert all(_fold40[m] in range(4) for m in SAMPLE_IDS)
def _change40(old,new):
    global _rank38
    assert _rank38.count(old)==1,old[:125]
    _rank38=_rank38.replace(old,new)
def _after40(old,addition):
    _change40(old,old+'\n'+addition)
_change40('    z_mean = z_acc / float(max(1, n_loaded))','    z_mean = z_acc')
_change40('        z_acc += eng.predict_molecules(recs_list, batch_size=64, max_specs=16).astype(np.float32)',"""
        ix40=[i for i,k in enumerate(active_mids) if cp.name=='dreams_cv4_f%d_best_fp16.pt'%_fold40[k]]
        if not ix40:continue
        z_acc[ix40]=eng.predict_molecules([recs_list[i] for i in ix40],batch_size=64,max_specs=16).astype(np.float32)
        for i in ix40:
            assert active_mids[i] not in _used40
            _used40[active_mids[i]]=cp.name
            if eng.lo_pi10k is not None:z_acc[i]-=eng.lo_pi10k
""")
_change40('    lo_pi = np.mean(lo_pis, axis=0).astype(np.float32) if lo_pis else None','    lo_pi = None')
compile(_rank38,'check43','exec')
exec(compile(_rank38,'check43','exec'),globals())
assert set(_old43)==set(_new43)==_score_ids and _v19_res['ensembled']==len(_score_ids)
assert _v19_res['gate43']['pairs']>0 and _v19_res['supplement']['scored']>0
print('health',_v19_res['gate43'],_v19_res['retrieval44'],flush=True)
assert _v19_res['retrieval44']['insertions']>0
assert len(_used40)==_v19_res['gate43']['pairs']
assert set(_before44)==set(_before46)==set(_old43)
assert all(x==_old43[m] or x==_old43[m][:2][::-1]+_old43[m][2:] for m,x in _before44.items())
assert all(x[0]==_before44[m][0] for m,x in _before46.items())
assert all(x==_before46[m] or x==_before46[m][:2][::-1]+_before46[m][2:] for m,x in _new43.items())
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from functools import lru_cache
_tk43=_taut_key_fn()
@lru_cache(None)
def _keys43(s):
    mol=Chem.MolFromSmiles(s)
    return (_tk43(s),Chem.MolToInchiKey(mol)[:14] if mol else None)
def _rr43(seq,k):return next((1./i for i,s in enumerate(seq,1) if k in _keys43(s)),0.)
_lab43=pd.read_parquet(_fresh_file('test46_labels.parquet')).set_index('mid')
print('Evaluation population',len(_lab43),len(_old43),flush=True)

assert len(_lab43)==600
_x43=_lab43[['cls','cvfold','query_lib']].rename(columns={'query_lib':'lib','cvfold':'fold'})
for name,ranked in [('v38',_old43),('v43',_before44),('v44',_before46),('v46',_new43)]:
    _x43[name]=[_rr43(ranked.get(m,[]),r.truth_key) for m,r in _lab43.iterrows()]
_x43.to_parquet('final600.parquet')
print('MRR',_x43[['v38','v43','v44','v46']].mean().to_dict(),flush=True)
import pyarrow.parquet as pq
sm43={}
for batch in pq.ParquetFile(_orig_comp/'train.parquet').iter_batches(columns=['inchikey14','normalized_smiles']):
    df=batch.to_pandas()
    g=df[df.inchikey14.isin(_lab43.truth_key)].drop_duplicates('inchikey14')
    sm43.update(zip(g.inchikey14,g.normalized_smiles))
    if len(sm43)==len(_lab43):break
def _sc43(k):
    try:return MurckoScaffoldSmiles(smiles=sm43[k],includeChirality=False) or 'acyclic'
    except Exception:return 'missing'
sc43=_lab43.truth_key.map(_sc43)

print('scaffolds',sc43.nunique(),'missing',sum(sc43=='missing'),flush=True)
for arm,ref in [('v43','v38'),('v44','v38'),('v46','v38'),('v44','v43'),('v46','v44')]:
    x=_x43
    d=x[arm]-x[ref]
    g=d.groupby(sc43).agg(['sum','size']).to_numpy()
    chunks=g[np.random.default_rng(461).integers(0,len(g),(12000,len(g)))].sum(axis=1)
    ci=np.quantile(chunks[:,0]/chunks[:,1],[.025,.975])
    print('RESULT',arm,'vs',ref,'gain',round(d.mean(),6),'CI',ci.round(6),'W/L',sum(d>0),sum(d<0),'T1',sum((x[arm]==1)&(x[ref]<1)),sum((x[arm]<1)&(x[ref]==1)),'new',sum((x[ref]==0)&(d>0)),'drop5',round(np.sort(d)[:-5].mean(),6),'no GNPS',round(d[x.lib!='gnps'].mean(),6),'drop strongest source',round(min(d[x.lib!=l].mean() for l in x.lib.unique()),6),flush=True)
    for col in ['cls','fold','lib']:print(arm,ref,col,d.groupby(x[col]).mean().round(6).to_dict(),flush=True)
