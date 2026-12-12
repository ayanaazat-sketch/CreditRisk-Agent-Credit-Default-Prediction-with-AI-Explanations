"""Aggregate diagnostics for the saved model and untouched holdout."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,roc_auc_score,confusion_matrix,ConfusionMatrixDisplay
from creditrisk import config as C
from creditrisk.data import load_raw,to_model_matrix
from creditrisk.model import load_bundle,predict_proba
from creditrisk.train import _baseline_frame
from creditrisk.subgroups import age_group_metrics

def main():
    out=C.ROOT/'reports/extended'; out.mkdir(parents=True,exist_ok=True)
    b=load_bundle(); h=pd.read_csv(C.HOLDOUT_PATH); x=to_model_matrix(h,b['category_levels']); y=h[C.TARGET]; p=predict_proba(b,x); q=b['baseline'].predict_proba(_baseline_frame(x))[:,1]
    def save(name):
        plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=150); plt.close()
    plt.figure(figsize=(6,5))
    for name,s in [('LightGBM',p),('Logistic regression',q)]:
        f,t,_=roc_curve(y,s); plt.plot(f,t,label=f'{name}: {roc_auc_score(y,s):.4f}')
    plt.plot([0,1],[0,1],'--'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.legend(); save('roc')
    cm=confusion_matrix(y,p>=C.BAND_MEDIUM_MAX,labels=[0,1]); ConfusionMatrixDisplay(cm,display_labels=['No default','Default']).plot(colorbar=False); plt.title('High-risk threshold: 15%'); save('confusion')
    pd.Series(b['model'].booster_.feature_importance(importance_type='gain'),index=x.columns).nlargest(12).sort_values().plot.barh(figsize=(8,5)); plt.xlabel('Split gain (not causal importance)'); save('importance')
    raw=load_raw(C.RAW_TRAIN); missing=raw.isna().mean(); missing.to_csv(out/'missingness.csv'); missing.nlargest(12).sort_values().mul(100).plot.barh(figsize=(8,5)); plt.xlabel('Missing values (%)'); save('missingness')
    groups=age_group_metrics(zip(h.AGE_YEARS,y,p),C.BAND_MEDIUM_MAX)['groups']; a=pd.DataFrame(groups).T; a.to_csv(out/'age_groups.csv'); a.loc[a.applications>0,['false_positive_rate','false_negative_rate']].plot.bar(rot=0,figsize=(8,4)); plt.ylabel('Error rate at 15% threshold'); save('age_errors')
    lines=['# Extended model evaluation','',f'Raw applications: {len(raw):,}; holdout: {len(h):,}.',f'ROC AUC: LightGBM {roc_auc_score(y,p):.4f}; logistic regression {roc_auc_score(y,q):.4f}.',f'At 15%: TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}.','', '| Age group | N | FPR | FNR |','|---|---:|---:|---:|']
    for name,g in a.iterrows():
        if g.applications: lines.append(f'| {name} | {int(g.applications)} | {g.false_positive_rate:.1%} | {g.false_negative_rate:.1%} |')
    lines+=['','Different subgroup error rates do not establish fairness or causality. Age is a model feature. Historical data may not generalize. Educational prototype only, not for actual lending.','', 'Plots: [ROC](roc.png), [confusion](confusion.png), [importance](importance.png), [missingness](missingness.png), [age errors](age_errors.png).','', 'Reproduce with `python scripts/extended_analysis.py` after full-data training.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
