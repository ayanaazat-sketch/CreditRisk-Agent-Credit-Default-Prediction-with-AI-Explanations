"""Generate a model-only report from saved metrics, without calling the LLM."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('metrics', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--label', required=True, help='Dataset and provenance (real, archived or synthetic)')
    a = p.parse_args()
    m = json.loads(a.metrics.read_text())
    lines = ['# Model evaluation', '', f'Data provenance: {a.label}', '',
             f'Rows: {m["rows_used"]:,}; holdout: {m["holdout_rows"]:,}; holdout default rate: {m["holdout_default_rate"]:.2%}.', '',
             '| Model | ROC AUC | Average precision |', '|---|---:|---:|']
    for key, name in [('lightgbm','LightGBM'),('logistic_baseline','Logistic regression'),('constant_baseline','Constant baseline')]:
        lines.append(f'| {name} | {m[key]["roc_auc"]:.4f} | {m[key]["pr_auc"]:.4f} |')
    delta = m['lightgbm']['roc_auc'] - m['logistic_baseline']['roc_auc']
    lines.extend(['', f'LightGBM minus logistic regression ROC AUC: {delta:+.4f}.', '', 'These metrics measure ranking, not calibration or lending suitability.'])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text('\n'.join(lines)+'\n', encoding='utf-8')

if __name__ == '__main__':
    main()
