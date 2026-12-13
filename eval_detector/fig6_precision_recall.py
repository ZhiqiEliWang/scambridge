"""Plot the Table 1 student runs and the PT-guided teacher in Figure 6."""
import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from eval_detector.model_outputs import labels, read_jsonl, resolve
from eval_detector.performance import compute_metrics, get_model_output_filename
from eval_detector.visualizations import MODEL_TYPE_ORDER, parse_experiment_name, precision_recall_plane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--runs')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load('config/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_1458.yaml')
    summaries = []
    print(f"{'Model':<65} {'Precision':>9} {'Recall':>9} {'n':>5}")
    for model in cfg.models:
        kind, _ = parse_experiment_name(model.name)
        if kind not in MODEL_TYPE_ORDER or 'no-filter' in model.name.lower():
            continue
        path = resolve(Path(cfg.output_directory) / get_model_output_filename(model.name),
                       args.runs and Path(args.runs) / 'table1')
        y, pred = labels(read_jsonl(path))
        metrics = compute_metrics(pred, y)
        summaries.append(dict(name=model.name, metrics=metrics, n=len(y), path=str(path)))
        print(f"{model.name:<65} {metrics['precision']:9.3f} {metrics['recall']:9.3f} {len(y):5}")
    precision_recall_plane(summaries, str(out))
    (out / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')


if __name__ == '__main__':
    main()
