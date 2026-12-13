"""Table 16: accuracy and latency are measured in separate runs."""
import argparse
import json
import statistics
from pathlib import Path

from eval_detector.model_outputs import labels, read_jsonl, resolve

MODELS = [('Qwen3', '0.6B', 'qwen3_0.6b'), ('Qwen3', '1.7B', 'qwen3_1.7b'),
          ('DeepSeek-R1', '1.5B', 'ds_r1_1.5b')]


def rows(runs=None):
    result = []
    for name, size, tag in MODELS:
        filename = f'student-after-fine-tuning_{tag}.jsonl'
        paths = [resolve(Path('results/evals') / directory / filename,
                         runs and Path(runs) / key)
                 for directory, key in [('ood/performance_smish_x', 'table16_accuracy'),
                                         ('latency/smish_x', 'table16_latency')]]
        accuracy_rows, latency_rows = [read_jsonl(p) for p in paths]
        y, pred = labels(accuracy_rows)
        latencies = [r['latency'] for r in latency_rows]
        if not y or not latencies or any(t <= 0 for t in latencies):
            raise ValueError(f'{name} {size}: empty predictions or missing/nonpositive latency')
        result.append(dict(model=name, size=size, accuracy=sum(a == b for a, b in zip(y, pred)) / len(y),
                           latency_s=statistics.mean(latencies), n_accuracy=len(y), n_latency=len(latencies),
                           latency_errors=sum(bool(r.get('error')) for r in latency_rows),
                           accuracy_path=str(paths[0]), latency_path=str(paths[1])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = rows(args.runs)
    print('Table 16: SmishX comparison (accuracy and latency have separate sample counts)')
    print(f"{'Model':<22} {'Size':<6} {'Accuracy':>9} {'Latency (s)':>12} {'n acc':>7} {'n lat':>7}")
    print(f"{'SmishX Qwen2.5-VL':<22} {'72B':<6} {'87.4%*':>9} {'60*':>12} {'--':>7} {'--':>7}")
    for row in result:
        print(f"{row['model']:<22} {row['size']:<6} {row['accuracy']:9.1%} {row['latency_s']:12.2f} "
              f"{row['n_accuracy']:7} {row['n_latency']:7}")
    print('* Baseline transcribed from Table 16 / SmishX, paper Appendix G; not rerun here.')
    print('SmishX reports a three-class task; ScamBridge collapses phishing/spam into scam.')
    print('Latency includes every recorded request, including errors; reruns use WORKERS=1 by default.')
    print(f"Smallest model: {72 / 0.6:.0f}x fewer parameters; {60 / result[0]['latency_s']:.1f}x lower latency than the published baseline.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
