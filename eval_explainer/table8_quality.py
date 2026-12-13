"""Table 8, recomputed from released per-example metric scores without loading metric models."""
import argparse
import json
import statistics
from pathlib import Path

METHODS = [('Just PT', 'baseline_template_results.json'), ('Shuffled Gold', 'baseline_random_results.json'),
           ('ScamBridge', 'explainer_eval_results.json')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', default='results/evals/explainer_eval')
    parser.add_argument('--normalized-pt-keys', action='store_true', help='Just-PT scores use normalized PT names')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = {}
    counts = set()
    for method, filename in METHODS:
        scores = json.loads((Path(args.scores) / filename).read_text())
        result[method] = {}
        for metric in ('alignscore', 'bertscore'):
            values = scores[metric]['scores']
            counts.add(len(values))
            result[method][metric] = dict(mean=statistics.mean(values), n=len(values))
    if len(counts) != 1 or 0 in counts:
        raise ValueError(f'Metric sample counts must match and be nonzero: {counts}')
    print(f'Table 8: explanation quality; n={next(iter(counts))}; scores={args.scores}')
    baseline = ('PT keys normalized before template construction' if args.normalized_pt_keys
                else 'released scores (original builder)')
    print(f'Just-PT baseline: {baseline}')
    print(f"{'Metric':<15}" + ''.join(f'{m:>16}' for m, _ in METHODS))
    for metric, label in [('alignscore', 'AlignScore'), ('bertscore', 'BERTScore')]:
        print(f'{label:<15}' + ''.join(f"{result[m][metric]['mean']:16.3f}" for m, _ in METHODS))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(dict(scores=args.scores, just_pt_baseline=baseline, methods=result), indent=2) + '\n')


if __name__ == '__main__':
    main()
