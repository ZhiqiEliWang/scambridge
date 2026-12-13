"""Table 9's reported ranges, with separately identified measurements and cost inputs."""
import argparse
import json
import re
from pathlib import Path

from eval_detector.table16_smishx import rows as smishx_rows

# Reported ranges are transcribed from Table 9; measurements below are computed from released data.
COMPARISON = [
    ['Prompting API LLMs', '>100 (assumed)', '2–10'],
    ['Prompting local SLMs', '0.6–2', '1–4'],
    ['SLM Label-only FT', '1–2', '1–4'],
    ['SmishX', '70+', '~60'],
    ['ScamBridge', '0.6–2', '1–4'],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--runs')
    parser.add_argument('--gpu-hour-usd', type=float, help='Assumed rental rate per GPU-hour; no rate is assumed by default')
    args = parser.parse_args()
    if args.gpu_hour_usd is not None and args.gpu_hour_usd < 0:
        parser.error('--gpu-hour-usd must be nonnegative')
    print('Table 9: model-size and latency ranges transcribed from the paper, Section 4.4.1.')
    print('Commercial model size >100B is a paper assumption; private model sizes are undisclosed.')
    print('| Method | Size (B) | Latency (s) |')
    print('|---|---|---|')
    for row in COMPARISON:
        print('| ' + ' | '.join(row) + ' |')
    print('The qualitative capability checkmarks are design comparisons in the paper, not computed metrics.')
    measured = smishx_rows(args.runs)
    print('\nMeasured server latency evidence (SmishX; model-specific data behind Table 16):')
    for row in measured:
        print(f"  {row['model']} {row['size']}: {row['latency_s']:.2f}s/message, n={row['n_latency']}")
    training = []
    for line in Path('train_detector/train_detectors.sh').read_text().splitlines():
        fields = line.split()
        if len(fields) == 6 and fields[1] == 'table1' and re.fullmatch(r'\d+', fields[5]):
            training.append(dict(model=fields[0], recorded_seconds=int(fields[5])))
    training_data = Path('data/fine_tuning_data/distillation_sft_mixture_v1/v1_mixture_psyscam.json')
    n = len(json.loads(training_data.read_text()))
    seconds = sum(row['recorded_seconds'] for row in training)
    print(f'\nTraining messages: {n} (released filtered PsyScam training set).')
    print('Recorded training times from train_detector/train_detectors.sh (paper W&B times; not new training):')
    for row in training:
        print(f"  {row['model']}: {row['recorded_seconds']}s")
    print(f'Total recorded wall time: {seconds}s = {seconds / 3600:.3f} hours.')
    print('Rental estimate = wall hours × GPUs per run × USD per GPU-hour; excludes teacher generation and setup.')
    print('GPU allocation and rental rates are assumptions; the released timing list alone does not establish the paper cost.')
    cost = None
    if args.gpu_hour_usd is not None:
        cost = seconds / 3600 * args.gpu_hour_usd
        print(f'Assuming one GPU per run at ${args.gpu_hour_usd:g}/GPU-hour: ${cost:.2f} across five detectors.')
    print('On-device latency and peak memory: bash main_exp_scripts/on_device_deployment.sh (Table 15).')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(dict(
        comparison_source='paper Table 9; reported size and latency ranges', comparison=COMPARISON,
        server_measurements=measured, training_messages=n, recorded_training=training,
        total_recorded_wall_seconds=seconds, assumed_gpu_hour_usd=args.gpu_hour_usd,
        estimated_cost_one_gpu_per_run_usd=cost), indent=2) + '\n')


if __name__ == '__main__':
    main()
