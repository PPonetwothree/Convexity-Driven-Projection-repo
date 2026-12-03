"""Generate numbered paper and appendix artifacts from completed full studies."""
from pathlib import Path
import sys
import subprocess
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# The actual November 9 PDF uses continuous numbering, including appendices.
FIGURES = {
    'Fig01_controlled_benchmark_geometries.pdf': (1, 'controlled_benchmark_geometries'),
    'Fig02_subspace_stability.pdf': (2, 'subspace_stability'),
    'Fig04_runtime_accuracy_tradeoff.pdf': (3, 'runtime_accuracy_tradeoff'),
    'Fig03_heldout_retention_calibration.pdf': (4, 'heldout_retention_calibration'),
    'Fig05_representative_projections.pdf': (5, 'representative_projections'),
    'Fig07_cylinder_CDP_PCA.pdf': (6, 'cylinder_CDP_PCA'),
    'Fig06_metric_task_correlations.pdf': (7, 'metric_task_correlations'),
    'Appendix_FigA02_sampled_pair_fidelity.pdf': (8, 'sampled_pair_fidelity'),
    'Appendix_FigA03_branch_CDP_PCA.pdf': (9, 'branch_CDP_PCA'),
    'Appendix_FigA04_loop_probes_control.pdf': (10, 'loop_probes_control'),
}
TABLES = {
    'generated/stability.tex': (2, 'subspace_stability'),
    'generated/e3.tex': (3, 'runtime_accuracy'),
    'generated/e4.tex': (4, 'baseline_embedding_metrics'),
    'generated_mechanisms/cylinder.tex': (5, 'cylinder_retention'),
    'generated/e5.tex': (6, 'downstream_performance'),
    'generated/correlations.tex': (7, 'metric_task_correlations'),
    'generated/connectivity.tex': (9, 'stability_endpoint_diagnostics'),
    'generated/sampled.tex': (10, 'sampled_pair_fidelity'),
    'generated/calibration.tex': (11, 'heldout_retention_diagnostics'),
    'generated/contrasts.tex': (12, 'paired_method_contrasts'),
    'generated/robustness.tex': (14, 'gaussian_perturbation_robustness'),
    'generated_mechanisms/all_designs.tex': (15, 'constructed_comparisons'),
    'generated_mechanisms/diagnostics.tex': (16, 'intrinsic_metric_diagnostics'),
}

def main():
    if not (ROOT/'outputs/full/e1.csv').is_file() or not (ROOT/'outputs/mechanisms/records.json').is_file():
        raise SystemExit('Run both full studies before generating the paper outputs.')
    with tempfile.TemporaryDirectory(prefix='cdp_report_') as tmp:
        dest = Path(tmp)
        for script in ('report.py', 'report_mechanisms.py'):
            subprocess.run([sys.executable, str(ROOT/'experiments'/script), '--destination', str(dest)], cwd=ROOT, check=True)
        for source, (number, label) in FIGURES.items():
            target=ROOT/'plots'/('paper' if number<=7 else 'appendix')/f'Fig{number:02d}_{label}.pdf'
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest/'figures'/source,target)
        for source, (number,label) in TABLES.items():
            target=ROOT/'results'/('paper' if number<=7 else 'appendix')/f'Table{number:02d}_{label}.tex'
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest/source,target)
            # The manuscript table generator uses simple LaTeX tabular rows.
            # Export the same displayed cells (including ranges and CI strings).
            import csv
            rows=[]
            for line in target.read_text().splitlines():
                if ' & ' in line and line.rstrip().endswith('\\\\'):
                    rows.append([x.strip() for x in line.rstrip()[:-2].split(' & ')])
            if not rows: raise ValueError(f'No table rows found in {target}')
            with target.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
                csv.writer(f).writerows(rows)
        print(f'Generated {len(FIGURES)} figures and {len(TABLES)} empirical tables (CSV and LaTeX).')
        print('Tables 1, 8 and 13 are static manuscript tables; see protocol and paper.')

if __name__=='__main__': main()
