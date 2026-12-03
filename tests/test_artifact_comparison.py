"""Release validation must accept roundoff but reject changed scientific results."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'artifact_comparison', Path(__file__).resolve().parents[1] / 'experiments/artifact_comparison.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_summary_roundoff_and_material_changes(tmp_path):
    original = tmp_path / 'original.csv'
    regenerated = tmp_path / 'regenerated.csv'
    original.write_text('benchmark,n,value\na,1000,0.006\nb,1000,\n')
    regenerated.write_text('benchmark,n,value\na,1000,0.00600000000005\nb,1000,\n')
    assert module.compare_csv(original, regenerated)['passed']
    for changed in [
        'benchmark,n,value\na,1000,0.006001\nb,1000,\n',
        'benchmark,n,value\na,999,0.006\nb,1000,\n',
        'benchmark,n,value\nb,1000,\na,1000,0.006\n',
        'benchmark,n,value\na,1000,0.006\nb,1000,0\n',
    ]:
        regenerated.write_text(changed)
        assert not module.compare_csv(original, regenerated)['passed']
