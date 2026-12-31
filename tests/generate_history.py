"""Re-create synthetic compatibility cases using the original tagged framework sources."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

# This is the only code executed by the old engine. No real data or approval.
SYNTHETIC = """
import json
from pathlib import Path
import yaml
from exp_logger import ExperimentTracker, amend_experiment
from scripts.evaluation import execute

root = Path.cwd()
cfg = root / 'configs'
(cfg/'tracking.yaml').write_text('evaluation_required: true\\nworkspace: {layout: ' + mode + '}\\n')
(cfg/'models.yaml').write_text('models: {my_model: {entrypoint: models/my_model/train.py, env: current}}')
model = root/'models/my_model'
model.mkdir(parents=True)
(model/'train.py').write_text('# synthetic fixture')
execute(root, 'init')
execute(root, 'validate')
spec = yaml.safe_load((cfg/'protocols/protocol_v1.yaml').read_text())
def score(uid, modules, predictions, **kwargs):
    with ExperimentTracker(workspace_root=root, model_name='my_model', project='Fixture',
            modules=modules, primary_metric='val_accuracy', resources={'parameter_count':10000},
            config=spec['training']['fixed'], seed=42, run_uid=uid,
            enable_mlflow=False, enable_system_metrics=False, quiet=True, **kwargs) as run:
        run.log_predictions([0,1,1,0], predictions, step=0)
        run.finish(checkpoint_path=run.run_dir / 'best.pt')
score('fixture_base', [], [0,1,0,0], candidate=True)
approval = execute(root, 'status')['approval_digest']
execute(root, 'freeze', approve=approval)
score('fixture_a', ['A'], [0,1,1,0], parent_id='exp_001')
amend_experiment('exp_002', workspace_root=root, analysis='synthetic',reason='fixture')
"""

def generate(tag, compact):
    contents = subprocess.check_output(["git", "archive", "--format=zip", tag, "experiment_manager",
        "exp_logger.py", "scripts", "configs/evaluation.example.yaml"], cwd=ROOT)
    with tempfile.TemporaryDirectory(prefix="research-history-") as tmp:
        root = Path(tmp)
        mode = 'compact' if compact else 'legacy'
        with zipfile.ZipFile(io.BytesIO(contents)) as z:
            z.extractall(root)
        for p in root.rglob('*.py'):
            raw = p.read_bytes().replace(b'\r\n',b'\n')
            p.write_bytes(raw.replace(b'\n', b'\r\n') if compact else raw)
        env = {k:v for k,v in os.environ.items() if not k.startswith('EXP_') and k!='PYTHONPATH'}
        subprocess.run([sys.executable, '-B', '-c', f'mode={mode!r}\n'+SYNTHETIC],
                       cwd=root, env=env, check=True)
        base = root/'.research' if compact else root
        keep = [root/'configs/tracking.yaml',root/'configs/models.yaml',root/'models/my_model/train.py',
                root/'configs/protocols/state.json',root/'configs/protocols/protocol_v1.yaml',
                base/'experiments.jsonl',base/('amendments.jsonl' if compact else 'experiments_amendments.jsonl'),
                base/('sync_state.json' if compact else 'tracking/sync_state.json'),
                *root.glob('runs/*/*/candidate.json'),*root.glob('runs/*/*/result.json')]
        files = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in keep}
        out=ROOT/'tests/fixtures'/f'workspace_{tag[:4].replace(".", "_")}.json'
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"source":tag,"files":files}, indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print(out.name, len(files))

if __name__ == '__main__':
    generate('v0.3.0', False)
    generate('v0.4.0', True)
