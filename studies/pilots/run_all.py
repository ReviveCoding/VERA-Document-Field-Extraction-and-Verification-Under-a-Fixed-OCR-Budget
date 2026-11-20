"""Reproduce all local pilots synchronously. Refuses to overwrite saved results by default."""
from pathlib import Path
import argparse,subprocess,sys
p=argparse.ArgumentParser();p.add_argument('--overwrite-results',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parent
if any((root/'results').glob('E*.json')) and not a.overwrite_results:
    p.error('Saved results exist. Copy the package to an experiment directory and use --overwrite-results to rerun there.')
commands=[['synthetic_suite.py'],['revision_v2.py'],['digits_suite.py'],['digits_suite.py','--summarize'],['diffusion_suite.py'],['diffusion_suite.py','--summarize'],['queue_and_sampler_audit.py'],['residual_audit_suite.py'],['verify_pipeline.py'],['test_integrity.py']]
for cmd in commands:subprocess.run([sys.executable,str(root/'src'/cmd[0]),*cmd[1:]],cwd=root,check=True)
print('Completed all CPU pilots. See results/*.json; findings are not full-scale VLM evidence.')
