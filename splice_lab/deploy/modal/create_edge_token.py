"""Create a Modal workspace proxy token for the web -> gpu hop and store it as the Modal secret
'sae-faithfulness-demo-edge' (MODAL_KEY, MODAL_SECRET). Nothing secret is printed or written outside a 0600 temp file
that is deleted on exit. Used by deploy.sh only when that secret does not exist yet."""
import json, os, subprocess, sys, tempfile

MODAL = os.environ.get('MODAL', os.path.expanduser('~/sae-project/modal-venv/bin/modal'))
out = subprocess.run([MODAL, 'workspace', 'proxy-tokens', 'create', '--name', 'sae-faithfulness-demo-edge', '--json'],
                     capture_output=True, text=True, check=True).stdout
d = json.loads(out)
key, sec = d['Modal-Key'], d['Modal-Secret']          # (the 'Authorization' field holds both, as one bearer value)
assert key.startswith('wk-') and sec.startswith('ws-'), 'unexpected proxy-token format'
fd, path = tempfile.mkstemp()
try:
    with os.fdopen(fd, 'w') as f:
        f.write(f'MODAL_KEY={key}\nMODAL_SECRET={sec}\n')
    subprocess.run([MODAL, 'secret', 'create', 'sae-faithfulness-demo-edge', '--from-dotenv', path],
                   check=True, capture_output=True)
finally:
    os.remove(path)
# New tokens are scoped: without this they are refused ("invalid credentials for proxy authorization").
env = os.environ.get('MODAL_ENVIRONMENT', 'main')
subprocess.run([MODAL, 'workspace', 'proxy-tokens', 'allow', d['Modal-Key'], env], check=True, capture_output=True)
print('created proxy token and Modal secret sae-faithfulness-demo-edge (fields:', sorted(d), ')')
