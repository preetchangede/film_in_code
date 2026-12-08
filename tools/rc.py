#!/usr/bin/env python3
"""Render control for the Colab L4 node.

  rc.py push                      upload src/ to /content/film/src
  rc.py setup                     install Blender 4.5 LTS on the VM (once per VM)
  rc.py run NAME script.py [-- args]   start a background Blender job (log: /content/film/logs/NAME.log)
  rc.py status [NAME]             show running jobs and log tails
  rc.py fetch REMOTE LOCAL        download a file or directory (tarred on the VM)
  rc.py py "code"                 run Python on the VM
  rc.py gpu                       nvidia-smi summary
"""
import os
import subprocess
import sys
import tarfile
import tempfile

SESSION = os.environ.get('RC_SESSION', 'r1')
COLAB = os.environ.get('COLAB_BIN', '/tmp/claude-0/s/052304500366/scratchpad/bin/colab')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE = '/content/film'
BLENDER_URL = 'https://download.blender.org/release/Blender4.5/blender-4.5.17-linux-x64.tar.xz'
BLENDER = '/content/blender/blender-4.5.17-linux-x64/blender'


def colab(*args, stdin=None, check=True, capture=False, timeout=180, retries=3):
    cmd = [COLAB] + list(args)
    env = dict(os.environ, PYTHON_KEYRING_BACKEND='keyrings.alt.file.PlaintextKeyring')
    last = None
    for attempt in range(retries):
        try:
            r = subprocess.run(cmd, input=stdin, text=True, env=env,
                               stdin=None if stdin is not None else subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            last = 'timeout'
            print(f'[rc] colab {args[0]} timed out (attempt {attempt + 1})', file=sys.stderr)
            continue
        out = r.stdout or ''
        if 'Connection was lost' in out or (r.returncode != 0 and 'RuntimeError' in out):
            last = out[-400:]
            print(f'[rc] connection lost (attempt {attempt + 1}), retrying', file=sys.stderr)
            continue
        if not capture:
            print(out, end='')
        if check and r.returncode != 0:
            raise SystemExit(f'colab {args[0]} failed ({r.returncode})\n' + out[-2000:])
        return out if capture else r.returncode
    raise SystemExit(f'colab {args[0]} failed after {retries} attempts: {last}')


def py(code, capture=False):
    return colab('exec', '-s', SESSION, stdin=code, capture=capture)


def push(paths=('src', 'build')):
    with tempfile.TemporaryDirectory() as td:
        tgz = os.path.join(td, 'src.tgz')
        with tarfile.open(tgz, 'w:gz') as tf:
            for p in paths:
                tf.add(os.path.join(ROOT, p), arcname=p,
                       filter=lambda ti: None if ('__pycache__' in ti.name or ti.name.endswith('.pyc')) else ti)
        colab('upload', '-s', SESSION, tgz, f'{REMOTE}/src.tgz')
    py(f"import tarfile,os\nos.makedirs('{REMOTE}',exist_ok=True)\n"
       f"tarfile.open('{REMOTE}/src.tgz').extractall('{REMOTE}')\nprint('pushed', os.listdir('{REMOTE}/src'))")


def push_file(local, remote):
    colab('upload', '-s', SESSION, local, remote)


def setup():
    code = f"""
import os, subprocess
os.makedirs('/content/blender', exist_ok=True)
os.makedirs('{REMOTE}/logs', exist_ok=True); os.makedirs('{REMOTE}/out', exist_ok=True)
if not os.path.exists('{BLENDER}'):
    subprocess.run('cd /content/blender && wget -q {BLENDER_URL} -O b.tar.xz && tar xf b.tar.xz && rm b.tar.xz', shell=True, check=True)
subprocess.run('apt-get -qq install -y libxi6 libxkbcommon0 libxxf86vm1 libxfixes3 libxrender1 libgl1 libsm6 >/dev/null 2>&1', shell=True)
r = subprocess.run(['{BLENDER}', '-b', '--version'], capture_output=True, text=True)
print(r.stdout.splitlines()[0] if r.stdout else r.stderr[-500:])
print(subprocess.run('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader', shell=True, capture_output=True, text=True).stdout)
print('cpus', os.cpu_count())
"""
    py(code)


def run(name, script, args):
    argstr = ' '.join(repr(a) for a in args)
    code = f"""
import subprocess, os, shlex
os.makedirs('{REMOTE}/logs', exist_ok=True)
log = open('{REMOTE}/logs/{name}.log', 'w')
cmd = ['{BLENDER}', '-b', '--factory-startup', '-noaudio', '-P', '{REMOTE}/{script}', '--'] + [{', '.join(repr(a) for a in args)}]
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd='{REMOTE}', start_new_session=True)
open('{REMOTE}/logs/{name}.pid','w').write(str(p.pid))
print('started', '{name}', p.pid)
"""
    py(code)


def status(name=None):
    code = f"""
import os, glob, subprocess
for pidf in sorted(glob.glob('{REMOTE}/logs/*.pid')):
    n = os.path.basename(pidf)[:-4]
    if {name!r} and n != {name!r}:
        continue
    pid = int(open(pidf).read())
    alive = os.path.exists(f'/proc/{{pid}}') and 'blender' in open(f'/proc/{{pid}}/cmdline').read() if os.path.exists(f'/proc/{{pid}}') else False
    log = open(f'{REMOTE}/logs/{{n}}.log', errors='replace').read().splitlines()
    tail = [l for l in log if l.strip()][-6:]
    print(f'== {{n}} pid={{pid}} {{"RUNNING" if alive else "done"}}')
    for l in tail: print('   ', l[:220])
print(subprocess.run('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip())
"""
    py(code)


def fetch(remote, local):
    code = f"""
import tarfile, os
src = {remote!r}
if os.path.isdir(src):
    with tarfile.open('/content/_fetch.tar', 'w') as tf:
        tf.add(src, arcname=os.path.basename(src.rstrip('/')))
    print('tarred')
"""
    py(code)
    os.makedirs(local, exist_ok=True) if not os.path.splitext(local)[1] else None
    if os.path.splitext(remote)[1]:
        colab('download', '-s', SESSION, remote, local)
    else:
        tmp = os.path.join(tempfile.gettempdir(), '_fetch.tar')
        colab('download', '-s', SESSION, '/content/_fetch.tar', tmp)
        with tarfile.open(tmp) as tf:
            tf.extractall(local)
        os.remove(tmp)
    print('fetched ->', local)


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(0)
    cmd = a[0]
    if cmd == 'push':
        push()
    elif cmd == 'setup':
        setup()
    elif cmd == 'run':
        name, script = a[1], a[2]
        rest = a[4:] if len(a) > 3 and a[3] == '--' else a[3:]
        run(name, script, rest)
    elif cmd == 'status':
        status(a[1] if len(a) > 1 else None)
    elif cmd == 'fetch':
        fetch(a[1], a[2])
    elif cmd == 'py':
        py(a[1])
    elif cmd == 'gpu':
        py("import subprocess;print(subprocess.run('nvidia-smi',shell=True,capture_output=True,text=True).stdout)")
    else:
        print(__doc__)
