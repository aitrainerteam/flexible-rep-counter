"""Revisão offline, sem editar o checkout e sem depender de arquivos de sessões.

Execute no diretório da biblioteca, com seu ambiente Python de desenvolvimento.
    python -I -B /caminho/para/reproduzir.py
    python -I -B /caminho/para/reproduzir.py --completo
A opção --biblioteca aceita o caminho de outro checkout que contenha o commit base.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BASE = "5d5bafce2e951233848d1b7ddbb14661fbeee5c9"
PATCHES = ("review/01-cpu.patch", "review/02-precision-final.patch")
GUARD = """
import os, sys, socket, runpy
def offline(event, args):
    if event.startswith("socket.") or event in ("os.system", "subprocess.Popen", "os.exec", "os.spawn"):
        raise PermissionError(event)
sys.addaudithook(offline)
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise RuntimeError("rede não bloqueada")
sys._contador_offline = True
sys.path.insert(0, "src")
"""
def digest(b):
    return hashlib.sha256(b).hexdigest()

def canonical(x):
    return digest(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())

def run(args, cwd, **kwargs):
    return subprocess.check_output(args, cwd=cwd, stdin=subprocess.DEVNULL, timeout=900, **kwargs)

def from_git(lib, *args):
    # Objects have to be available locally, including in partial clones.
    return run(["git", *args], lib, env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"})

def source(lib, dst, manifest):
    if from_git(lib, "rev-parse", "--verify", BASE+"^{commit}").decode().strip() != BASE:
        raise ValueError("base Git ausente")
    for name, checksum in manifest["base_files"].items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or rel.parts[0] not in ("src", "tests", "configs", "pyproject.toml", "README.md", "app", "visualizer", "main.py", "rep_counter.toml"):
            raise ValueError(name)
        b = from_git(lib, "cat-file", "blob", BASE+":"+name)
        if digest(b) != checksum:
            raise ValueError("fonte diferente de "+name)
        (dst/rel).parent.mkdir(exist_ok=True, parents=True)
        (dst/rel).write_bytes(b)

def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.flags.optimize:
        raise SystemExit("Use python -I -B sem -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--biblioteca", type=Path, default=Path.cwd())
    ap.add_argument("--completo", action="store_true", help="10 pares de CPU, 3 de memória, 448 cenários fixos e 1.280 com ruído")
    options = ap.parse_args()
    lib = options.biblioteca.resolve(strict=True)
    manifest = json.loads((ROOT/"manifesto.json").read_bytes())
    if manifest["base"]!=BASE:
        raise ValueError("base incompatível")
    for name,checksum in manifest["artifacts"].items():
        file=(ROOT/name).resolve()
        if not file.is_relative_to(ROOT) or digest(file.read_bytes())!=checksum:
            raise ValueError("integridade de "+name)
    print("Arquivos de revisão íntegros.",flush=True)
    with tempfile.TemporaryDirectory(prefix="nlf-review-") as tmp:
        root=Path(tmp)
        base=root/"base"
        opt=root/"branch"
        source(lib,base,manifest)
        import shutil
        shutil.copytree(base,opt)
        # git apply outside any repository, only within the new temporary tree.
        env=dict(PATH=os.defpath, HOME=str(root), LANG="C.UTF-8", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                 TMPDIR=tmp, GIT_CEILING_DIRECTORIES=tmp, GIT_CONFIG_NOSYSTEM="1", PYTHON_DOTENV_DISABLED="1",
                 OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", REP_COUNTER_INSTRUMENTATION="0",
                 FLEXIBLE_REP_COUNTER_CONFIG=str(opt/"configs/yolo_2d.toml"),
                 FLEXIBLE_REP_COUNTER_3D_CONFIG=str(opt/"configs/nlf_3d.toml"))
        for patch in PATCHES:
            run(["git","apply","--check","--whitespace=error",str(ROOT/patch)],opt,env=env)
            run(["git","apply","--whitespace=error",str(ROOT/patch)],opt,env=env)
        want={**manifest["base_files"],**manifest["changes"]}
        have={str(p.relative_to(opt)):digest(p.read_bytes()) for p in opt.rglob("*") if p.is_file()}
        if have!=want:
            raise ValueError("exportação com alterações inesperadas")
        local=all((lib/f).is_file() and digest((lib/f).read_bytes())==v for f,v in manifest["changes"].items())
        print("Oito arquivos reconstruídos. Correspondência com o checkout fornecido:",local,flush=True)
        python=[sys.executable,"-I","-B"]
        def blocked(text,*args):
            return run([*python,"-c", GUARD+text,*args],opt,env=env)
        tests=blocked("import pytest;raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','tests/test_counter_cpu_parity.py','tests/test_mirror_experiments.py']))")
        if b"28 passed" not in tests:
            raise ValueError(tests[-240:])
        print("28 testes novos aprovados.",flush=True)
        n=0
        for fps in ([15,30] if options.completo else [15]):
            args=["--fps",str(fps)]
            if not options.completo:
                args+=["--case","late_stop","alternating","only_incumbent_missing","predicted_in_sync","rest"]
            rows=blocked("sys.path.insert(0,'.');runpy.run_module('experiments.mirror_scenarios',run_name='__main__')",*args)
            for line in rows.splitlines():
                obj=json.loads(line)
                key="/".join((str(fps),obj["case"],obj["policy"]))
                if canonical(obj)!=manifest["synthetic"][key]:
                    raise ValueError("saída diferente em "+key)
                n+=1
        assert n==(448 if options.completo else 40)
        print(n,"simulações fixas idênticas.",flush=True)
        if options.completo:
            for i in range(8):
                body=blocked("sys.path.insert(0,'.');runpy.run_path(sys.argv.pop(1),run_name='__main__')",
                             str(ROOT/"lab/cold_trials.py"),str(i),str(i+1))
                if canonical(json.loads(body))!=manifest["noisy"][i]:
                    raise ValueError("cenário aleatório diferente no grupo "+str(i))
                print("Ruído",i+1,"de 8 confirmado.",flush=True)
        pairs=10 if options.completo else 2
        mem=3 if options.completo else 1
        print("Medindo CPU e memória em processos novos.",flush=True)
        data=json.loads(run([*python,"benchmarks/compare_counter_cpu.py","--before",str(base),
                             "--pairs",str(pairs),"--memory-pairs",str(mem)],opt,env=env))
        assert len(data["summary"])==7 and all(len(arm)==pairs for arm in data["cpu"].values())
        print(json.dumps(data["summary"],indent=2,allow_nan=False))
        print("Concluído. Os tempos variam entre ambientes. O resumo separa os sete modos.")
if __name__=="__main__":
    main()
