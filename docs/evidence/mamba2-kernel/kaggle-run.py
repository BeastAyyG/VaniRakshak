import subprocess, sys, os, time, json, shutil
# Same script runs on Kaggle (/kaggle/working) and on a rented VM (WORKDIR env). No credentials used.
W=os.environ.get("WORKDIR") or "/kaggle/working"; os.makedirs(W,exist_ok=True); R=W+"/repo"
PR_SHA=os.environ.get("PR41_SHA","track/mamba-2")
def sh(cmd, log=None):
    t=time.time(); print("$",cmd,flush=True)
    p=subprocess.run(cmd,shell=True,executable="/bin/bash",stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    out=p.stdout
    if log: open(f"{W}/{log}","w").write(out)
    print(out[-3000:] if log else out, flush=True)
    print(f"[exit {p.returncode} in {time.time()-t:.0f}s]",flush=True)
    return p.returncode
sh("nvidia-smi; nvcc --version; python --version; pip list 2>/dev/null | grep -Ei '^(torch|triton|numpy|ninja|packaging|wheel|setuptools|einops) '; nproc; free -g",log="env.log")
sh("python -c \"import torch;print(torch.__version__,torch.version.cuda,torch.cuda.is_available(),[(torch.cuda.get_device_name(i),torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())])\"",log="torch.log")
sh(f"rm -rf {R}; git clone https://github.com/BeastAyyG/VaniRakshak.git {R} && cd {R} && git checkout {PR_SHA} && git rev-parse HEAD && git checkout e9e3fffec34e9c19a4c344f8be8386054f8860b6 -- ml/paired_eval tests/paired_eval docs/evaluation && git status --short | head -20",log="clone.log")
cap=subprocess.run("python -c \"import torch;c=torch.cuda.get_device_capability();print('%d.%d'%c)\"",shell=True,capture_output=True,text=True).stdout.strip()
env=f"export TORCH_CUDA_ARCH_LIST={cap} MAX_JOBS={os.environ.get('MAX_JOBS','4')} NVCC_THREADS=1 PIP_NO_CACHE_DIR=1; "
sh("pip install -q ninja packaging wheel einops pytest",log="deps.log")
sh(env+"pip install -v --no-build-isolation 'causal-conv1d @ git+https://github.com/Dao-AILab/causal-conv1d.git@cd81f0413cad2fc1e6f17e785ac39f59aae690cd'",log="install-causal-conv1d.log")
sh(env+"pip install -v --no-build-isolation 'mamba-ssm @ git+https://github.com/state-spaces/mamba.git@a14b1dff0454a3bc27d9eb31355dc01e4b2490ec'",log="install-mamba-ssm.log")
sh("pip list 2>/dev/null | grep -Ei 'mamba|causal|torch|triton'; grep -hE 'Resolved .* to commit' %s/install-*.log"%W,log="versions.log")
rc=sh(f"cd {R} && python -m pytest tests/mamba2 -v -s -rs 2>&1",log="pytest.log")
bench='''
import time,torch,json
from ml import mamba2_bidir as M
res={}
for name in ("fp32","float16","bfloat16"):
    if name=="bfloat16" and torch.cuda.get_device_capability()[0]<8: res[name]="skipped: sm<80"; continue
    h=M.Mamba2BidirHead().cuda().train(); assert h.uses_real_kernel is True
    ctx=(lambda: torch.autocast("cuda",dtype=getattr(torch,name))) if name!="fp32" else (lambda: torch.autocast("cuda",enabled=False))
    for b in (1,8):
        f=[torch.randn(b,199,768,device="cuda") for _ in range(12)]
        def step():
            h.zero_grad()
            with ctx(): o=h(f)[1]
            o.float().sum().backward()
        try:
            torch.cuda.reset_peak_memory_stats()
            for _ in range(2): step()
            torch.cuda.synchronize(); t=time.time()
            for _ in range(5): step()
            torch.cuda.synchronize(); fb=(time.time()-t)/5
            h.eval()
            with torch.no_grad(), ctx():
                for _ in range(2): h(f)
                torch.cuda.synchronize(); t=time.time()
                for _ in range(10): h(f)
                torch.cuda.synchronize(); fw=(time.time()-t)/10
            h.train()
            res[f"{name}_batch{b}"]=dict(uses_real_kernel=h.uses_real_kernel,fwd_s=fw,fwd_bwd_s=fb,peak_mem_mib=torch.cuda.max_memory_allocated()/2**20)
        except Exception as e:
            res[f"{name}_batch{b}"]="FAILED: %r"%(e,)
print(json.dumps(res,indent=1))
open("BENCHOUT","w").write(json.dumps(res))
'''.replace("BENCHOUT",__import__("os").environ.get("WORKDIR","/kaggle/working")+"/bench.json")
open(R+"/_bench.py","w").write(bench)
sh(f"cd {R} && python _bench.py",log="bench.log")
shutil.rmtree(R,ignore_errors=True)
print("PYTEST_RC",rc)
