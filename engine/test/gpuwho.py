"""Per-process GPU busy % from IORegistry AGXDeviceUserClient accumulatedGPUTime deltas. usage: gpuwho.py [secs] [n]"""
import re, subprocess, sys, time
def snap():
    out = subprocess.run(["ioreg", "-l", "-w0", "-c", "AGXDeviceUserClient"], capture_output=True, text=True, errors="replace").stdout
    d, cur = {}, None
    for line in out.splitlines():
        m = re.search(r'"IOUserClientCreator" = "pid (\d+), ([^"]*)"', line)
        if m: cur = (int(m.group(1)), m.group(2))
        if '"AppUsage"' in line and cur:
            d[cur] = d.get(cur, 0) + sum(int(x) for x in re.findall(r'"accumulatedGPUTime"=(\d+)', line))
    return d
dt = float(sys.argv[1]) if len(sys.argv) > 1 else 2; n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
for _ in range(n):
    a = snap(); t = time.time(); time.sleep(dt); b = snap(); el = time.time() - t
    u = ioreg = subprocess.run("ioreg -r -d 1 -c IOAccelerator | grep -o '\"Device Utilization %\"=[0-9]*' | head -1", shell=True, capture_output=True, text=True).stdout.strip()
    top = sorted(((b[k] - a.get(k, 0)) / (el * 1e9) * 100, k) for k in b)[::-1][:5]
    print(u, " | ".join(f"{p:.0f}% {k[1]}({k[0]})" for p, k in top if p >= 0.5), flush=True)
