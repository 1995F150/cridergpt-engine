"""Read-only Linux hardware inventory. Unavailable sensor values remain null."""
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def number(path, multiplier=1):
    value = read(path)
    return int(value)*multiplier if value and value.lstrip("-").isdigit() else None


def command(argv):
    if not shutil.which(argv[0]):
        return None
    try:
        result=subprocess.run(argv,capture_output=True,text=True,timeout=6)
        return result.stdout if result.returncode==0 else None
    except (OSError,subprocess.TimeoutExpired):
        return None


def sensors(directory):
    return [{"label":read(p.with_name(p.name.replace("_input","_label"))) or p.stem,
             "celsius":number(p,0.001)}
            for p in sorted(Path(directory).glob("hwmon*/temp*_input"))]


def inventory():
    memory = {line.split(":")[0]: int(line.split()[1])*1024
              for line in (read("/proc/meminfo") or "").splitlines() if line.startswith(("MemTotal:","MemAvailable:"))}
    cpuinfo=read("/proc/cpuinfo") or ""
    cores=set()
    for block in cpuinfo.split("\n\n"):
        identifiers=dict(re.findall(r"^(physical id|core id)\s*:\s*(\d+)$",block,re.M))
        if len(identifiers)==2:
            cores.add((identifiers["physical id"],identifiers["core id"]))
    devices=[]
    pci=command(["lspci","-Dnn"]) or ""
    names={line.split()[0]:line.split(":",3)[-1].strip() for line in pci.splitlines() if " [" in line}
    for card in sorted(Path("/sys/class/drm").glob("card*")):
        if not re.fullmatch(r"card\d+",card.name):
            continue
        device=(card/"device").resolve()
        vendor=read(device/"vendor")
        if not vendor:
            continue
        driver=(device/"driver").resolve().name if (device/"driver").is_symlink() else None
        devices.append({"drm_card":card.name,"pci_address":device.name,"pci_vendor_id":vendor,"pci_device_id":read(device/"device"),
                        "manufacturer":{"0x1002":"AMD","0x8086":"Intel","0x10de":"NVIDIA"}.get(vendor),
                        "model":names.get(device.name),"architecture":None,"kernel_driver":driver,
                        "vram_bytes":number(device/"mem_info_vram_total"),"vram_used_bytes":number(device/"mem_info_vram_used"),
                        "gtt_aperture_bytes":number(device/"mem_info_gtt_total"),
                        "utilization_percent":number(device/"gpu_busy_percent"),"temperatures":sensors(device/"hwmon")})
    vulkan=command(["vulkaninfo","--summary"]) or ""
    runtime_devices=[]
    for index,block in re.findall(r"^GPU(\d+):\s*$(.*?)(?=^GPU\d+:\s*$|\Z)",vulkan,re.M|re.S):
        fields=dict(re.findall(r"^\s*(deviceName|deviceType|driverName|driverInfo|apiVersion|vendorID|deviceID)\s*=\s*(.+)$",block,re.M))
        runtime_devices.append({"index":int(index),**fields})
    storage=shutil.disk_usage(".")
    temperatures=[{"sensor":read(chip/"name") or chip.name,
                   "label":read(path.with_name(path.name.replace("_input","_label"))) or path.stem,
                   "celsius":number(path,0.001)}
                  for chip in Path("/sys/class/hwmon").glob("hwmon*")
                  for path in chip.glob("temp*_input")]
    return {"hostname":platform.node(),"os":platform.platform(),"kernel":platform.release(),
            "cpu":{"architecture":platform.machine(),"threads":os.cpu_count(),"physical_cores":len(cores) or None,
                   "load_average":os.getloadavg()},
            "memory_bytes":memory,"disk_bytes":storage._asdict(),"gpus":devices,"temperatures":temperatures,
            "runtime_devices":{"vulkan":runtime_devices},
            "discovery_tools":{name:bool(shutil.which(name)) for name in ("vulkaninfo","clinfo","rocminfo","nvidia-smi","sycl-ls")}}
