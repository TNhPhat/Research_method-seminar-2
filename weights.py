from pathlib import Path
import hashlib, requests

p = Path("private/cnn14.pth")
url = "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth"
if not p.exists():
    with requests.get(url, stream=True, timeout=240) as r:
        r.raise_for_status()
        with p.with_suffix(".part").open("wb") as out:
            for block in r.iter_content(1024 * 512):
                out.write(block)
    p.with_suffix(".part").replace(p)
assert hashlib.md5(p.read_bytes()).hexdigest() == "541141fa2ee191a88f24a3219fff024e"
