from remotezip import RemoteZip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests, zlib, struct, time

url = "https://zenodo.org/records/11654546/files/cuco_db_v3.zip"
p = Path("private/raw")
p.mkdir(exist_ok=True, parents=True)
with RemoteZip(url, timeout=90) as z:
    files = z.infolist()


def fetch(group):
    fs = [
        f
        for f in files
        if group in f.filename
        and f.filename.endswith(
            (".csv", ".wav", ".pkl") if "Vowels/E" in group else (".csv", ".wav")
        )
    ]

    def valid(f):
        path = p / Path(f.filename).name
        return path.exists() and zlib.crc32(path.read_bytes()) == f.CRC

    if all(map(valid, fs)) and fs:
        return
    lo = fs[0].header_offset
    hi = fs[-1].header_offset + fs[-1].compress_size + 300
    for attempt in range(5):
        try:
            r = requests.get(
                url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=180, stream=True
            )
            assert r.status_code == 206, r.status_code
            for f in fs:
                i = f.header_offset - lo
                j = i + 30 + sum(struct.unpack_from("<HH", r.content, i + 26))
                b = zlib.decompress(r.content[j : j + f.compress_size], -15)
                assert zlib.crc32(b) == f.CRC
                (p / Path(f.filename).name).write_bytes(b)
            print(group, len(fs), flush=True)
            return
        except Exception as e:
            print(group, e, flush=True)
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))


groups = [
    "Audio features/audiofeatures_Ses",
    "Clinical/clinical_Ses",
    "Metadata/audio_comments.csv",
] + [
    f"Fess/{t}/{s}/"
    for t in [
        "Vowels/E",
        "Sustained Vowels/A1",
        "Sustained Vowels/A2",
        "Sustained Vowels/A3",
        "TDU/Agua",
        "TDU/Brasero",
        "TDU/Dia",
        "TDU/Mesa",
    ]
    for s in (1, 2)
]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch, groups))
