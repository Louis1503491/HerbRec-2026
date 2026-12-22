"""Read the official local class archive and rebuild text counts for the experiment."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
FILES = {
    'mesh.txt': ('https://raw.githubusercontent.com/yao8839836/PTM/79620fc8dd270ccf72c3c3ca26695523b7ddc5a7/data/symptom_herb_tcm_mesh.txt',
                 '1441973730a9288bcd42e09a0fdf7ee5e485cb433901134e664aa60cc71f741c'),
    'herb.txt': ('https://raw.githubusercontent.com/ShyButHandsome/TCM-HerbDB/45f46fa64491ba1cb491177d0c449940584797b3/data/processed/herb.txt',
                 '1f138de16c7defc37e550a998bf0ad18ad7cea544b04454ff77781f06cd6e929')
}

def prepare(archive):
    (ROOT/'data').mkdir(exist_ok=True)
    files = ['data/items.csv','data/symptoms.csv','data/train_interactions.csv','data/user_features.csv',
             'data/test.csv','metrics.py','features/symptom_bge.npz']
    with zipfile.ZipFile(archive) as z:
        for path in files:
            data=z.read('Herb_Recommendation_2026/'+path)
            out=ROOT/path.removeprefix('features/')
            if out.exists() and data != out.read_bytes():
                raise FileExistsError(f'Existing file differs from course package: {out}')
            out.write_bytes(data)
    for name, (url,expected) in FILES.items():
        file=ROOT/name
        if file.exists():
            raw=file.read_bytes()
        else:
            with urllib.request.urlopen(url,timeout=60) as response:
                raw=response.read()
        if hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError(f'Check file version or line endings: {file}')
        if not file.exists():
            file.write_bytes(raw)
    subprocess.run([sys.executable,str(ROOT/'prepare_text_features.py')],check=True,cwd=ROOT)

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    prepare(parser.parse_args().archive)

