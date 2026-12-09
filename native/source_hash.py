"""Print the kernel sources' hash (bindcraft.af.native.source_hash): the GitHub release a prebuilt library is fetched
from (native-<hash>) and the marker it is checked against. Pure stdlib, so install.sh and CI run it before anything is
installed:  python3 native/source_hash.py"""
import hashlib, os, sys
d = os.path.dirname(os.path.abspath(__file__))
h = hashlib.sha256()
for f in sorted(os.listdir(d)):
    if f.endswith(('.cu', '.cuh', '.h')):
        h.update(f.encode() + b'\0')
        h.update(open(os.path.join(d, f), 'rb').read())
        h.update(b'\0')
print(h.hexdigest()[:16])
