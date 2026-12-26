"""Re-download gdpr.json from GitHub and check it against the pinned SHA-256 (a copy is already in data/)."""
import hashlib
import os
import urllib.request

URL = "https://raw.githubusercontent.com/coolharsh55/GDPRtEXT/master/gdpr.json"
SHA256 = "30e8499b023ed5e098ce88d5a098102fbd213fb8a66fd72899856eac37882458"
dest = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "gdpr.json")
blob = urllib.request.urlopen(URL, timeout=60).read()
got = hashlib.sha256(blob).hexdigest()
print("downloaded", len(blob), "bytes, sha256", got)
if got != SHA256:
    raise SystemExit("checksum mismatch: the upstream file has changed")
open(dest, "wb").write(blob)
print("matches pinned checksum; written to", dest)
