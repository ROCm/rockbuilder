"""Verify split wheel contents and normalize RECORDs from older kpack revisions."""
import base64
import csv
import hashlib
import io
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile


def verify_split_record(wheel):
    with ZipFile(wheel) as archive:
        members = {entry.filename for entry in archive.infolist() if not entry.is_dir()}
        (record,) = [name for name in members if name.endswith(".dist-info/RECORD")]
        rows = list(csv.reader(io.StringIO(archive.read(record).decode("utf-8"))))
        seen = set()
        rewrite = False
        for row in rows:
            name, checksum, size = row
            if name in seen or name not in members:
                raise ValueError(f"{wheel.name}: invalid RECORD entry {name}")
            seen.add(name)
            if name == record:
                if checksum or size:
                    raise ValueError(f"{wheel.name}: RECORD cannot hash itself")
                continue
            if archive.getinfo(name).file_size != int(size):
                raise ValueError(f"{wheel.name}: incorrect RECORD size for {name}")
            algorithm, encoded = checksum.split("=", 1)
            if algorithm not in ("sha256", "sha384", "sha512"):
                raise ValueError(f"{wheel.name}: unsupported RECORD digest {algorithm}")
            digest = hashlib.new(algorithm)
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            standard = base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")
            if encoded != standard:
                if encoded != digest.hexdigest():
                    raise ValueError(f"{wheel.name}: invalid RECORD checksum for {name}")
                # Some TheRock revisions emit a hexadecimal digest instead of urlsafe base64.
                row[1] = algorithm + "=" + standard
                rewrite = True
        if seen - {record} != members - {record}:
            raise ValueError(f"{wheel.name}: RECORD does not cover the complete archive")
        if record not in seen:
            rows.append([record, "", ""])
            rewrite = True
    if rewrite:
        contents = io.StringIO()
        csv.writer(contents, lineterminator="\n").writerows(rows)
        with tempfile.TemporaryDirectory(dir=wheel.parent) as directory:
            fixed = Path(directory) / wheel.name
            with ZipFile(wheel) as archive, ZipFile(fixed, "w", allowZip64=True) as output:
                for entry in archive.infolist():
                    if entry.filename == record:
                        output.writestr(entry, contents.getvalue().encode("utf-8"))
                    else:
                        with archive.open(entry) as src, output.open(entry, "w") as dest:
                            shutil.copyfileobj(src, dest, length=1024 * 1024)
            fixed.replace(wheel)
