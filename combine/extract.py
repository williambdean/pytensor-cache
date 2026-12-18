"""Validate and extract a PyTensor cache slice tarball.

Slice tarballs arrive from same-run artifacts, but the published cache
is executable content for later runs, so extraction is explicit instead
of delegated to system tar defaults (security audit 2026-12-17, M1/L1):
every member must be a relative path inside the cache directory and a
regular file or directory; absolute paths, '..' components, links
(symlink or hardlink), and special files (devices, fifos) are rejected
before anything is written. Extraction additionally runs tarfile's
'data' filter, which enforces the same rules independently of this
validation. Behavior for legit slices is unchanged: save archives only
regular files under the cache directory, stored relative to it.

Usage:
    extract.py <tarball> <dest>    extract the slice into dest
    extract.py --hash <tarball>    print the first line of the slice's
                                   toolchain-hash.txt, empty if absent
"""

import posixpath
import sys
import tarfile


def validated_members(tf):
    """Yield the slice members that pass the allowlist checks."""
    for member in tf.getmembers():
        if member.issym() or member.islnk():
            raise SystemExit("slice member is a link; refusing: " + member.name)
        if not (member.isfile() or member.isdir()):
            raise SystemExit(
                "slice member is not a regular file or dir; refusing: "
                + member.name
            )
        path = posixpath.normpath(member.name)
        if path in (".", ""):
            continue
        if path.startswith("/") or path.startswith("../"):
            raise SystemExit(
                "slice member escapes the cache dir; refusing: " + member.name
            )
        yield member


def read_hash(tf):
    for member in validated_members(tf):
        if posixpath.normpath(member.name) == "toolchain-hash.txt":
            with tf.extractfile(member) as fh:
                return fh.readline().decode().strip()
    return ""


def main(argv):
    if len(argv) == 3 and argv[1] == "--hash":
        with tarfile.open(argv[2], "r:gz") as tf:
            print(read_hash(tf))
        return
    if len(argv) != 3:
        sys.exit("usage: extract.py [--hash] <tarball> [<dest>]")
    if not hasattr(tarfile, "data_filter"):
        sys.exit("python tarfile lacks the 'data' extraction filter")
    with tarfile.open(argv[1], "r:gz") as tf:
        members = list(validated_members(tf))
        tf.extractall(argv[2], members=members, filter="data")


if __name__ == "__main__":
    main(sys.argv)
