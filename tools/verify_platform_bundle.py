#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Check a platform evidence archive without extracting or executing its contents."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import zlib

MAX_JSON = 8 * 1024 * 1024
MAX_MEMBERS = 100000
MAX_BYTES = 2 * 1024 * 1024 * 1024
JSON_FILES = {"manifest.json", "resolved-profile.json", "platform/platform.json", "platform-after/platform.json"}
BINARY_NAMES = {"rvsp_bench", "rvsp_formats_bench", "rvsp_rowpair_bench"}


class BundleError(ValueError):
    pass


def relative_name(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value or "\0" in value:
        raise BundleError("nonportable evidence path")
    parts = PurePosixPath(value).parts
    if not parts or any(p in (".", "..") for p in parts) or PurePosixPath(value).is_absolute() or "/".join(parts) != value:
        raise BundleError("noncanonical evidence path: " + value)
    return value


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise BundleError("duplicate JSON key: " + key)
        result[key] = value
    return result


def read_json(data):
    def invalid(value): raise BundleError("non-finite JSON number: " + value)
    try:
        result = json.loads(data, object_pairs_hook=object_pairs, parse_constant=invalid)
    except (UnicodeError, ValueError) as error:
        raise BundleError("invalid evidence JSON: " + str(error)) from error
    if not isinstance(result, dict): raise BundleError("evidence JSON must be an object")
    return result


def passed_evidence(manifest, documents, files):
    required = {"resolved-profile.json", "platform/platform.json", "platform-after/platform.json",
                "configuration/CMakeCache.txt", "configuration/compile_commands.json"}
    mode = manifest.get("mode")
    if mode not in ("check", "all"): raise BundleError("unknown run mode")
    if mode == "all":
        required.update({"spgemm/raw.csv", "spgemm/summary.csv", "spgemm/metadata.json",
                         "scaling/summary.csv", "formats/raw.csv", "formats/summary.csv", "formats/metadata.json",
                         "rowpair/raw.csv", "rowpair/summary.csv"})
        threads = manifest.get("threads")
        if not isinstance(threads, list) or not threads or threads[0] != 1 or any(type(n) is not int or n < 1 for n in threads):
            raise BundleError("invalid recorded thread grid")
        for n in (threads[:2] if manifest.get("quick") else threads):
            required.update(f"scaling/threads-{n}/{name}" for name in ("raw.csv", "summary.csv", "metadata.json"))
    if required - files: raise BundleError("passed run lacks evidence: " + ", ".join(sorted(required - files)))
    fingerprint = manifest.get("source_tree_sha256")
    if not digest(fingerprint): raise BundleError("invalid source fingerprint")
    revision = manifest.get("source_revision")
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise BundleError("invalid source revision")
    for key in ("platform/platform.json", "platform-after/platform.json"):
        inventory = documents[key]
        if inventory.get("source_tree_sha256") != fingerprint or inventory.get("source_revision") != manifest.get("source_revision"):
            raise BundleError("source provenance differs between manifest and inventories")
    if documents["resolved-profile.json"] != manifest.get("profile"):
        raise BundleError("resolved profile differs from manifest")
    binaries = manifest.get("binary_sha256")
    if not isinstance(binaries, dict) or set(binaries) != BINARY_NAMES or not all(digest(v) for v in binaries.values()):
        raise BundleError("missing or invalid benchmark binary fingerprints")
    commands = manifest.get("commands")
    if not isinstance(commands, list): raise BundleError("missing command records")
    successful = set()
    skipped_records = manifest.get("skipped", [])
    if not isinstance(skipped_records, list): raise BundleError("invalid skipped command records")
    skipped = {x.get("name") for x in skipped_records if isinstance(x, dict) and isinstance(x.get("name"), str)}
    for command in commands:
        if not isinstance(command, dict) or not isinstance(command.get("name"), str): raise BundleError("invalid command record")
        if relative_name(command.get("log")) not in files: raise BundleError("command log absent")
        code = command.get("returncode")
        if type(code) is not int: raise BundleError("invalid command return code")
        if code == 0: successful.add(command["name"])
        elif code != 77 or command["name"] not in skipped: raise BundleError("passed run contains a failed command")
    if {"kernel-catalog", "compiler-version", "configure", "build", "capabilities", "correctness"} - successful:
        raise BundleError("passed run lacks successful build/correctness commands")


def verify_bundle(path, allow_failed=False, max_bytes=MAX_BYTES):
    if type(max_bytes) is not int or max_bytes < 1: raise BundleError("invalid uncompressed size limit")
    hashes, documents, root, total = {}, {}, None, 0
    try:
        with tarfile.open(path, "r:gz") as archive:
            for index, member in enumerate(archive):
                if index >= MAX_MEMBERS: raise BundleError("too many evidence files")
                if not member.isfile(): raise BundleError("evidence archive contains a link or nonregular member")
                name = relative_name(member.name)
                top, slash, relative = name.partition("/")
                if not slash or (root is not None and root != top): raise BundleError("archive must have one enclosing run directory")
                root = top
                if relative in hashes: raise BundleError("duplicate archive member: " + relative)
                if "build" in PurePosixPath(relative).parts: raise BundleError("archive contains excluded build products")
                total += member.size
                if member.size < 0 or total > max_bytes: raise BundleError("evidence exceeds uncompressed size limit")
                if relative in JSON_FILES and member.size > MAX_JSON: raise BundleError("evidence JSON exceeds size limit")
                sha, data, seen = hashlib.sha256(), bytearray(), 0
                with archive.extractfile(member) as source:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk: break
                        sha.update(chunk); seen += len(chunk)
                        if relative in JSON_FILES: data.extend(chunk)
                if seen != member.size: raise BundleError("truncated archive member")
                hashes[relative] = sha.hexdigest()
                if relative in JSON_FILES: documents[relative] = read_json(data)
            # tarfile stops at the first end marker. Consume bounded zero
            # padding too, so gzip verifies its trailer/CRC and a truncated
            # trailer or a hidden second tar stream cannot pass unnoticed.
            padding = 0
            while True:
                tail = archive.fileobj.read(tarfile.RECORDSIZE)
                if not tail: break
                padding += len(tail)
                if padding > tarfile.RECORDSIZE or any(tail): raise BundleError("unexpected data after tar end marker")
    except (OSError, tarfile.TarError, EOFError, zlib.error) as error:
        raise BundleError("cannot read evidence archive: " + str(error)) from error
    manifest = documents.get("manifest.json")
    if not manifest or type(manifest.get("schema")) is not int or manifest["schema"] != 1:
        raise BundleError("missing or unsupported manifest")
    recorded = manifest.get("files")
    if not isinstance(recorded, dict): raise BundleError("missing file checksum table")
    for name, value in recorded.items():
        relative_name(name)
        if not digest(value): raise BundleError("invalid file checksum")
    actual = {k: v for k, v in hashes.items() if k != "manifest.json"}
    if set(recorded) != set(actual): raise BundleError("missing or unlisted evidence files")
    if recorded != actual: raise BundleError("evidence checksum mismatch")
    status = manifest.get("status")
    if status not in ("passed", "failed"): raise BundleError("archive has no completed run status")
    if status == "passed": passed_evidence(manifest, documents, set(actual))
    elif not allow_failed: raise BundleError("archive is intact but run status is failed; use --allow-failed for diagnostic bundles")
    archive_sha = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""): archive_sha.update(chunk)
    return dict(integrity="verified", run_status=status, mode=manifest.get("mode"), quick=manifest.get("quick"),
                files=len(hashes), uncompressed_bytes=total, archive_sha256=archive_sha.hexdigest(),
                source_revision=manifest.get("source_revision"), source_tree_sha256=manifest.get("source_tree_sha256"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--allow-failed", action="store_true", help="check integrity of a diagnostic failure bundle")
    args = parser.parse_args()
    try: report = verify_bundle(args.archive, allow_failed=args.allow_failed)
    except (BundleError, OSError) as error:
        print("verification failed: " + str(error), file=sys.stderr); return 1
    print(json.dumps(report, indent=2)); return 0


if __name__ == "__main__": sys.exit(main())
