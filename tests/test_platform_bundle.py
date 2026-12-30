# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verify_platform_bundle import BundleError, verify_bundle


class PlatformBundle(unittest.TestCase):
    def fixture(self):
        inventory = dict(source_revision="a" * 40, source_tree_sha256="b" * 64)
        profile = dict(schema=1, id="test")
        payload = {"resolved-profile.json": json.dumps(profile).encode(),
                   "platform/platform.json": json.dumps(inventory).encode(),
                   "platform-after/platform.json": json.dumps(inventory).encode(),
                   "configuration/CMakeCache.txt": b"cache", "configuration/compile_commands.json": b"[]",
                   "nested/manifest.json": b"nested evidence is checksummed too"}
        commands = []
        for name in ("kernel-catalog", "compiler-version", "configure", "build", "capabilities", "correctness"):
            log = "logs/" + name + ".txt"; payload[log] = b"passed\n"
            commands.append(dict(name=name, returncode=0, log=log))
        manifest = dict(schema=1, status="passed", mode="check", quick=False, profile=profile, commands=commands, skipped=[],
                        binary_sha256={name: "c" * 64 for name in ("rvsp_bench", "rvsp_formats_bench", "rvsp_rowpair_bench")}, **inventory)
        manifest["files"] = {name: hashlib.sha256(value).hexdigest() for name, value in payload.items()}
        return payload, manifest

    def bundle(self, path, payload, manifest, extra=None):
        with tarfile.open(path, "w:gz") as archive:
            for name, data in dict(payload, **{"manifest.json": json.dumps(manifest).encode()}).items():
                member = tarfile.TarInfo("run/" + name); member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
            if extra is not None: archive.addfile(extra, io.BytesIO(b""))

    def test_valid_bundle_and_diagnostic_failure(self):
        payload, manifest = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.tar.gz"; self.bundle(path, payload, manifest)
            report = verify_bundle(path)
            self.assertEqual(report["integrity"], "verified")
            self.assertEqual(report["archive_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            manifest["status"] = "failed"; manifest["error"] = "compiler unavailable"
            self.bundle(path, payload, manifest)
            with self.assertRaises(BundleError): verify_bundle(path)
            self.assertEqual(verify_bundle(path, allow_failed=True)["run_status"], "failed")
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["result.tar.gz"])

    def test_modified_missing_unlisted_and_duplicate_files(self):
        payload, manifest = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.tar.gz"
            for update in (dict(payload, **{"logs/correctness.txt": b"changed"}),
                           {k: v for k, v in payload.items() if k != "logs/build.txt"},
                           dict(payload, **{"unlisted.txt": b"extra"})):
                self.bundle(path, update, manifest)
                with self.assertRaises(BundleError): verify_bundle(path)
            duplicate = tarfile.TarInfo("run/logs/build.txt")
            self.bundle(path, payload, manifest, duplicate)
            with self.assertRaises(BundleError): verify_bundle(path)

    def test_nonportable_members_links_and_build_products(self):
        payload, manifest = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.tar.gz"
            for name in ("/outside", "run/../outside", "run//file", "run/./file", "C:/file", "run/a\\b", "other/file", "run/build/binary"):
                self.bundle(path, payload, manifest, tarfile.TarInfo(name))
                with self.assertRaises(BundleError): verify_bundle(path)
            for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.DIRTYPE):
                member = tarfile.TarInfo("run/link"); member.type = kind; member.linkname = "../../outside"
                self.bundle(path, payload, manifest, member)
                with self.assertRaises(BundleError): verify_bundle(path)

    def test_passed_claim_requires_consistent_provenance_and_correctness(self):
        payload, manifest = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.tar.gz"
            for mutation in (lambda m: m.update(source_tree_sha256="d" * 64),
                             lambda m: m.update(profile={"id": "different"}),
                             lambda m: m["commands"][-1].update(returncode=1),
                             lambda m: m.update(commands=m["commands"][:-1]),
                             lambda m: m.update(mode="all", threads=[1])):
                candidate = copy.deepcopy(manifest); mutation(candidate)
                self.bundle(path, payload, candidate)
                with self.assertRaises(BundleError): verify_bundle(path)

    def test_size_limit_truncation_and_duplicate_json_keys(self):
        payload, manifest = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.tar.gz"; self.bundle(path, payload, manifest)
            with self.assertRaises(BundleError): verify_bundle(path, max_bytes=1)
            original = path.read_bytes(); path.write_bytes(original[:len(original) // 2])
            with self.assertRaises(BundleError): verify_bundle(path)
            path.write_bytes(original[:-8])
            with self.assertRaises(BundleError): verify_bundle(path)
            payload["resolved-profile.json"] = b'{"id":"test","id":"changed"}'
            manifest["files"]["resolved-profile.json"] = hashlib.sha256(payload["resolved-profile.json"]).hexdigest()
            self.bundle(path, payload, manifest)
            with self.assertRaises(BundleError): verify_bundle(path)


if __name__ == "__main__": unittest.main()
