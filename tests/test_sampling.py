import json
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from evalium import sampling


class SamplingTests(unittest.TestCase):
    def test_quotas_replay_independently_of_database_and_quota_order(self):
        rows = [{"repo": repo, "instance_id": repo + str(n)} for repo in ("one", "two") for n in range(8)]
        exclusions = {"one3", "two5"}
        first = sampling.select_cohort(rows, {"one": 2, "two": 3}, "cohort #1", exclusions)
        second = sampling.select_cohort(reversed(rows), {"two": 3, "one": 2}, "cohort #1", exclusions)
        self.assertEqual(first, second)
        self.assertEqual(first["strata"]["one"]["eligible"], 7)
        self.assertEqual(len(first["strata"]["one"]["selected"]), 2)
        self.assertEqual(len(first["strata"]["two"]["selected"]), 3)
        self.assertEqual(len(set(first["instances"]) - exclusions), 5)
        other = sampling.select_cohort(rows, {"one": 2, "two": 3}, "other cohort", exclusions)
        self.assertNotEqual(other["instances"], first["instances"])

    def test_invalid_quota_is_rejected(self):
        for specs in (["one=-1"], ["one=0"], ["one=x"], ["one=1", "one=1"]):
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                sampling.quotas_by_repo(specs)

    def test_infeasible_or_unknown_exclusions_are_not_silently_replaced(self):
        rows = [{"repo": "repo", "instance_id": "id"}]
        with self.assertRaisesRegex(ValueError, "requested 1, eligible 0"):
            sampling.select_cohort(rows, {"repo": 1}, "s", {"id"})
        with self.assertRaisesRegex(ValueError, "Unknown Verified exclusions"):
            sampling.select_cohort(rows, {"repo": 1}, "s", {"typo"})

    def test_manifest_excludes_prior_assignments_and_reads_only_identifier_columns(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("Install the verified extra to read a parquet fixture")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "fixture.parquet"
            old = root / "prior.toml"
            output = root / "selection.json"
            old.write_text('instances = ["seen"]')
            with files("evalium.generation.prompts").joinpath("bug_patterns.toml").open("rb") as stream:
                pattern_ids = {row["source"] for row in tomllib.load(stream)["patterns"]}
            ids = {"seen", "new", "manual"} | pattern_ids | set(sampling.available_cases())
            rows = [{"repo": "test/repo", "instance_id": instance, "test_patch": "HIDDEN"} for instance in ids]
            pq.write_table(pa.Table.from_pylist(rows), data)
            with patch.object(sampling, "fetch", return_value=data) as fetch, patch.object(pq, "read_table", wraps=pq.read_table) as read:
                result = sampling.sample_verified(root, output, ["test/repo=1"], "seed", [old], ["manual"])
                fetch.assert_called_once_with(root, "verified.parquet", sampling.DATASET_URL, sampling.VERIFIED_PARQUET_SHA256)
                read.assert_called_once_with(data, columns=["instance_id", "repo"])
                self.assertEqual(json.loads(output.read_bytes()), result)
                self.assertEqual(result["instances"], ["new"])
                before = output.read_bytes()
                with self.assertRaises(FileExistsError):
                    sampling.sample_verified(root, output, ["test/repo=1"], "different seed", [old], ["manual"])
                self.assertEqual(output.read_bytes(), before)
            self.assertEqual(sampling.prior_instances(output)["instances"], ["new"])
