import contextlib
import io
import json
import random
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sdxs_image_fit as fit
import sdxs_image_pilot as pilot


class OfflinePilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name) / "fixture"
        cls.rows = pilot.prepare(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_real_pngs_disjoint_and_offline(self):
        with patch("socket.socket", side_effect=AssertionError("offline work used a socket")), \
             patch.object(fit, "require_deps", side_effect=AssertionError("offline work touched ML dependencies")):
            run = pilot.dry_run(self.data)
        self.assertEqual((run["train"],run["heldout"],run["comparison_pairs"]),(16,4,8))
        self.assertEqual((run["model_bytes_read"],run["downloads"]),(0,0))
        self.assertEqual(run["status"],"offline-pilot-validated-not-trained")
        for row in self.rows:
            png = (self.data/row["path"]).read_bytes()
            self.assertEqual(struct.unpack(">II",png[16:24]),(512,512))
            self.assertEqual(row["sha256"],pilot.digest(png))
        self.assertEqual(len({r["caption"] for r in self.rows}),20)

    def test_changed_image_or_rights_does_not_inherit_validation(self):
        path = self.data/self.rows[0]["path"]
        old = path.read_bytes()
        try:
            path.write_bytes(old[:-1]+bytes((old[-1]^1,)))
            with self.assertRaisesRegex(ValueError,"Altered fixture"):
                pilot.validate_dataset(self.data)
        finally:
            path.write_bytes(old)
        manifest = self.data/"dataset.json"
        previous = manifest.read_bytes()
        try:
            doc = json.loads(previous)
            doc["rights"]["origin"] = "Different external images"
            pilot.write_json(manifest,doc)
            with self.assertRaisesRegex(ValueError,"rights and split cannot be inherited"):
                pilot.validate_dataset(self.data)
        finally:
            manifest.write_bytes(previous)

    def test_browser_start_noise_and_epsilon_target(self):
        # Independently computed with the release's JS Math.imul / Float32Array path.
        expected = {42:"1fdaab06d94e1c3485cb6d017e8115f01524507ead86c97f29a66b8d04be8bfc",
                    137:"9b018bd7a93d12c4401d3b99715985989b726fe1fdc22f7e0d7536adbda87c2b"}
        for seed, sha in expected.items():
            noise = pilot.portable_noise(seed)
            self.assertEqual(len(noise),4*4*64*64)
            self.assertEqual(pilot.digest(noise),sha)
        starts = {42: 'a0619c50ae40ef4c98681ef70da73c411e0b13417e7dfc39d63543da140e9f05', 137: 'fd4506a2a857905d0cde02bf23ca77e4b589a45e9e774596b770ebf6c006c35f'}
        for seed, sha in starts.items():
            self.assertEqual(pilot.digest(pilot.portable_start_latent(seed)),sha)
        noisy, scaled, reconstructed = pilot.euler_scalars(.5,-.25)
        self.assertAlmostEqual(noisy, .5-.25*pilot.SIGMA)
        self.assertAlmostEqual(scaled,noisy/(1+pilot.SIGMA**2)**.5)
        self.assertAlmostEqual(reconstructed,.5)
        self.assertEqual(pilot.LATENT,(1,4,64,64))
        self.assertEqual(pilot.CONDITION,(1,77,768))

    def test_blind_assignment_contains_no_arm_in_review_names(self):
        public, private = pilot.blind_pairs(self.rows,random.Random(19))
        self.assertEqual(set(private.values()),{"A","B"})
        self.assertEqual(len(public),8)
        for row in public:
            self.assertEqual(set(row),{"id","prompt","seed","left","right","noise_f32le_sha256","initial_latent_sha256"})
            self.assertIn(row["id"],private)
            self.assertTrue(row["id"].startswith("hal-geometry-"))
            self.assertTrue(row["left"].endswith("/A.png"))
            self.assertTrue(row["right"].endswith("/B.png"))
            self.assertNotIn("train",row["prompt"])

    def test_fit_requires_both_flags_and_checks_dependencies_before_any_lock(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), \
             patch.object(fit,"run",side_effect=AssertionError("fit executed without both approvals")):
            for flag in ("--execute","--rights-reviewed"):
                with self.assertRaises(SystemExit) as err:
                    pilot.main(["fit","unused","unused","unused",flag])
                self.assertEqual(err.exception.code,2)
        self.assertIn("Fit disabled",stderr.getvalue())
        check_dependencies = fit.require_deps
        with patch.object(fit,"require_deps",side_effect=lambda: check_dependencies(lambda _: None)), \
             patch.object(fit,"read_lock",side_effect=AssertionError("missing dependencies opened the lock")):
            with self.assertRaisesRegex(ValueError,"missing torch"):
                fit.run(self.data,Path("does-not-exist"),self.data/"not-created",1,execute=True,rights_reviewed=True)
        self.assertFalse((self.data/"not-created").exists())

    def test_bad_snapshot_rejected_before_any_model_read(self):
        row={"path":"/", "repo":pilot.BASE[0],"revision":"0"*40,"files":{}}
        with patch.object(fit,"sha_file",side_effect=AssertionError("invalid snapshot was opened")):
            with self.assertRaisesRegex(ValueError,"Expected local checkpoint"):
                fit.locked_path(row,pilot.BASE,fit.BASE_FILES)
            row["revision"]=pilot.BASE[1]
            with self.assertRaisesRegex(ValueError,"Lock must enumerate"):
                fit.locked_path(row,pilot.BASE,fit.BASE_FILES)


if __name__ == "__main__":
    unittest.main()
