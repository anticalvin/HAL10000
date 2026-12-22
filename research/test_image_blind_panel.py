import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, PngImagePlugin
from image_blind_panel import SUITE, file_hash, plan, prepare, read, score, validate, write


class BlindImagePanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory()
        cls.folder=Path(cls.temp.name)
        cls.captures=cls.folder/"captures.json"
        cls.manifest=plan()
        cls.manifest["condition"]="offline_fixture"
        baseline,candidate=(cls.manifest["arms"][k] for k in ("baseline","candidate"))
        settings=baseline["settings"]
        settings.update(backend="fixture",device="synthetic grid",precision="RGB",family="fixture",
                        runtime="test",scheduler="test",parent_revision="fixture-1",
                        decoder_sha256="4"*64,tokenizer_sha256="5"*64)
        candidate["settings"]=dict(settings)
        baseline["weights_sha256"]="1"*64
        write(cls.folder/"training.json",{"fixture":True})
        candidate.update(weights_sha256="2"*64,parent_weights_sha256="1"*64,training_receipt="training.json",
                         training_receipt_sha256=file_hash(cls.folder/"training.json"))
        for arm,color in [("baseline",(18,29,51)),("candidate",(62,15,18))]:
            meta=PngImagePlugin.PngInfo()
            meta.add_text("condition","reveals "+arm)
            p=cls.folder/(arm+".png")
            Image.new("RGB",(512,512),color).save(p,pnginfo=meta)
            for record in cls.manifest["captures"]:
                if record["arm"]==arm:
                    record.update(png=p.name,png_sha256=file_hash(p),initial_latent_sha256="7"*64)
        write(cls.captures,cls.manifest)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_frozen_manifest_includes_every_case_and_seed(self):
        p=plan()
        self.assertEqual(p["suite_sha256"],"113b02b4ecbf89aff6625b078c25e7d364e69c686deec5a469542d376fd1d997")
        self.assertEqual(len(p["captures"]),32)
        self.assertEqual(len({row["case"] for row in p["captures"]}),8)
        self.assertEqual({row["seed"] for row in p["captures"]},{1009,4507})

    def test_fixture_cannot_masquerade_as_real_and_conditions_cannot_drift(self):
        with self.assertRaisesRegex(ValueError,"capture kind"):
            validate(self.manifest,self.folder,fixture=False)
        diff=copy.deepcopy(self.manifest)
        diff["arms"]["candidate"]["settings"]["decoder_sha256"]="8"*64
        with self.assertRaisesRegex(ValueError,"settings must match"):
            validate(diff,self.folder,fixture=True)
        diff=copy.deepcopy(self.manifest)
        diff["captures"][0]["initial_latent_sha256"]="8"*64
        with self.assertRaisesRegex(ValueError,"Initial latent changed"):
            validate(diff,self.folder,fixture=True)
        diff=copy.deepcopy(self.manifest)
        diff["captures"].pop()
        with self.assertRaisesRegex(ValueError,"every frozen pair"):
            validate(diff,self.folder,fixture=True)

    def test_weight_receipt_prompt_and_png_integrity(self):
        bad=copy.deepcopy(self.manifest)
        bad["arms"]["candidate"]["training_receipt_sha256"]="a"*64
        with self.assertRaisesRegex(ValueError,"receipt does not match"):
            validate(bad,self.folder,fixture=True)
        bad=copy.deepcopy(self.manifest)
        bad["captures"][2]["input_text"]+=" Extra new description."
        with self.assertRaisesRegex(ValueError,"Effective prompt"):
            validate(bad,self.folder,fixture=True)
        bad=copy.deepcopy(self.manifest)
        bad["captures"][2]["png_sha256"]="b"*64
        with self.assertRaisesRegex(ValueError,"PNG hash changed"):
            validate(bad,self.folder,fixture=True)

    def test_real_review_entry_end_to_end_uses_blind_pixels_and_waits_for_every_score(self):
        panel=self.folder/"share-only"
        key=self.folder/"private-key.json"
        receipt=prepare(self.captures,panel,key,fixture=True,blind_key="fixed non-production nonce")
        self.assertEqual(receipt["pairs"],16)
        hidden=read(key)
        cl=read(panel/"panel.json")
        html=(panel/"board.html").read_text()
        self.assertIn("SYNTHETIC FIXTURE",html)
        self.assertNotIn("candidate",html)
        self.assertNotIn("baseline",html)
        self.assertFalse((panel/"private-key.json").exists())
        self.assertEqual({p["arm_by_side"]["left"] for p in hidden["pairs"].values()},{"baseline","candidate"})
        first=cl["pairs"][0]
        side_arm=hidden["pairs"][first["id"]]["arm_by_side"]["left"]
        with Image.open(panel/"images"/first["images"]["left"]) as blind, Image.open(self.folder/(side_arm+".png")) as source:
            self.assertEqual(blind.tobytes(),source.tobytes())
            self.assertNotIn("condition",blind.info)
        review=read(panel/"ratings-template.json")
        review["reviewer"]="synthetic test assessor"
        path=self.folder/"ratings.json"
        write(path,review)
        with self.assertRaisesRegex(ValueError,"score each listed check"):
            score(path,key)
        for pair,sides in review["pairs"].items():
            for side in ("left","right"):
                arm=hidden["pairs"][pair]["arm_by_side"][side]
                sides[side]={check:"pass" if arm=="candidate" else "fail" for check in sides[side]}
        write(path,review)
        report=score(path,key)
        self.assertEqual(report["pass_delta_by_check"]["all"],48)
        self.assertEqual(report["visual_preference"]["unrated"],16)
        self.assertTrue(report["fixture"])
        self.assertFalse(report["worth_independent_followup"])
        self.assertFalse(report["promotion_approved"])


if __name__=="__main__":
    unittest.main()
