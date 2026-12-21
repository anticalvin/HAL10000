import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import nanodiffuser_evidence as ev


class Evidence(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        im = Image.new('RGB',(512,512),'#202020')
        im.save(self.root/'before.png')
        im.paste('#e1e1e1',(255,0,512,512))
        im.save(self.root/'after.png')
        self.common = {
            'revision':ev.REVISION,'seed':42,'steps':1,'cfg':0,'backend':'fixture',
            'stage':'native_512','device':'test target','runtime':'test renderer',
            'input_text':'A red cup left of a blue bottle.','postprocess':'none',
            'cache_state':'warm','model_weight_bytes':400453031,'latency_ms':19,
        }
        self.data = {'case':'composition','seed':42,'axis':'postprocess',
                     'baseline':{**self.common,'png':'before.png'},
                     'candidate':{**self.common,'png':'after.png','postprocess':'test change'}}

    def pair(self, **kw):
        p = self.root/'runs.json'
        p.write_text(json.dumps(self.data))
        return ev.pair(p,**kw)

    def test_native_pair_reports_actual_image_pixels_and_no_inference(self):
        report = self.pair(fixture=True)
        self.assertTrue(report['fixture'])
        self.assertTrue(report['predeclared_seed'])
        self.assertFalse(report['pixels']['identical'])
        self.assertAlmostEqual(report['pixels']['changed_fraction'],257/512,places=5)
        self.assertGreater(report['candidate']['png']['luma_standard_deviation'],90)
        self.assertIn('Not reviewed',report['review']['status'])

    def test_refuses_upscales_mismatched_seeds_and_fixture_claims(self):
        with self.assertRaisesRegex(ValueError,'fixtures require --fixture'):
            self.pair()
        self.data['candidate']['seed'] = 137
        with self.assertRaisesRegex(ValueError,'paired seed'):
            self.pair(fixture=True)
        self.data['candidate']['seed'] = 42
        Image.new('RGB',(1024,1024)).save(self.root/'after.png')
        with self.assertRaisesRegex(ValueError,'native 512'):
            self.pair(fixture=True)

    def test_rejects_uncontrolled_axes_or_unlabeled_memory_metrics(self):
        self.data['candidate']['cache_state'] = 'cold'
        with self.assertRaisesRegex(ValueError,'cache state'):
            self.pair(fixture=True)
        self.data['candidate']['cache_state'] = 'warm'
        self.data['candidate']['peak_memory_mib'] = 1500
        with self.assertRaisesRegex(ValueError,'measurement method'):
            self.pair(fixture=True)
        self.data['candidate']['memory_method'] = 'peak resident actual process'
        self.data['candidate']['input_text'] = 'different subject'
        with self.assertRaisesRegex(ValueError,'identical input text'):
            self.pair(fixture=True)

    def test_human_score_counts_positions_and_detail_separately(self):
        side = {'subject_count':'pass','relative_position':'fail','requested_traits':'unclear','details':1}
        self.data['review'] = {'baseline':side,'candidate':{**side,'relative_position':'pass','details':2}}
        report = self.pair(fixture=True)
        self.assertEqual(report['review']['baseline']['relative_position'],'fail')
        self.assertEqual(report['review']['candidate']['relative_position'],'pass')
        self.assertIn('not an automatic',report['review']['status'])

    def test_pinned_manifest_contract_rejects_scheduler_drift(self):
        manifest = self.root/'manifest.json'
        payload = {'format':'sdxs-webgpu-v1','modelId':'IDKiro/sdxs-512-dreamshaper',
            'width':512,'height':512,'latentShape':[1,4,64,64],'maxPromptTokens':77,
            'models':{'textEncoder':'text_encoder_q4.onnx','unet':'unet_mixed_q4q8.onnx','decoder':'vae_decoder_fp16.onnx'},
            'scheduler':{'timestep':999.0,'initNoiseSigma':1.0,'modelInputScale':1.0,
                         'sampleCoefficient':14.642590522766113,'outputCoefficient':-14.579278945922852}}
        html = Path(__file__).resolve().parent.parent/'index.html'
        manifest.write_text(json.dumps(payload))
        self.assertTrue(all(ev.audit_contract(html,manifest)['checks'].values()))
        payload['scheduler']['sampleCoefficient'] = 13.1
        manifest.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError,'exported_deis'):
            ev.audit_contract(html,manifest)

if __name__=='__main__':
    unittest.main()
