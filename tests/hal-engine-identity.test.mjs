import assert from 'node:assert/strict';
import {test} from 'node:test';
import {engineIdentityIntent,engineIdentityReceipt} from '../hal-engine-identity.mjs';

const core='HuggingFaceTB/SmolLM2-135M-Instruct';
const cortex='HuggingFaceTB/SmolLM2-360M-Instruct';
const vector='onnx-community/Qwen2.5-Coder-0.5B-Instruct';
const gemma='onnx-community/gemma-3-270m-it-ONNX';

test('only direct self-identification and provenance questions take the identity route',()=>{
 for(const q of ['What model are you?', 'Hey HAL, what’s your checkpoint ID?', 'Which base model is running this chat?', 'Which model am I talking to?', 'Could you tell me what model you’re running?', 'Were you trained by HAL?', 'Are you a HAL derivative?', 'Who trained you?'])
  assert.equal(engineIdentityIntent(q),'current',q);
 for(const q of ['Write a scene called Who are you?', 'What model should I choose?', 'Who are you helping?', 'What model is this car?', 'What image model does HAL use?', 'Who is HAL 9000?', 'What are you doing?', 'What model are you using for image generation?'])
  assert.equal(engineIdentityIntent(q),null,q);
 assert.equal(engineIdentityIntent('What model wrote your previous reply?'),'previous');
 assert.equal(engineIdentityIntent('Which checkpoint did you use for the last answer?'),'previous');
});

test('selected, loading, and loaded checkpoints are reported separately',()=>{
 const cold=engineIdentityReceipt({selected:vector});
 assert.match(cold,/Selected: HAL Vector · onnx-community\/Qwen2\.5-Coder-0\.5B-Instruct \(Qwen, converted by ONNX Community\)/);
 assert.match(cold,/No language model is loaded/);
 assert.doesNotMatch(cold,/Loaded checkpoint:/);
 const loading=engineIdentityReceipt({selected:gemma,state:'loading'});
 assert.match(loading,/Google Gemma, converted by ONNX Community/);
 assert.match(loading,/loading\. No loaded checkpoint is confirmed/);
 const loaded=engineIdentityReceipt({selected:vector,state:'ready',confirmed:vector});
 assert.match(loaded,/Loaded checkpoint: onnx-community\/Qwen2\.5-Coder-0\.5B-Instruct/);
 assert.match(loaded,/The loaded checkpoint uses upstream weights, not a HAL-trained checkpoint/);
});

test('FUSING does not masquerade as a checkpoint or guess about a prior reply',()=>{
 const receipt=engineIdentityReceipt({selected:'hal-fusing',state:'ready',confirmed:cortex,previous:true});
 assert.match(receipt,/Selected profile: HAL FUSING\. Default checkpoint: HuggingFaceTB\/SmolLM2-135M-Instruct/);
 assert.match(receipt,/Loaded checkpoint: HuggingFaceTB\/SmolLM2-360M-Instruct/);
 assert.match(receipt,/does not record it per message/);
 const mobile=engineIdentityReceipt({selected:'hal-fusing',state:'ready',confirmed:core,mobile:true});
 assert.doesNotMatch(mobile,/360M/);
});

test('missing or unrecognized runtime evidence is never turned into a training claim',()=>{
 const unknown=engineIdentityReceipt({selected:'unknown',state:'ready',confirmed:'invented/checkpoint'});
 assert.match(unknown,/loaded checkpoint is unconfirmed/);
 assert.match(unknown,/training origin is unconfirmed/);
 assert.doesNotMatch(unknown,/invented\/checkpoint|uses upstream weights|Loaded checkpoint:/);
 const unconfirmed=engineIdentityReceipt({selected:core,state:'ready'});
 assert.match(unconfirmed,/The selected checkpoint uses upstream/);
 assert.match(unconfirmed,/loaded checkpoint is unconfirmed/);
 assert.doesNotMatch(unconfirmed,/Loaded checkpoint:/);
});
