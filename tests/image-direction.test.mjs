import test from 'node:test';
import assert from 'node:assert/strict';
import { splitImagePrompt, prepareImageRequest, protectImageConstraints, imagePromptHint, abstractArtSpec, finishEnlargedPixels, NATIVE_IMAGE_SIZE, EXPORT_IMAGE_SIZE } from '../image-direction.mjs';

test('the exact original constraints and explicit seed survive normalization and a retry', () => {
  const text = 'A camera on the far left, a blue bottle on the right, not centered';
  const direction = prepareImageRequest(text + ' seed: 42!', () => { throw Error('An explicit seed must not use entropy'); });
  assert.deepEqual(direction,{text,seed:42,request:text+' seed 42'});
  assert.deepEqual(prepareImageRequest(direction.request),direction);
  assert.equal(imagePromptHint(direction.text),text);
  assert.equal(protectImageConstraints(text),true);
  assert.equal(protectImageConstraints('exactly three apples, no text'),true);
  assert.equal(imagePromptHint('A panda sitting on the moon'),'A panda sitting on the moon');
  assert.equal(imagePromptHint('A poster with the word HAL'),'A poster with the word HAL');
  assert.match(imagePromptHint('HAL'),/red central light/);
});
test('random entropy is sampled once and seed bounds include zero',()=>{
  let count=0;
  const first=prepareImageRequest('blue folds',()=>{count++;return 213;});
  const retry=prepareImageRequest(first.request,()=>{count++;return 292;});
  assert.deepEqual(retry,first);assert.equal(count,1);
  assert.deepEqual(splitImagePrompt('hang a framed image of seed 7 on the wall'),{text:'hang a framed image of seed 7 on the wall',seed:null});
  assert.equal(prepareImageRequest('rings seed 0').seed,0);
  assert.throws(()=>prepareImageRequest('rings seed 4294967296'),/4294967295/);
  assert.throws(()=>prepareImageRequest('seed 42'),/Describe an image/);
});
test('procedural studies use distinct palettes/styles and an explicit 1024 budget',()=>{
  assert.deepEqual(abstractArtSpec('blue rings and ivory, no text',42),{seed:42,motif:'orbit',inks:['#719dff','#efe5c9'],width:EXPORT_IMAGE_SIZE,height:EXPORT_IMAGE_SIZE});
  assert.equal(abstractArtSpec('red geometric grid',7).motif,'grid');
  assert.equal(NATIVE_IMAGE_SIZE,512);
});
test('finishing rejects oversized images and preserves alpha/uniform fields',()=>{
  assert.throws(()=>finishEnlargedPixels(new Uint8ClampedArray(9*4),1025,3),/dimensions/);
  const solid=new Uint8ClampedArray(5*5*4).fill(255);
  assert.equal(finishEnlargedPixels(solid,5,5),0);
  const pane=new Uint8ClampedArray(solid);pane[4*12+3]=83;
  assert.equal(finishEnlargedPixels(pane,5,5),0);assert.equal(pane[4*12+3],83);
  const ramp=new Uint8ClampedArray(13*13*4);
  for(let i=0;i<ramp.length;i+=4){const x=(i/4)%13;let l=90+Math.round(80/(1+Math.exp(-(x-6)*2.2)));ramp[i]=ramp[i+1]=ramp[i+2]=l;ramp[i+3]=255;}
  assert.ok(finishEnlargedPixels(ramp,13,13)>0);
  for(let i=0;i<ramp.length;i+=4){assert.equal(ramp[i+3],255);assert.ok(ramp[i]>=90&&ramp[i]<=170);}
});
