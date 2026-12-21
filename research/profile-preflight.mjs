/** Read-only research inventory. This CLI does not load, download or deploy any model. */
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';

const manifest = JSON.parse(readFileSync(new URL('./model-profiles.json', import.meta.url), 'utf8'));
const knownBackends = new Set(['node-cpu', 'browser-webgpu', 'native-llama']);
const validRepo = /^[a-z\d_.-]+\/[a-z\d_.-]+$/i;
const validPath = /^([a-z\d_.-]+\/)*[a-z\d_.-]+$/i;
const safeSegments = path => path.split('/').every(x => x !== '.' && x !== '..');

function validate(profile) {
  if (!validRepo.test(profile.repo) || !safeSegments(profile.repo) ||
      !/^[0-9a-f]{40}$/.test(profile.revision) || !knownBackends.has(profile.backend) ||
      !profile.license || !Array.isArray(profile.features) ||
      !Array.isArray(profile.files) || !profile.files.length) {
    throw new Error('Invalid pinned profile metadata');
  }
  const seen = new Set();
  for (const {path,bytes} of profile.files) {
    if (!validPath.test(path) || !safeSegments(path) || seen.has(path) ||
        !Number.isSafeInteger(bytes) || bytes <= 0) throw new Error('Invalid or duplicate artifact');
    seen.add(path);
  }
}

export function preflight(profileId, {backend, features=[], graphBudget, optIn=false}={}) {
  const profile = manifest.profiles.find(p => p.id === profileId);
  if (!profile) throw new Error(`Unknown profile: ${profileId}`);
  validate(profile);
  const files = profile.files.map(file => ({
    ...file, url:`https://huggingface.co/${profile.repo}/resolve/${profile.revision}/${file.path}`,
  }));
  const graphBytes = files.reduce((bytes,file) => bytes + file.bytes, 0);
  const preconditions = [];
  if (!optIn) preconditions.push('Explicit opt-in is required for manual testing');
  if (backend !== profile.backend) preconditions.push('Expected backend: ' + profile.backend);
  for (const feature of profile.features) {
    if (!features.includes(feature)) preconditions.push('Required declared feature: ' + feature);
  }
  if (!Number.isSafeInteger(graphBudget) || graphBudget < graphBytes) {
    preconditions.push(`Provide a graph byte budget of at least ${graphBytes}; actual download/memory may be higher`);
  }
  return {
    ...profile, files, graphBytes, preconditions,
    metadataPreflightPassed: preconditions.length === 0,
    runtimeVerifiedByThisCommand:false, downloadStarted:false,
    byteScope:manifest.byteScope,
  };
}

export function main(args) {
  const {values} = parseArgs({
    args, options:{profile:{type:'string'}, backend:{type:'string'}, feature:{type:'string',multiple:true},
      'graph-budget':{type:'string'}, 'opt-in':{type:'boolean'}, help:{type:'boolean'}},
  });
  if (values.help) return 'node research/profile-preflight.mjs [--profile ID --backend NAME --feature NAME --graph-budget BYTES --opt-in]';
  if (!values.profile) return JSON.stringify(manifest.profiles.map(p => preflight(p.id)),null,2);
  const budget = values['graph-budget'];
  if (budget !== undefined && !/^\d+$/.test(budget)) throw new Error('Graph budget must be a non-negative byte count');
  return JSON.stringify(preflight(values.profile,{
    backend:values.backend, features:values.feature, graphBudget:budget===undefined?undefined:Number(budget),
    optIn:values['opt-in'],
  }),null,2);
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  try { console.log(main(process.argv.slice(2))); }
  catch (error) { console.error(error.message); process.exitCode=2; }
}
