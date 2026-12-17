// Install the tarball in a clean consumer with no access to plugin dev dependencies.
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const pkg = JSON.parse(readFileSync('package.json', 'utf8'));
const tarballs = readdirSync('dist').filter((name) => name.endsWith('.tgz'));
if (tarballs.length !== 1) throw new Error('Expected exactly one npm tarball in dist');
const tarball = resolve('dist', tarballs[0]);
const workflowSmoke = resolve('tests/smoke');
const hasWorkflowSmoke = existsSync(workflowSmoke);
const registryVersion = process.env.NPM_REGISTRY_VERSION;
const dependencies = [registryVersion ? `${pkg.name}@${registryVersion}` : tarball, 'typescript@5.9.3'];
for (const [dependency, { optional }] of Object.entries(pkg.peerDependenciesMeta ?? {})) {
  if (optional) dependencies.push(`${dependency}@${pkg.peerDependencies[dependency]}`);
}
if (hasWorkflowSmoke) {
  for (const dependency of ['@temporalio/worker', '@temporalio/testing']) {
    dependencies.push(`${dependency}@${pkg.dependencies[dependency] ?? pkg.devDependencies[dependency]}`);
  }
}
const consumer = mkdtempSync(join(tmpdir(), 'temporal-plugin-smoke-'));
try {
  writeFileSync(join(consumer, 'package.json'), JSON.stringify({ name: 'consumer', private: true }));
  execFileSync('npm', ['install', '--ignore-scripts', '--no-audit', '--no-fund', ...dependencies], {
    cwd: consumer,
    stdio: 'inherit',
    shell: process.platform === 'win32',
  });
  const installed = JSON.parse(readFileSync(join(consumer, 'node_modules', pkg.name, 'package.json'), 'utf8'));
  if (installed.version !== (registryVersion || pkg.version)) throw new Error('Installed version differs from release');
  const entries = Object.entries(installed.exports)
    .filter(([, entry]) => entry.import && entry.require)
    .map(([subpath, entry]) => ({
      specifier: subpath === '.' ? pkg.name : `${pkg.name}/${subpath.slice(2)}`,
      ...entry,
    }));
  if (entries.length === 0) throw new Error(`${pkg.name} has no dual-format exports`);
  const imports = entries.map(({ specifier }, index) => `import * as entry${index} from ${JSON.stringify(specifier)};`);
  const exportNames = entries.map((_, index) => `entry${index}`);
  const serializedEntries = JSON.stringify(entries);
  writeFileSync(join(consumer, 'check.mjs'), `
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
${imports.join('\n')}
const require = createRequire(import.meta.url);
const entries = ${serializedEntries};
[ ${exportNames.join(', ')} ].forEach((entry, index) => {
  const resolved = entries[index];
  assert.equal(fileURLToPath(import.meta.resolve(resolved.specifier)),
    resolve('node_modules', ${JSON.stringify(pkg.name)}, resolved.import.default));
  assert.equal(require.resolve(resolved.specifier),
    resolve('node_modules', ${JSON.stringify(pkg.name)}, resolved.require.default));
  const { default: integration, ...named } = entry;
  const commonJs = require(resolved.specifier);
  assert.equal(Object.getPrototypeOf(integration), Object.getPrototypeOf(commonJs));
  assert.deepEqual(Object.keys(named).sort(), Object.keys(commonJs).sort());
  assert.deepEqual(Object.keys(integration).sort(), Object.keys(named).sort());
  for (const [name, value] of Object.entries(named)) assert.equal(integration[name], value);
});
`);
  execFileSync(process.execPath, ['check.mjs'], { cwd: consumer, stdio: 'inherit' });

  const smokeDir = join(consumer, 'smoke');
  const smokeTypes = [];
  if (hasWorkflowSmoke) {
    cpSync(workflowSmoke, smokeDir, { recursive: true });
    for (const file of readdirSync(smokeDir)) {
      if (/\.[cm]ts$/.test(file)) smokeTypes.push(join(smokeDir, file));
    }
  }
  const typeImports = `${imports.join('\n')}\nexport { ${exportNames.join(', ')} };\n`;
  const defaultChecks = entries.map(({ specifier }, index) => [
    `import defaultEntry${index} from ${JSON.stringify(specifier)};`,
    `export const defaultExports${index}: Omit<typeof entry${index}, 'default'> = defaultEntry${index};`,
  ].join('\n'));
  writeFileSync(join(consumer, 'check.cts'), typeImports);
  writeFileSync(join(consumer, 'check.mts'), `${typeImports}${defaultChecks.join('\n')}\n`);
  execFileSync(process.execPath, [
    'node_modules/typescript/bin/tsc', '--noEmit', '--strict', '--skipLibCheck', '--module', 'NodeNext',
    'check.mts', 'check.cts', ...smokeTypes,
  ], { cwd: consumer, stdio: 'inherit' });
  console.log(`OK: clean consumer resolves JavaScript and declarations for both formats of ${pkg.name}`);
  if (hasWorkflowSmoke) {
    cpSync(new URL('./workflow-smoke.mjs', import.meta.url), join(consumer, 'smoke', 'run.mjs'));
    execFileSync(process.execPath, ['smoke/run.mjs', pkg.name, installed.version], {
      cwd: consumer,
      stdio: 'inherit',
    });
    console.log(`OK: clean consumer bundles and runs ${pkg.name} workflows`);
  }
} finally {
  rmSync(consumer, { recursive: true, force: true });
}
