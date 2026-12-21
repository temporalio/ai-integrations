import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync } from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import test from 'ava';
import ts from 'typescript';

// A consumer directory whose node_modules links to this package, so Node and TypeScript resolve
// the package by name through its manifest, as an installed copy resolves.
const root = path.resolve(__dirname, '../..');
const consumer = mkdtempSync(path.join(os.tmpdir(), 'strands-exports-'));
mkdirSync(path.join(consumer, 'node_modules/@temporalio'), { recursive: true });
symlinkSync(root, path.join(consumer, 'node_modules/@temporalio/strands-agents'), 'dir');
const consumerFile = path.join(consumer, 'index.ts');
const lib = (file: string): string => path.join(root, 'lib', file);

test.after.always(() => rmSync(consumer, { recursive: true, force: true }));

for (const [specifier, file] of [
  ['@temporalio/strands-agents', lib('index.js')],
  ['@temporalio/strands-agents/nexus-mcp', lib('nexus-mcp.js')],
  ['@temporalio/strands-agents/lib/plugin', lib('plugin.js')],
  ['@temporalio/strands-agents/lib/plugin.js', lib('plugin.js')],
  ['@temporalio/strands-agents/package.json', path.join(root, 'package.json')],
] as const) {
  test(`require resolves ${specifier}`, (t) => {
    t.is(realpathSync(createRequire(consumerFile).resolve(specifier)), file);
  });
}

for (const moduleResolution of [ts.ModuleResolutionKind.Node10, ts.ModuleResolutionKind.Node16]) {
  for (const [specifier, file] of [
    ['@temporalio/strands-agents', lib('index.d.ts')],
    ['@temporalio/strands-agents/nexus-mcp', lib('nexus-mcp.d.ts')],
    ['@temporalio/strands-agents/lib/plugin', lib('plugin.d.ts')],
    ['@temporalio/strands-agents/lib/plugin.js', lib('plugin.d.ts')],
  ] as const) {
    test(`TypeScript ${ts.ModuleResolutionKind[moduleResolution]} resolves types of ${specifier}`, (t) => {
      const options: ts.CompilerOptions = {
        moduleResolution,
        module: moduleResolution === ts.ModuleResolutionKind.Node16 ? ts.ModuleKind.Node16 : ts.ModuleKind.CommonJS,
      };
      const { resolvedModule } = ts.resolveModuleName(specifier, consumerFile, options, ts.sys);
      t.is(resolvedModule && realpathSync(resolvedModule.resolvedFileName), file);
    });
  }
}
