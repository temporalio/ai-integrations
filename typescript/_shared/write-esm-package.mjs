import { readFileSync, writeFileSync } from 'node:fs';

const { imports } = JSON.parse(readFileSync('package.json', 'utf8'));
const esmPackage = { type: 'module' };
if (imports) {
  esmPackage.imports = Object.fromEntries(
    Object.entries(imports).map(([specifier, target]) => [specifier, target.replace(/^\.\/lib\//, './')])
  );
}
writeFileSync('esm/package.json', JSON.stringify(esmPackage) + '\n');
