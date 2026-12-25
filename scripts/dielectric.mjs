// Browser: pass the text of src/shading/materials/dielectric.blood to dielectricWGSL.
// Packaged clients: bun scripts/dielectric.mjs > dielectric.wgsl
// Verify the shipped layer: bun scripts/dielectric.mjs --check dielectric.wgsl
export function dielectricWGSL(blood) {
  // Scene3D uses the same single literal. Escapes or interpolation would
  // make the bytes seen by the Blood compiler differ from the embedded file.
  const parts = blood.split('"');
  if (parts.length !== 3 || !parts[0].endsWith('const DIELECTRIC_MSL: str = ') || /[\\$]/.test(parts[1])) {
    throw Error('Expected one plain DIELECTRIC_MSL literal');
  }

  // Only the scalar declarations and aggregate syntax differ. All math,
  // control flow, literal precision and comments pass through unchanged.
  return parts[1]
    .replace(/^    float (\w+);$/gm, '    $1: f32,')
    .replace(/^};$/gm, '}')
    .replace(/^(float|DielectricBoundary) (\w+)\(([^)]*)\) \{/gm, (_, result, name, args) => {
      const params = args.replace(/float (\w+)/g, '$1: f32');
      return `fn ${name}(${params}) -> ${result === 'float' ? 'f32' : result} {`;
    })
    .replace(/^( +)float (\w+) =/gm, '$1let $2 =')
    .replace(/DielectricBoundary\{([^}]+)\}/g, 'DielectricBoundary($1)');
}

if (import.meta.main) {
  const {readFile} = await import('node:fs/promises');
  const source = new URL('../src/shading/materials/dielectric.blood', import.meta.url);
  const wgsl = dielectricWGSL(await readFile(source, 'utf8'));
  const args = process.argv.slice(2);
  if (args.length === 0) {
    process.stdout.write(wgsl);
  } else if (args.length === 2 && args[0] === '--check') {
    if (await readFile(args[1], 'utf8') !== wgsl) {
      throw Error(`${args[1]} differs from the shared Metal kernel; refresh it with bun scripts/dielectric.mjs`);
    }
  } else {
    throw Error('Usage: bun scripts/dielectric.mjs [--check dielectric.wgsl]');
  }
}
