import {readFileSync, writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {fileURLToPath} from 'node:url'
import {build} from 'esbuild'

const folder = process.argv[2]
const json = name => JSON.parse(readFileSync(join(folder, name + '.json'), 'utf8'))
const data = json('library').clips.map(({spec}) => ({
  ...json(spec.name),
  glb: readFileSync(join(folder, spec.name + '.glb')).toString('base64'),
}))
const code = await build({
  entryPoints: [fileURLToPath(new URL('viewer.js', import.meta.url))],
  bundle: true, minify: true, write: false,
})
const read = path => readFileSync(new URL(path, import.meta.url), 'utf8')
const html = read('viewer.html')
  .replace('__TAKES__', () => JSON.stringify(data).replaceAll('<', '\\u003c'))
  .replace('__SCRIPT__', () => code.outputFiles[0].text.replaceAll('</script', '<\\/script'))
writeFileSync(join(folder, 'index.html'), html + '\n<!-- ' + read('node_modules/three/LICENSE') + ' -->')