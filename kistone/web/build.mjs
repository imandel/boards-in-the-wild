import esbuild from 'esbuild';
await esbuild.build({
  entryPoints: ['web/main.ts'],
  outfile: 'web/bundle.js',
  bundle: true,
  format: 'esm',
  target: 'es2022',
  sourcemap: true,
  loader: {
    '.js': 'ts',
    '.ts': 'ts',
    '.glsl': 'text',
    '.css': 'text',
    '.svg': 'text',
    '.kicad_wks': 'text',
  },
  define: { DEBUG: 'false' },
});
console.log('built web/bundle.js');
