// Memuat library classic-script ke global Node (tanpa DOM) untuk uji numerik.
// Sengaja memakai konteks global asli: vm.createContext membuat akses Math.* puluhan kali lebih lambat.
const fs = require('fs'), path = require('path'), vm = require('vm');
globalThis.window = globalThis;
if (!globalThis.atob) globalThis.atob = (s) => Buffer.from(s, 'base64').toString('binary');
module.exports = (...names) => {
  names.forEach((n) => vm.runInThisContext(fs.readFileSync(path.join(__dirname, '../../assets/js/lib', n + '.js'), 'utf8'), { filename: n + '.js' }));
  return globalThis;
};
