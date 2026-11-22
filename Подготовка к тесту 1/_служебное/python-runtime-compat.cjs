// Supply the bundled Python to the cross-platform validation helper on Windows.
const cp = require('node:child_process');
const original = cp.spawnSync;
cp.spawnSync = function(command, args, options) {
  if (command === 'python3') {
    command = 'C:/Users/skrya/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
    args = ['-X', 'utf8', ...(args || [])];
  }
  return original.call(this, command, args, options);
};
require('node:module').syncBuiltinESMExports();
