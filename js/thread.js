// One helper core of the linear solver. It sleeps in shared memory until js/linear.js has work to share.
onmessage = ({ data: { mod, mem, tid, sp, turn } }) => { const { exports: x } = new WebAssembly.Instance(mod, { env: { memory: mem } }); x.__stack_pointer.value = sp; postMessage('up'); x.helper(tid, turn); };
