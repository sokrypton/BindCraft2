# DOES THE NATIVE STEP COMPUTE THE JAX STEP?
#
#   python native/equivalence_gate.py                       # hPDL1 + a 100-mer binder
#   python native/equivalence_gate.py hIL2R_beta_gamma.pdb 150
#   BC2_EQUIV_FALSIFY=1 python native/equivalence_gate.py    # must FAIL: the native arm with dropout on
#
# Every other gate here exercises one backend: the contract (boundary_gate), dropout (dropout_gate), speed
# (length_ladder). None held the native step's answer to the JAX step it replaces, so a kernel change that moved
# the gradient would pass all of them. This runs one design step through each backend - the same complex, the same
# losses, the same key, dropout off - each in its own process (the native hooks are module-level state), and
# compares the loss and the gradient on the sequence.
#
# Both bindcraft2 trunks run bf16, so neither is the reference: a third arm runs JAX with bf16 off, and the native
# step must be no further from that float32 answer than JAX's own bf16 step is (times MARGIN).
import os, sys, json, subprocess, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MARGIN = 1.25      # native may be this much further from float32 than JAX's own bf16 step is
LOSS_FLOOR = 5e-3  # ...and its loss within 0.5% of float32 in any case


def one(backend, pdb, binder_len, out):
    sys.path.insert(0, os.path.dirname(HERE))
    import bindcraft                                  # first: it stops JAX taking 75% of the card
    import jax
    from bindcraft.af2 import AlphaFoldDesignModel as AF2
    from bindcraft.protein import Protein, BINDER_CHAIN_PREFIX, target_chain_name
    from bindcraft.protein_preparation import merge_receptor_chains
    from bindcraft.loss import build_losses
    if backend == 'jax32':
        # THE CONTROL: the same JAX step with bf16 off. bindcraft2's JAX trunk runs bf16 too (af2.py sets
        # global_config.bfloat16), so how far bf16 moves this gradient is measured, not assumed: native-vs-JAX is
        # read against JAX-vs-JAX32.
        import bindcraft.af2 as af2mod
        base = af2mod.af_model.RunModel
        def run32(config, *a, **k):
            config.model.global_config.bfloat16 = False
            return base(config, *a, **k)
        af2mod.af_model.RunModel = run32
    struct = os.path.join(os.path.dirname(HERE), 'settings', 'target', 'structures')
    params = os.environ.get('BINDCRAFT_AF2_PARAMS', '/home/ubuntu/params')
    af = AF2(presets='model_1_multimer_v3', data_dir=params, key=jax.random.PRNGKey(0),
             num_recycle=0, length_bucket_size=1, backend='jax' if backend == 'jax32' else backend,
             # (--falsify: the native arm computes a different step - dropout on - which the gate must refuse)
             dropout=backend == 'native' and os.environ.get('BC2_EQUIV_FALSIFY') == '1')
    tgt = merge_receptor_chains(list(Protein.from_structure(os.path.join(struct, pdb)).values()))
    binder = Protein.empty(binder_len, jax.random.PRNGKey(1))
    states = {'complex': {BINDER_CHAIN_PREFIX: binder, target_chain_name('target', 'complex'): tgt},
              'binder_alone': {BINDER_CHAIN_PREFIX: binder}}
    losses = build_losses({'weights_plddt_loss': 1.0, 'weights_sequence_entropy': 0.1,
                           'weights_compactness': 0.1, 'weights_interface_contacts': 1.0})
    r = af.sequence_gradients(states, losses, model='model_1_multimer_v3')
    g = np.concatenate([np.asarray(v, np.float64).ravel() for v in jax.tree_util.tree_leaves(r[1])])
    np.save(out + '.npy', g)
    json.dump({'loss': float(np.asarray(r[2])), 'native': bool(getattr(af, 'native_installed', False))},
              open(out + '.json', 'w'))


def main():
    pdb, binder_len = (sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ('hPDL1.pdb', 100)
    tmp = tempfile.mkdtemp(prefix='bc2-equiv-')
    for backend in ('native', 'jax', 'jax32'):
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), '--one', backend, pdb, str(binder_len),
                             os.path.join(tmp, backend)]).returncode
        if rc:
            raise SystemExit(f'the {backend} step failed (exit {rc})')
    meta = {b: json.load(open(os.path.join(tmp, b + '.json'))) for b in ('native', 'jax', 'jax32')}
    if not meta['native']['native']:
        raise SystemExit('the native arm did not install the native kernels - nothing was compared '
                         '(build them: bash native/build.sh)')
    gn, gj, g32 = (np.load(os.path.join(tmp, b + '.npy')) for b in ('native', 'jax', 'jax32'))
    l32 = meta['jax32']['loss']
    # THE REFERENCE IS FLOAT32, NOT JAX's bf16: two bf16 computations each carry their own rounding, and this
    # gradient moves under bf16 by about a third (JAX against itself: cosine ~0.965 at hPDL1 + 100). So the native
    # step is held to float32 no worse than bindcraft2's own JAX bf16 step is, with a margin.
    def err(g, l):
        return (float(g @ g32 / (np.linalg.norm(g) * np.linalg.norm(g32))),
                float(np.linalg.norm(g - g32) / np.linalg.norm(g32)), abs(l - l32) / max(abs(l32), 1e-12))
    cn, rn, ln = err(gn, meta['native']['loss'])
    cj, rj, lj = err(gj, meta['jax']['loss'])
    print(f'equivalence  {pdb} + binder {binder_len}   (each against JAX in float32)')
    print(f'  native     gradient cosine {cn:.5f}  rel RMS {rn:.3e}   loss rel {ln:.2e}   |g| {np.linalg.norm(gn):.4g}')
    print(f'  JAX bf16   gradient cosine {cj:.5f}  rel RMS {rj:.3e}   loss rel {lj:.2e}   |g| {np.linalg.norm(gj):.4g}')
    print(f'  (float32   loss {l32:.6g}   |g| {np.linalg.norm(g32):.4g})')
    bad = [w for w, ok in (('gradient cosine', 1 - cn <= MARGIN * (1 - cj) + 1e-4),
                           ('gradient rel RMS', rn <= MARGIN * rj + 1e-4),
                           # (with a floor: JAX bf16's own loss error is sometimes ~1e-5 by chance - GH200, hPDL1 + 100 -
                           # and a bar of 1.25x that is no tolerance at all; the falsified step is 9e-2)
                           ('loss', ln <= max(MARGIN * lj, LOSS_FLOOR))) if not ok]
    if bad:
        raise SystemExit(f'NOT EQUIVALENT: native is further from float32 than JAX bf16 is (x{MARGIN}): {", ".join(bad)}')
    print('native is as close to float32 as JAX bf16 is')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--one':
        one(*sys.argv[2:4], int(sys.argv[4]), sys.argv[5])
    else:
        main()
