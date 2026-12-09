# DOES THE NATIVE STEP COMPUTE THE JAX STEP?
#
#   python native/equivalence_gate.py                       # hPDL1 + a 100-mer binder
#   python native/equivalence_gate.py hIL2R_beta_gamma.pdb 150
#
# Every other gate here exercises one backend: the contract (boundary_gate), dropout (dropout_gate), speed
# (length_ladder). None held the native step's answer to the JAX step it replaces, so a kernel change that moved
# the gradient would pass all of them. This runs one design step through each backend - the same complex, the same
# losses, the same key, dropout off - each in its own process (the native hooks are module-level state), and
# compares the loss and the gradient on the sequence.
#
# The native trunk is bf16 and JAX's is float32, so the bar is agreement to bf16, not equality: the gradient's
# cosine and relative RMS, and the loss's relative difference.
import os, sys, json, subprocess, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COSINE_MIN, REL_RMS_MAX, LOSS_REL_MAX = 0.99, 0.15, 0.02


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
             num_recycle=0, length_bucket_size=1, dropout=False, backend='jax' if backend == 'jax32' else backend)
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
    c32 = float(gj @ g32 / (np.linalg.norm(gj) * np.linalg.norm(g32)))
    r32 = float(np.linalg.norm(gj - g32) / np.linalg.norm(g32))
    cos = float(gn @ gj / (np.linalg.norm(gn) * np.linalg.norm(gj)))
    rel = float(np.linalg.norm(gn - gj) / np.linalg.norm(gj))
    ln, lj = meta['native']['loss'], meta['jax']['loss']
    lrel = abs(ln - lj) / max(abs(lj), 1e-12)
    print(f'equivalence  {pdb} + binder {binder_len}')
    print(f'  loss      native {ln:.6g}   jax {lj:.6g}   rel {lrel:.2e}   (bar {LOSS_REL_MAX})')
    print(f'  gradient  cosine {cos:.5f} (bar {COSINE_MIN})   rel RMS {rel:.3e} (bar {REL_RMS_MAX})   |g| {np.linalg.norm(gn):.4g} / {np.linalg.norm(gj):.4g}')
    print(f'  control   JAX bf16 vs JAX float32: cosine {c32:.5f}   rel RMS {r32:.3e}   loss {meta["jax32"]["loss"]:.6g}   (how far bf16 alone moves it)')
    bad = [w for w, ok in (('cosine', cos >= COSINE_MIN), ('rel RMS', rel <= REL_RMS_MAX), ('loss', lrel <= LOSS_REL_MAX)) if not ok]
    if bad:
        raise SystemExit(f'NOT EQUIVALENT: {", ".join(bad)}')
    print('native computes the JAX step')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--one':
        one(*sys.argv[2:4], int(sys.argv[4]), sys.argv[5])
    else:
        main()
