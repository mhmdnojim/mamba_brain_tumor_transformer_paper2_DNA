"""Does a trained model rely on the coding-region shortcut?
Score the real Basset checkpoints on the test set, then measure AUROC inside region strata.

Usage: python basset_within_region.py <project_root>
"""
import sys, os, types
import numpy as np, torch
from sklearn.metrics import roc_auc_score

root = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
sys.modules["transformers"] = types.SimpleNamespace(get_cosine_schedule_with_warmup=None)  # only used for training
sys.path.insert(0, os.path.join(root, "basset"))
from train_basset import Basset, BassetDataset

y, cds, exn, gen = np.load(os.path.join(here, "test_region_flags.npy"))
ds = BassetDataset(os.path.join(root, "dataset/splits/test.csv"))
X = torch.from_numpy(np.stack([ds[i][0].numpy() if torch.is_tensor(ds[i][0]) else ds[i][0] for i in range(len(ds))]))
assert np.array_equal(np.array(ds.labels), y.astype(int))

def strata_report(name, p):
    print(f"\n=== {name}")
    print(f"  full test AUROC                        {roc_auc_score(y, p):.4f}")
    k = cds == 1
    print(f"  centre in CDS only   (pos {int(y[k].sum())}, neg {int((1-y[k]).sum())})   AUROC {roc_auc_score(y[k], p[k]):.4f}")
    k = exn == 1
    print(f"  centre in exon only  (pos {int(y[k].sum())}, neg {int((1-y[k]).sum())})   AUROC {roc_auc_score(y[k], p[k]):.4f}")
    k = cds == 0
    print(f"  centre NOT in CDS    (pos {int(y[k].sum())}, neg {int((1-y[k]).sum())})   AUROC {roc_auc_score(y[k], p[k]):.4f}")
    # how much does the model score track the region flag?
    print(f"  AUROC of model score for predicting 'centre in CDS' (all rows): {roc_auc_score(cds, p):.4f}")
    k = y == 0
    print(f"  ... among negatives only (does it call coding normals 'cancer'?): {roc_auc_score(cds[k], p[k]):.4f}")

out = {}
for variant in ("small", "full"):
    ck = torch.load(os.path.join(root, f"checkpoints_basset_{variant}/best_val.pt"), map_location="cpu", weights_only=False)
    m = Basset(variant=variant); m.load_state_dict(ck["model"]); m.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            probs.append(torch.softmax(m(X[i:i+512]), -1)[:, 1])
    p = torch.cat(probs).numpy()
    out[variant] = p
    strata_report(f"Basset-{variant} (best_val.pt, step {ck.get('step')})", p)
np.save(os.path.join(here, "basset_test_probs.npy"), np.stack([out["small"], out["full"]]))
