"""Exercise the notebook's actual cache path on CPU, without starting a trainer."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

NOTEBOOK = Path(__file__).resolve().parents[1] / 'train.ipynb'


def load_session():
    cells = json.loads(NOTEBOOK.read_text(encoding='utf8'))['cells']
    code = ''.join(next(c['source'] for c in cells if c.get('id') == 'session26'))
    ns = {}
    exec(code.split('\nsession=Session(')[0], ns)
    return ns


class TestReuse(unittest.TestCase):
    def setUp(self):
        self.ns = load_session()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / 'best_val.pt'
        self.src.write_bytes(b'saved weights')
        self.train = self.root / 'dataset/splits/train.csv'
        self.train.parent.mkdir(parents=True)
        self.train.write_bytes(b'training data')
        self.sha = self.ns['digest']
        self.params = self.ns['ADAPT_RECIPE']
        self.args = (self.root, 'hybrid', self.sha(self.src), self.sha(self.train))

    def target(self, **changed):
        return self.ns['adaptation_target'](*self.args, {**self.params, **changed})

    def cached(self, key=None):
        path = self.target()
        spec = dict(self.params, name='hybrid', source_sha256=self.sha(self.src),
                    train_sha256=self.sha(self.train))
        if key:
            path = path.with_name(f'{self.sha(self.src)[:16]}_{self.sha(self.train)[:12]}_{key}')
            del spec['weight_decay'], spec['clip_norm']
        path.mkdir(parents=True)
        (path/'adapted.pt').write_bytes(b'adapted weights')
        (path/'complete.json').write_text(json.dumps(dict(
            spec=spec, parent_step=38000, step=38100, sha256=self.sha(path/'adapted.pt'))))
        (path/'updates.csv').write_text('update,loss\n'+''.join(f'{i},0.5\n' for i in range(1,101)))
        return path

    def reuse(self, extra=''):
        # No CUDA interface or trainer is available in this branch.
        fake = types.SimpleNamespace(manual_seed=lambda _: None)
        ev = types.SimpleNamespace(parse_args=lambda: None)
        mocks = {'torch': fake, 'torch.utils.data': types.SimpleNamespace(DataLoader=None),
                 'eval_region_strata': ev, 'numpy': types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda _: None))}
        with patch.dict(sys.modules, mocks), patch.object(sys, 'argv', ['worker']), patch.object(sys, 'path', sys.path.copy()):
            worker = {'__name__':'test'}
            exec(self.ns['ADAPT_CODE']+extra, worker)
            worker['main']('hybrid',self.src,self.root,self.target(),json.dumps(self.params))

    def test_settings_and_logging(self):
        stable = self.cached()
        self.reuse('\n# edited display text\n')
        for changes in [dict(lr=0.001),dict(recipe=2),dict(seed=9),dict(clip_norm=0.5)]:
            self.assertNotEqual(self.target(**changes),stable)
        for index in [2,3]:
            args=list(self.args)
            args[index]=hashlib.sha256(b'changed').hexdigest()
            self.assertNotEqual(self.ns['adaptation_target'](*args,self.params),stable)

    def test_legacy_preference(self):
        original = self.cached('060f83f894')
        self.assertEqual(self.target(),original)
        self.reuse()
        latest = self.cached('5c139d6e36')
        self.assertEqual(self.target(),latest)
        self.reuse()
        self.assertNotEqual(self.target(seed=43),latest)
        (latest/'adapted.pt').write_bytes(b'damaged')
        with self.assertRaisesRegex(RuntimeError,'Inconsistent'):
            self.reuse()

    def test_incomplete_log(self):
        path = self.cached()
        (path/'updates.csv').write_text('update,loss\n1,0.2\n')
        with self.assertRaisesRegex(RuntimeError,'Invalid update log'):
            self.reuse()

if __name__ == '__main__':
    unittest.main()
