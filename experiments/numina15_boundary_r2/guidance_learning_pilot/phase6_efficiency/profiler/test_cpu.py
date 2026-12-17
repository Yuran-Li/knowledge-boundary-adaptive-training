"""No GPU query, no torch import, no execution of the training source."""
import ast,random,sys,tempfile,unittest,json
from pathlib import Path
import prepare
from probe import Recorder
from summarize import summarize
class Strip(ast.NodeTransformer):
    def visit_ImportFrom(self,n):return None if n.module=='probe' else n
    def visit_With(self,n):
        self.generic_visit(n)
        if ast.unparse(n.items[0].context_expr).startswith('_prof.span('):return n.body
        return n
    def visit_Expr(self,n):
        return None if ast.unparse(n).startswith('_prof.') else n
    def visit_Assign(self,n):
        return None if ast.unparse(n).startswith(('_prof.','_rank = int(os.environ[',"os.environ['EFF_GEN_RANK']")) else n
    def visit_Try(self,n):
        self.generic_visit(n)
        return n.finalbody if not n.body and n.finalbody else n
class Event:
    ready=False
    def record(self):pass
    def query(self):return self.ready
    def synchronize(self):self.ready=True
    def elapsed_time(self,other):return 3.25
class Fake:
    def Event(self,enable_timing):return Event()
    def max_memory_allocated(self):return 4096
    def max_memory_reserved(self):return 8192
class Tests(unittest.TestCase):
    def test_equivalence(self):
        for a in ['phase5a_kbat','phase5b_no_sft']:
            for name in prepare.EXPECTED:
                src=(prepare.P/a/name).read_text()
                self.assertEqual(src,prepare.instrument(name,src,False))
                changed=prepare.instrument(name,src)
                self.assertEqual(ast.dump(ast.parse(src)),ast.dump(Strip().visit(ast.parse(changed))),name)
                with self.assertRaises(ValueError):prepare.instrument(name,src+'\n')
    def test_off(self):
        p=Recorder();p.begin(1,0)
        with p.span('disabled',True):pass
        p.finish();self.assertFalse(p.live or p.deferred)
    def test_events(self):
        with tempfile.TemporaryDirectory(dir=prepare.HERE) as root:
            rng=random.getstate()
            t=Recorder(root,Fake());t.begin(251,2)
            with t.span('student',True):pass
            with t.span('grade'):pass
            t.finish(generated_tokens=11,train_tokens=7)
            self.assertEqual(len(t.deferred),1)
            t.flush(wait=True);self.assertFalse(t.deferred)
            self.assertEqual(random.getstate(),rng)
            tables,stages=summarize(root)
            self.assertEqual(tables[0]['train_tokens'],7)
            self.assertEqual(stages[0]['cuda_stream_ms'],3.25)
            self.assertIsNone(stages[1]['cuda_stream_ms'])
            self.assertTrue((Path(root)/'profile.pdf').is_file())
            self.assertNotIn('torch',sys.modules)
    def test_shadow(self):
        with tempfile.TemporaryDirectory(dir=prepare.HERE) as tmp:
            old=prepare.HERE
            try:
                prepare.HERE=Path(tmp)/'profiler'
                prepare.HERE.mkdir()
                (prepare.HERE/'probe.py').write_bytes((old/'probe.py').read_bytes())
                prepare.prepare('unit','C',True)
                d=Path(tmp)/'bench/unit'
                self.assertTrue((d/'formal/shared/round1.pt').is_symlink())
                self.assertFalse((d/'formal/C').exists())
                with self.assertRaises(FileExistsError):prepare.prepare('unit','C',True)
                with self.assertRaises(ValueError):prepare.prepare('../oops','C',True)
                for f in d.glob('*.py'):compile(f.read_text(),str(f),'exec')
            finally:prepare.HERE=old
if __name__=='__main__':unittest.main(verbosity=2)
