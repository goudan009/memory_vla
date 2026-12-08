import subprocess
import tempfile
import unittest
from pathlib import Path
from workbench.mcp.git_reader import get_status, get_diff

class GitReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.git('init', '-q', '-b', 'main')
        self.git('config', 'user.email', 'test@example.invalid')
        self.git('config', 'user.name', 'Test')
        (self.root/'a.py').write_text('old\n')
        self.git('add', 'a.py')
        self.git('commit', '-qm', 'base')
        self.git('update-ref', 'refs/remotes/origin/main', 'HEAD')
    def git(self, *args):
        return subprocess.check_output(['git','-C',str(self.root),*args])
    def test_clean_and_dirty(self):
        self.assertTrue(get_status(self.root)['clean'])
        (self.root/'a.py').write_text('staged\n')
        self.git('add','a.py')
        (self.root/'a.py').write_text('working\n')
        (self.root/'new.py').write_text('untracked\n')
        before = (self.root/'.git/index').read_bytes()
        status = get_status(self.root)
        self.assertEqual(status['change_count'],2)
        self.assertEqual((status['ahead'],status['behind']),(0,0))
        self.assertIn('+working',get_diff(self.root,['a.py'])['patch'])
        self.assertIn('+staged',get_diff(self.root,['a.py'],'staged')['patch'])
        self.assertIn('-staged',get_diff(self.root,['a.py'],'unstaged')['patch'])
        self.assertEqual(get_diff(self.root,['new.py'])['patch'],'')
        self.assertEqual(before,(self.root/'.git/index').read_bytes())
    def test_local_commit_and_conflict(self):
        (self.root/'a.py').write_text('local\n')
        self.git('commit','-qam','local')
        self.assertEqual(get_status(self.root)['ahead'],1)
        self.assertIn('+local',get_diff(self.root,['a.py'],'local_commits')['patch'])
        self.git('checkout','-qb','other','HEAD~1')
        (self.root/'a.py').write_text('other\n')
        self.git('commit','-qam','other')
        self.git('checkout','-q','main')
        with self.assertRaises(subprocess.CalledProcessError): self.git('merge','other')
        s=get_status(self.root)
        self.assertIn('a.py',s['conflicts'])
        self.assertIn('MERGE_HEAD',s['operation_markers'])
    def test_invalid_paths(self):
        for path in ('../outside','/etc/passwd','.git/config','.env','.'):
            with self.subTest(path=path):
                with self.assertRaises(ValueError): get_diff(self.root,[path])
        self.assertEqual(get_diff(self.root,[':(glob)*'])['patch'],'')
if __name__=='__main__': unittest.main()
