"""Registration at the 8765 benchmark entry point, outside remote runtimes."""
from uuid import uuid4

from workbench.experiments.submissions import SubmissionRegister, submission_path
from workbench.jobs.benchmarks import BenchmarkManager


class RegisteredBenchmarkManager(BenchmarkManager):
    def start(self, request, *, submission_key=None):
        register = SubmissionRegister(submission_path(self.root))
        key = 'benchmark:' + (submission_key if submission_key is not None else uuid4().hex)
        receipt = register.lookup('benchmark', key, request)
        if receipt is not None:
            return receipt
        plan = self.prepare(request)
        if not plan['ready']:
            raise ValueError('所选 GPU 可用显存不足，未提交作业')
        kind = plan['config']['kind']
        scope = 'libero' if kind.startswith('libero') else 'b1k2026' if kind.startswith(('b1k2026_', 'n17_')) else 'b1k'
        return register.submit(
            'benchmark', key, request, lambda: super(RegisteredBenchmarkManager, self).start(request),
            context={'benchmark': scope, 'operation': kind},
            native_identity=lambda value: {'id': value['job']['id']})
