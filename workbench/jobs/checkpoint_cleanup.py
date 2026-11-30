"""Preview and execute a checkpoint subtree cleanup through existing managers."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import time
import uuid


def checkpoint_subtree(training, evaluations, request, host):
    """Caller holds RESOURCE_START_LOCK and has checked active dependencies.

    Evaluation outputs and remote weights cannot be deleted atomically. Validate
    every target before the first write and retain a receipt for partial results.
    """
    if request.get('include_evaluations') is not True:
        raise ValueError('请选择是否删除下级评估')
    if request.get('permanent') is not True:
        raise ValueError('同时删除权重及评估须明确选择永久删除')
    base = {k: v for k, v in request.items()
            if k not in ('include_evaluations', 'expected_subtree', 'preview', 'confirm')}
    with ExitStack() as stack:
        # LaunchManager's RLock also serializes append/start and individual delete.
        for manager in evaluations:
            stack.enter_context(manager.lock)
        checkpoint = training.delete_checkpoint(dict(base, preview=True))
        targets = []
        for manager in evaluations:
            for row in manager.checkpoint_evaluations(request['checkpoint'], host, request['run']):
                preview = manager.delete(dict(run=row['folder'], preview=True))
                targets.append((manager, row, preview))
        targets.sort(key=lambda target: (str(target[0].root), target[1]['folder']))
        signature = dict(checkpoint=checkpoint['expected_checkpoint'], permanent=True,
                         evaluations=[dict(folder=row['folder'], output=p['expected_output'],
                                           digest=p['expected_cleanup_digest']) for _, row, p in targets])
        token = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        rows = [dict(folder=row['folder'], task=row.get('task_id'), id=row.get('id'))
                for _, row, _ in targets]
        result = dict(checkpoint, include_evaluations=True, expected_subtree=token,
                      evaluations=rows, evaluation_count=len(rows), permanent=True)
        if request.get('preview') is True:
            return dict(result, status='preview')
        if (request.get('confirm') is not True or request.get('expected_subtree') != token
                or request.get('expected_checkpoint') != checkpoint['expected_checkpoint']):
            raise ValueError('权重或下级评估已变化，请重新查看删除范围并确认')
        root = evaluations[0].root
        receipts = Path(root) / 'outputs/checkpoint_deletions'
        receipts.mkdir(parents=True, exist_ok=True)
        receipt = receipts / (uuid.uuid4().hex + '.json')
        report = dict(result, status='deleting', deleted_evaluations=[], checkpoint_deleted=False,
                      recorded_at=time.time(), receipt=str(receipt))

        def record():
            pending = receipt.with_suffix('.pending')
            pending.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            pending.replace(receipt)

        record()
        try:
            for manager, row, preview in targets:
                manager.delete(dict(run=row['folder'], confirm=True,
                    expected_output=preview['expected_output'],
                    expected_cleanup_digest=preview['expected_cleanup_digest']))
                report['deleted_evaluations'].append(row['folder'])
                record()
            training.delete_checkpoint(dict(base, confirm=True,
                expected_checkpoint=checkpoint['expected_checkpoint']))
            report.update(status='deleted', checkpoint_deleted=True,
                          message=f'已删除此权重及 {len(targets)} 次下级评估。')
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            report.update(status='partial', message='清理未全部完成，请查看实际结果后重新预览。',
                          failure=str(error))
        record()
        return report
