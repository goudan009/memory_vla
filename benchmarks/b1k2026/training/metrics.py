"""Whole-dataset traversal epochs from consumed native shard cursors."""
import math
import re


def sampling_progress(rows, summary):
    """Sample-equivalent epochs are independent of completed shard traversals."""
    anchors = (summary or {}).get('effective_anchors')
    datasets = (summary or {}).get('datasets')
    raw_frames = sum(d['raw_frames'] for d in datasets) if datasets else None
    stride1_anchors = sum(d['stride1_anchors'] for d in datasets) if datasets else None
    samples = rows[-1].get('samples') if rows else None
    return dict(effective_anchors=anchors, raw_frames=raw_frames, stride1_anchors=stride1_anchors, consumed_decisions=samples,
        sampling_equivalent_epoch=(samples/anchors if anchors and samples is not None else None),
        datasets=datasets,
        definition='Consumed training decisions / actual selected observation anchors; distinct from full shard traversals.')


def traversal_epochs(rows, log, world_size, schedule_size):
    result = dict(epochs=[], current=None, completed=None,
        definition='全部训练卡实际消费完训练集每个分片一次才完成一个 Epoch；不按样本量或训练预算换算。Epoch Loss 为该轮已记录训练 Loss 均值，跨轮更新不混入均值。')
    sizes = {int(n) for n in re.findall(r'Generated (\d+) shards for dataset ', log)}
    lengths = {int(n) for n in re.findall(r'Total steps: (\d+), average shard length:', log)}
    if len(sizes) != 1 or len(lengths) != 1:
        return dict(result, reason='缺少唯一训练集的实际分片记录，无法核对完整遍历边界')
    shards = sizes.pop()
    if type(schedule_size) is not int or shards < world_size or schedule_size < shards:
        return dict(result, reason='分片调度不能形成可核对的全卡完整遍历')
    result.update(shards=shards, valid_samples=lengths.pop())
    def positions(row):
        ranks = row.get('rank_metrics', [row] if world_size == 1 else [])
        if len(ranks) != world_size or {r.get('rank') for r in ranks} != set(range(world_size)):
            return None
        out = []
        virtual = {}
        for rank in ranks:
            cursor = rank.get('dataset_cursor', {})
            topology = cursor.get('topology')
            if topology:
                old_world = topology['parent_world']
                for lane in topology['lanes']:
                    position = lane['epoch'] * (schedule_size // shards) + (lane['shard'] * old_world + lane['rank']) // shards
                    virtual[lane['rank']] = min(virtual.get(lane['rank'], position), position)
                continue
            if not all(type(cursor.get(k)) is int for k in ('epoch','shard','offset')):
                return None
            # Single-dataset native schedule shuffles all shard IDs before
            # cycling. Global position k belongs to rank k % world_size.
            out.append(cursor['epoch'] * (schedule_size // shards) +
                (cursor['shard'] * world_size + rank['rank']) // shards)
        return list(virtual.values()) if virtual else out
    groups, previous, last_loss_position = {}, [0] * world_size, [0] * world_size
    for row in rows:
        current = positions(row)
        if current is None:
            previous = None
            continue
        completed = min(current)
        result.update(completed=completed,current=completed+1)
        if previous is not None and len(set(previous+current)) == 1:
            index = current[0]
            entry = groups.setdefault(index, dict(epoch=index+1,first=row['step'],last=row['step'],
                steps=0,loss=None,complete=False,count=0,total=0.))
            entry.update(last=row['step'],steps=entry['steps']+1)
            loss = row.get('loss')
            if (isinstance(loss,(int,float)) and math.isfinite(loss)
                    and last_loss_position is not None and len(set(last_loss_position+current)) == 1):
                entry['count'] += 1
                entry['total'] += loss
                entry['loss'] = entry['total']/entry['count']
        if isinstance(row.get('loss'),(int,float)):
            last_loss_position = current
        previous = current
    for index, entry in groups.items():
        entry['complete'] = result['completed'] is not None and index < result['completed']
    result['epochs'] = [{k:v for k,v in entry.items() if k not in ('count','total')} for entry in groups.values()]
    return result
