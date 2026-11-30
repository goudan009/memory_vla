"""Read-only progress semantics for random, with-replacement N1.7 sampling."""
import math


def sampling_epochs(rows, frames):
    result = dict(epochs=[], progress=None, frames=frames,
        label='采样等效 Epoch',
        definition='累计全 rank 已消费样本数 / 训练集总帧数；包含重复抽样，不代表唯一覆盖率。Loss 仅汇总原生 Trainer 已记录点，不与分组 Flow MSE 混算。')
    if not isinstance(frames, int) or frames <= 0:
        return result
    groups, previous = {}, 0
    for row in rows:
        samples = row.get('samples')
        if not isinstance(samples, int) or samples <= previous:
            continue
        weight = samples - previous
        first_sample = previous
        previous = samples
        loss = row.get('loss')
        # Split an optimizer update straddling a reporting boundary by sample
        # count; all samples share that step's recorded loss estimate.
        while weight:
            index = first_sample // frames
            count = min(weight, (index + 1) * frames - first_sample)
            entry = groups.setdefault(index, dict(epoch=index+1, first=row['step'], last=row['step'],
                steps=0, count=0, total=0.0, loss=None, complete=False))
            entry.update(last=row['step'],steps=entry['steps']+1)
            if isinstance(loss, (int,float)) and math.isfinite(loss):
                entry['count'] += count
                entry['total'] += loss * count
                entry['loss'] = entry['total'] / entry['count']
            first_sample += count
            weight -= count
            entry['complete'] = first_sample >= (index+1)*frames
    result.update(epochs=[{k:v for k,v in entry.items() if k not in ('total','count')}
                          for entry in groups.values()],progress=previous/frames if previous else None)
    return result
