"""Causal MS-TCN++ experiment. Architecture reference: arxiv.org/abs/2006.09220.

Independent implementation following the prediction/refinement design in
https://github.com/sj-li/MS-TCN2. Existing GRU code is not modified.
"""
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .training import metrics_from_confusion, seed_everything


class CausalConv(nn.Conv1d):
    def __init__(self, width, dilation):
        super().__init__(width, width, 3, dilation=dilation, padding=0)
        self.left_padding = 2 * dilation

    def forward(self, x):
        return super().forward(F.pad(x, (self.left_padding, 0)))


class DualBlock(nn.Module):
    def __init__(self, width, first, second, dropout):
        super().__init__()
        self.first = CausalConv(width, first)
        self.second = CausalConv(width, second)
        self.fusion = nn.Conv1d(2 * width, width, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(F.relu(self.fusion(torch.cat([self.first(x), self.second(x)], dim=1))))


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.conv = CausalConv(width, dilation)
        self.projection = nn.Conv1d(width, width, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.projection(F.relu(self.conv(x))))


class CausalMSTCNPP(nn.Module):
    def __init__(self, input_size=1536, num_classes=19, width=64, pg_layers=11,
                 refinement_layers=10, refinements=3, dropout=0.5):
        super().__init__()
        if min(input_size, num_classes, width, pg_layers, refinement_layers) < 1 or refinements < 0:
            raise ValueError('Model dimensions/layer counts must be positive; refinements may be zero')
        if not 0 <= dropout < 1:
            raise ValueError('Dropout must be in [0,1)')
        self.config = dict(input_size=input_size, num_classes=num_classes, width=width,
                           pg_layers=pg_layers, refinement_layers=refinement_layers,
                           refinements=refinements, dropout=dropout)
        self.input = nn.Conv1d(input_size, width, 1)
        self.generation = nn.Sequential(*[DualBlock(width, 2**i, 2**(pg_layers-1-i), dropout)
                                          for i in range(pg_layers)])
        self.output = nn.Conv1d(width, num_classes, 1)
        self.refinement = nn.ModuleList([nn.Sequential(
            nn.Conv1d(num_classes, width, 1),
            *[ResidualBlock(width, 2**i, dropout) for i in range(refinement_layers)],
            nn.Conv1d(width, num_classes, 1)) for _ in range(refinements)])

    @property
    def receptive_field(self):
        c = self.config
        pg = sum(max(2**i, 2**(c['pg_layers']-1-i)) for i in range(c['pg_layers']))
        return 1 + 2 * pg + c['refinements'] * 2 * (2**c['refinement_layers'] - 1)

    def forward(self, features):
        """[batch,time,features] -> [stages,batch,classes,time]."""
        out = self.output(self.generation(self.input(features.transpose(1, 2))))
        stages = [out]
        for stage in self.refinement:
            out = stage(out.softmax(dim=1))
            stages.append(out)
        return torch.stack(stages)


class ContextSamples(Dataset):
    """Window endpoints or causal episode chunks, scored at the same endpoint grid.

    history_frames=None supplies all available past. Full-history mode rejects a
    receptive field shorter than the longest episode rather than silently capping
    history. Chunk size controls scored frames, not available history.
    """
    def __init__(self, dataset, samples, cache_paths, history_frames, receptive_field, chunk_frames=1024):
        if samples.empty or chunk_frames < 1 or receptive_field < 1:
            raise ValueError('Need samples and positive chunk/receptive-field sizes')
        if history_frames is not None and (history_frames < 1 or history_frames > receptive_field):
            raise ValueError('Window must be positive and no longer than the model receptive field')
        self.dataset, self.paths = dataset, cache_paths
        self.history_frames, self.receptive_field = history_frames, receptive_field
        self.items = []
        for eid, rows in samples.groupby('episode_id', sort=True):
            eid = int(eid)
            n = len(dataset.episodes[eid].labels)
            ends = rows.end_frame.to_numpy(dtype=np.int64)
            if not np.array_equal(rows.label.to_numpy(), dataset.episodes[eid].labels[ends]):
                raise ValueError('Samples do not match the episode labels')
            if len(set(ends)) != len(ends) or np.any(rows.label.to_numpy() < 0):
                raise ValueError('Endpoints must be unique and active')
            if history_frames is None:
                if receptive_field < n:
                    raise ValueError(f'Full history needs receptive field >= {n} frames for episode {eid}; '
                                     'increase PG_LAYERS or REFINEMENT_LAYERS, or select window mode')
                for low in range(0, n, chunk_frames):
                    selected = ends[(ends >= low) & (ends < low + chunk_frames)]
                    if len(selected):
                        self.items.append((eid, max(0, low-receptive_field+1), min(n, low+chunk_frames), low, selected))
            else:
                for end in ends:
                    self.items.append((eid, int(end)-history_frames+1, int(end)+1, int(end), np.array([end])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        eid, start, stop, score_start, ends = self.items[index]
        positions = np.arange(start, stop)
        indices = np.maximum(positions, 0)
        values = np.load(self.paths[eid], mmap_mode='r', allow_pickle=False)
        if values.shape != (len(self.dataset.episodes[eid].labels), 1536):
            raise ValueError(f'Wrong feature cache shape for episode {eid}')
        features = torch.from_numpy(np.array(values[indices], dtype=np.float32, copy=True))
        original = self.dataset.episodes[eid].labels[indices]
        targets = np.full(len(indices), -100, dtype=np.int64)
        targets[ends-start] = self.dataset.episodes[eid].labels[ends]
        active = (positions >= 0) & (original >= 0)
        smooth = active[1:] & active[:-1] & (positions[1:] >= score_start)
        # For window mode smoothing, optionally regularize all real active input pairs.
        if self.history_frames is not None:
            smooth = active[1:] & active[:-1]
        return dict(features=features, targets=torch.from_numpy(targets), smooth=torch.from_numpy(smooth),
                    episode_id=eid, positions=torch.from_numpy(positions))


def collate_context(items):
    length = max(len(x['features']) for x in items)
    batch = dict(features=torch.zeros(len(items), length, 1536),
                 targets=torch.full((len(items), length), -100, dtype=torch.long),
                 smooth=torch.zeros(len(items), max(0, length-1), dtype=torch.bool),
                 episode_id=torch.tensor([x['episode_id'] for x in items]),
                 positions=torch.full((len(items), length), -1, dtype=torch.long))
    for i,x in enumerate(items):
        n = len(x['features'])
        for key in ['features','targets','positions']:
            batch[key][i,:n] = x[key]
        batch['smooth'][i,:max(0,n-1)] = x['smooth']
    return batch


def stage_loss(outputs, targets, smooth_mask, weights, smoothing_weight=0.0, tau=4.0):
    if smoothing_weight < 0 or tau <= 0:
        raise ValueError('Smoothing weight must be nonnegative and tau positive')
    valid = targets != -100
    denominator = weights[targets[valid]].sum()
    if denominator <= 0:
        raise ValueError('Batch has no scored active endpoints')
    ce, smooth = [], []
    for logits in outputs:
        ce.append(F.cross_entropy(logits, targets, weight=weights, ignore_index=-100, reduction='sum'))
        logp = logits.log_softmax(dim=1)
        delta = (logp[:,:,1:] - logp[:,:,:-1].detach()).square().clamp(max=tau*tau)
        smooth.append((delta * smooth_mask[:,None,:]).sum())
    ce, smooth = torch.stack(ce), torch.stack(smooth)
    smooth_den = int(smooth_mask.sum()) * outputs.shape[2]
    loss = ce.sum()/denominator + smoothing_weight*smooth.sum()/max(1,smooth_den)
    return loss, ce.detach(), float(denominator.detach()), smooth.detach(), smooth_den


def run_mstcn_epoch(model, loader, weights, device, optimizer=None, smoothing_weight=0.0, tau=4., clip=1.):
    training = optimizer is not None
    model.train(training)
    weights = weights.to(device)
    confusion = np.zeros((len(weights), len(weights)), dtype=np.int64)
    ce_total = smooth_total = None
    weight_total = smooth_count = 0
    rows = []
    for batch in tqdm(loader, desc='MS-TCN++ train' if training else 'MS-TCN++ evaluation', leave=False):
        x, y, mask = [batch[k].to(device) for k in ['features','targets','smooth']]
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            outputs = model(x)
            loss, ce, den, smooth, count = stage_loss(outputs,y,mask,weights,smoothing_weight,tau)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite MS-TCN++ loss')
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),clip)
                optimizer.step()
        ce_total = ce.cpu().numpy() if ce_total is None else ce_total + ce.cpu().numpy()
        smooth_total = smooth.cpu().numpy() if smooth_total is None else smooth_total + smooth.cpu().numpy()
        weight_total += den
        smooth_count += count
        valid = y != -100
        actual = y[valid].cpu().numpy()
        last = outputs[-1].permute(0,2,1)[valid]
        pred = last.argmax(dim=-1).detach().cpu().numpy()
        np.add.at(confusion,(actual,pred),1)
        if not training:
            probs = last.softmax(dim=-1).detach().cpu().numpy()
            bi,ti = valid.cpu().nonzero(as_tuple=True)
            for j,(b,t) in enumerate(zip(bi.tolist(),ti.tolist())):
                rows.append(dict(episode_id=int(batch['episode_id'][b]),end_frame=int(batch['positions'][b,t]),
                                 actual=int(actual[j]),predicted=int(pred[j]),
                                 **{f'probability_{c}':float(p) for c,p in enumerate(probs[j])}))
    if weight_total == 0:
        raise ValueError('Empty endpoint loader')
    return dict(loss=float(ce_total.sum()/weight_total + smoothing_weight*smooth_total.sum()/max(1,smooth_count)),
                final_stage_ce=float(ce_total[-1]/weight_total), confusion_matrix=confusion,
                predictions=pd.DataFrame(rows), **metrics_from_confusion(confusion))


@dataclass(frozen=True)
class MSTCNTraining:
    epochs: int = 20
    learning_rate: float = 0.0005
    weight_decay: float = 0.0
    patience: int = 5
    seed: int = 42
    smoothing_weight: float = 0.0
    tau: float = 4.0
    clip: float = 1.0

    def __post_init__(self):
        values = [self.learning_rate,self.weight_decay,self.smoothing_weight,self.tau,self.clip]
        if (not np.isfinite(values).all() or self.epochs < 1 or self.patience < 1 or self.learning_rate <= 0
                or self.weight_decay < 0 or self.smoothing_weight < 0 or self.tau <= 0 or self.clip <= 0):
            raise ValueError('Invalid MS-TCN++ training settings')


def load_mstcn_checkpoint(path, experiment=None, model_config=None, training_config=None, device='cpu'):
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint.get('architecture') != 'causal_ms_tcn_pp':
        raise ValueError('This is not a causal MS-TCN++ checkpoint')
    if experiment is not None and checkpoint['experiment'] != experiment:
        raise ValueError('Checkpoint dataset, tasks, history, splits, stride, or caches do not match')
    if model_config is not None and checkpoint['model_config'] != model_config:
        raise ValueError('Checkpoint architecture does not match')
    if training_config is not None and checkpoint['training_config'] != asdict(training_config):
        raise ValueError('Checkpoint training/loss settings do not match')
    model = CausalMSTCNPP(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device).eval(),checkpoint


def fit_mstcn(train_loader,val_loader,weights,model_config,config,experiment,runs_dir,device):
    seed_everything(config.seed)
    model = CausalMSTCNPP(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    directory = Path(runs_dir)/f"mstcnpp_{experiment['dataset_split']}_{'smoke_' if experiment['smoke_test'] else ''}{name}"
    directory.mkdir(parents=True,exist_ok=False)
    (directory/'run_config.json').write_text(json.dumps(dict(architecture='causal_ms_tcn_pp',experiment=experiment,
        model=model_config,training=asdict(config),class_weights=weights.tolist()),indent=2)+'\n')
    best,stale,history = -1.,0,[]
    path = directory/'best_model.pt'
    for epoch in range(1,config.epochs+1):
        train = run_mstcn_epoch(model,train_loader,weights,device,optimizer,config.smoothing_weight,config.tau,config.clip)
        val = run_mstcn_epoch(model,val_loader,weights,device,None,config.smoothing_weight,config.tau,config.clip)
        history.append(dict(epoch=epoch,**{f'{s}_{k}':m[k] for s,m in [('train',train),('val',val)]
                                          for k in ['loss','accuracy','macro_f1']}))
        pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
        if val['macro_f1'] > best + 1e-4:
            best,stale = val['macro_f1'],0
            checkpoint=dict(architecture='causal_ms_tcn_pp',model_config=model_config,experiment=experiment,
                training_config=asdict(config),epoch=epoch,class_weights=weights.tolist(),
                model_state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            temporary=path.with_suffix('.tmp');torch.save(checkpoint,temporary);temporary.replace(path)
        else:
            stale += 1
        print(f"Epoch {epoch}: validation accuracy={val['accuracy']:.3f}, macro F1={val['macro_f1']:.3f}")
        if stale >= config.patience:
            break
    model,checkpoint = load_mstcn_checkpoint(path,device=device)
    return model,pd.DataFrame(history),path,checkpoint
