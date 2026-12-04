"""CPU contract tests; no model weights, network, real data or GPU required."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset, RandomSampler
from ..spatial_targets import sample_targets, spatial_loss
from ..transformer_spatial import TransformerSpatial, SpatialHead
from ..spatial_model import build_spatial, model_args
from ..spatial_data import SpatialDataset, prepare
from .. import path_setup
from ..position_spatial import IntegerSinePosition
from ..evaluate_spatial import score_record, aggregate
from ..train_spatial import train_epoch, finish_epoch, seed_all, rng_state, restore_rng
from ..precompute_spatial_teacher import atomic_torch_save
from models.transformer import Transformer
from models.position_encoding import PositionEmbeddingSine
from util.misc import NestedTensor, collate_fn


class SpatialContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_lattice_support_and_non_square_mapping(self):
        yy, xx = torch.meshgrid(torch.arange(16.), torch.arange(16.), indexing='ij')
        features = torch.stack((xx, yy))
        sampled, visible, outside = sample_targets(features, [0,0,448,224], [224,448], [16,16])
        self.assertTrue(torch.allclose(sampled[:,3:19,3:19], features, atol=2e-5))
        self.assertEqual(int(visible.sum()), 256)
        self.assertEqual(int(outside.sum()), 0)  # outer centers have no teacher support
        for view in ([112,56,336,168], [0,0,224,168], [224,0,448,168]):
            sampled, vi, oi = sample_targets(features, view, [224,448], [8,8])
            self.assertGreater(int(oi.sum()), 0)
            for i,j in (vi | oi).nonzero().tolist():
                expected_x = (224*(view[0]+(j-2+.5)/8*(view[2]-view[0]))/448-7)/14
                expected_y = (224*(view[1]+(i-2+.5)/8*(view[3]-view[1]))/224-7)/14
                self.assertAlmostEqual(float(sampled[0,i,j]), expected_x, places=4)
                self.assertAlmostEqual(float(sampled[1,i,j]), expected_y, places=4)

    def test_equal_sampling_zero_support_and_rng_isolation(self):
        pred = torch.randn(1,32,6,6, requires_grad=True)
        vi, oi = torch.zeros(6,6,dtype=torch.bool), torch.zeros(6,6,dtype=torch.bool)
        vi[1:5,1:5], oi[0] = True, True
        target = dict(clip_target=torch.zeros(32,6,6), valid_visible=vi,
                      valid_outside=oi, sample_key=torch.tensor(25))
        before = torch.get_rng_state().clone()
        value, counts = spatial_loss([pred], [target], 'O', 101, 0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(counts, [[16,6,6]])
        value.backward()
        self.assertEqual(int((pred.grad.abs().sum(1)>0).sum()), 6)
        target['valid_outside'] = torch.zeros_like(oi)
        for arm in ('A','V','O'):
            loss, _ = spatial_loss([pred], [target], arm,101,0)
            self.assertEqual(float(loss.detach()), 0.)

    def test_integer_positions_and_already_scaled_crop(self):
        mask = torch.zeros(2,7,9,dtype=torch.bool)
        mask[1,5:,:],mask[1,:,6:] = True,True
        nested = NestedTensor(torch.randn(2,3,7,9),mask)
        self.assertTrue(torch.equal(PositionEmbeddingSine(128,normalize=True)(nested),
                                    IntegerSinePosition(128,normalize=True)(nested)))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'image.png'
            Image.new('RGB',(900,900),(30,80,120)).save(path)
            record = dict(source_id=5,path=str(path),width=900,height=900,views=[[0,0,865,864]],
                annotations=[dict(id=i,bbox=[0,0,800,800],score=4.,gt_flag=1) for i in range(10)],split='dev')
            crop,full,target = SpatialDataset(dict(records=[record]),'dev')[0]
            self.assertEqual(crop.shape[-2:],(864,864))

    def test_manifest_source_split_and_duplicate_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'init_view/init_crop').mkdir(parents=True)
            (root/'images').mkdir()
            images,annotations=[],[]
            for i in range(11):
                Image.new('RGB',(64,64),(i,80,120)).save(root/'images'/f'{i}.png')
                images.append(dict(id=100+i,file_name=f'{i}.png',width=64,height=64))
                annotations.extend(dict(id=i*10+j,image_id=100+i,bbox=[2,2,60,60],score=4.-j*.1,
                                        gt_flag=1,category_id=0) for j in range(10))
                (root/'init_view/init_crop'/f'train_{100+i}_{i}.txt').write_text('[4,4,60,60]\n' if i<10 else '\n')
            (root/'init_view/idx_train.txt').write_text('\n'.join(map(str,range(11))))
            train_json,test_json=root/'train.json',root/'test.json'
            train_json.write_text(json.dumps(dict(images=images,annotations=annotations)))
            test_json.write_text(json.dumps(dict(images=[dict(id=200)])))
            with patch.object(path_setup,'UNIC_ROOT',root):
                result=prepare(train_json,test_json,root/'images',root/'manifest.json')
                self.assertEqual(len(result['records']),10)
                self.assertEqual(sum(r['split']=='dev' for r in result['records']),1)
                self.assertEqual(result['excluded_empty_train_views'],[110])
                Image.open(root/'images/0.png').save(root/'images/1.png')
                with self.assertRaisesRegex(ValueError,'Exact duplicate'):
                    prepare(train_json,test_json,root/'images',root/'duplicate.json')

    def test_common_adapter_identity_and_task_gradient(self):
        head = SpatialHead()
        optimizer = torch.optim.SGD(head.parameters(), lr=.1)
        tokens = torch.randn(20,1,256)
        fused, projected = head(tokens)
        self.assertTrue(torch.equal(fused, tokens))
        fused.square().mean().backward()
        self.assertEqual(float(head.project.weight.grad.abs().sum()), 0.)
        optimizer.step()
        optimizer.zero_grad()
        head(tokens)[0].square().mean().backward()
        self.assertGreater(float(head.project.weight.grad.abs().sum()), 0.)

    def test_transformer_matches_original_at_identity(self):
        kwargs = dict(d_model=256,nhead=8,num_queries=10,num_encoder_layers=1,
                      num_decoder_layers=1,dim_feedforward=256,dropout=0.,return_intermediate_dec=True)
        original, modified = Transformer(**kwargs).eval(), TransformerSpatial(**kwargs).eval()
        modified.load_state_dict(original.state_dict(), strict=False)
        src = torch.randn(2,256,5,7)
        mask = torch.zeros(2,5,7,dtype=torch.bool)
        mask[1,4:,:], mask[1,:,5:] = True, True
        queries, pos = torch.randn(10,256), torch.randn_like(src)
        with torch.no_grad():
            old = original(src,mask,queries,pos,True,'soft')
            new = modified(src,mask,queries,pos,True,'soft')
        self.assertTrue(torch.allclose(old[0],new[0],atol=1e-6))
        for raw, ref, projected in zip(new[3],old[2],new[4]):
            self.assertTrue(torch.equal(raw,ref))
            self.assertEqual(projected.shape[1],32)
            self.assertGreater(float(projected.abs().sum()),0.)

    def test_real_transform_model_criterion_and_aux_backward(self):
        class TinyBackbone(nn.Module):
            num_channels = 16
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3,16,1)
                self.position = PositionEmbeddingSine(128, normalize=True)
            def forward(self, nested):
                features = self.conv(torch.nn.functional.avg_pool2d(nested.tensors,32))
                mask = torch.nn.functional.interpolate(nested.mask[None].float(),size=features.shape[-2:]).bool()[0]
                result = NestedTensor(features,mask)
                return [result], [self.position(result)]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'image.png'
            Image.new('RGB',(640,480),(30,90,160)).save(path)
            annotations = [dict(id=i,bbox=[85+i,65+i,460-i*2,340-i*2],score=4.-i*.1,gt_flag=1)
                           for i in range(10)]
            record = dict(source_id=5,path=str(path),width=640,height=480,views=[[80,64,560,416]],
                          annotations=annotations,split='train')
            for flip in (0,1):
                atomic_torch_save(torch.randn(32,16,16),Path(temp)/f'5_{flip}.pt')
            dataset = SpatialDataset(dict(records=[record]),'train',101,temp)
            sample, full, target = dataset[0]
            again = dataset[0]
            self.assertTrue(torch.equal(sample,again[0]))
            args = model_args()
            args.enc_layers = args.dec_layers = 1
            args.dim_feedforward, args.dropout, args.num_queries = 256,0.,10
            model, criterion = build_spatial('O',args,TinyBackbone())
            output = model([sample],True,'soft')
            with torch.no_grad():
                ema = model([full],False,'soft')
            loss_dict = criterion(output,[target],ema,'soft')
            aux, counts = spatial_loss(output['aes_map'],[target],'O',101,0)
            loss = sum(v*criterion.weight_dict[k] for k,v in loss_dict.items() if k in criterion.weight_dict)+aux
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(counts[0][2],0)
            loss.backward()
            self.assertGreater(float(model.transformer.spatial.project.weight.grad.abs().sum()),0.)
            # Inference needs no full image or CLIP cache.
            model.eval()
            target.pop('clip_target')
            with torch.no_grad():
                self.assertTrue(torch.isfinite(model([sample],True,'soft')['pred_boxes']).all())

    def test_evaluator_counts_missing_ids_and_strict_threshold(self):
        row = dict(source_id=0, view_id=0, iou_top5=1., iou_best=1.,
                   **{f'acc1_{k}@{t:.2f}':1 for k in (5,10) for t in (.85,.90)})
        for count in (10,349):
            records = [dict(row,source_id=i) for i in range(count)]
            result = aggregate(records,[(i,0) for i in range(count)])
            self.assertEqual(result['acc1_5@0.85'],1.)
            self.assertEqual(result['source_count'],count)
            with self.assertRaises(ValueError):
                aggregate(records[:-1],[(i,0) for i in range(count)])
        target = dict(boxes=torch.tensor([[.5,.5,1.,1.]]*10),scores=torch.ones(10),
                      annotation_ids=torch.arange(10),image_id=torch.tensor([1]),view_id=torch.tensor(0))
        prediction = dict(pred_logits=torch.zeros(2,1),pred_boxes=torch.tensor([[.5,.5,.85,1.]]*2))
        scored = score_record(prediction,target)
        with patch('UNIC_Q4.evaluate_spatial.box_iou',return_value=(torch.tensor([[.85]*10],dtype=torch.float64),None)):
            self.assertEqual(score_record(prediction,target)['acc1_5@0.85'],0)
        self.assertEqual(scored['reference_ids'],list(range(10)))
        self.assertTrue(scored['query_ties'])

    def test_partial_accumulation_and_epoch_resume(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(1,1)
                self.dropout = nn.Dropout(.2)
            def forward(self,x,part,label):
                return dict(value=self.linear(self.dropout(x)))
        class Criterion(nn.Module):
            weight_dict = dict(loss=1.)
            def forward(self,out,targets,ema,label):
                return dict(loss=(out['value']-torch.stack([t['y'] for t in targets])).square().mean())
        class Teacher(Toy):
            def update(self):
                pass
        class Dataset(torch.utils.data.Dataset):
            epoch = 0
            def __len__(self): return 5
            def __getitem__(self,i):
                x = torch.tensor([float(i)])
                return x,x,dict(y=x*.3)
        def collate(batch):
            return torch.stack([x[0] for x in batch]),torch.stack([x[1] for x in batch]),[x[2] for x in batch]
        def setup():
            seed_all(7)
            model, ema = Toy(), Teacher()
            optimizer = torch.optim.AdamW(model.parameters(),lr=.01)
            generator = torch.Generator().manual_seed(8)
            loader = DataLoader(Dataset(),batch_size=2,collate_fn=collate,
                sampler=RandomSampler(Dataset(),generator=generator),generator=torch.Generator().manual_seed(9))
            return model,ema,optimizer,generator,loader
        model,ema,opt,gen,loader = setup()
        train_epoch(model,ema,Criterion(),loader,opt,'cpu',0,'U',101,2)
        saved = copy.deepcopy(dict(model=model.state_dict(),opt=opt.state_dict(),rng=rng_state(),
                                   sampler=gen.get_state(),loader=loader.generator.get_state()))
        train_epoch(model,ema,Criterion(),loader,opt,'cpu',1,'U',101,2)
        final = copy.deepcopy(model.state_dict())
        model2,ema2,opt2,gen2,loader2 = setup()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'resume.pth'
            atomic_torch_save(saved,path)
            state = torch.load(path,weights_only=False)
        model2.load_state_dict(state['model'])
        opt2.load_state_dict(state['opt'])
        restore_rng(state['rng'])
        gen2.set_state(state['sampler'])
        loader2.generator.set_state(state['loader'])
        train_epoch(model2,ema2,Criterion(),loader2,opt2,'cpu',1,'U',101,2)
        for key in final:
            self.assertTrue(torch.equal(final[key],model2.state_dict()[key]))
        # Last window has only one example: it must not be divided by accum=2.
        seed_all(7)
        direct = Toy()
        direct.dropout.p=0
        model3=copy.deepcopy(direct)
        opt3=torch.optim.SGD(model3.parameters(),lr=.1)
        opt_direct=torch.optim.SGD(direct.parameters(),lr=.1)
        ordered=DataLoader(Dataset(),batch_size=2,collate_fn=collate)
        train_epoch(model3,Teacher(),Criterion(),ordered,opt3,'cpu',0,'U',101,2)
        for indices in ([0,1,2,3],[4]):
            x=torch.tensor(indices,dtype=torch.float32)[:,None]
            loss=(direct(x,True,'soft')['value']-x*.3).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(direct.parameters(),.1)
            opt_direct.step()
            opt_direct.zero_grad()
        for a,b in zip(direct.parameters(),model3.parameters()):
            self.assertTrue(torch.allclose(a,b,atol=1e-7))

    def test_dev_placeholder_matches_full_transform_bitwise(self):
        from ..spatial_data import T
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'wide.png'
            Image.new('RGB',(1200,750),(40,100,180)).save(path)
            views = [[0,0,1200,750],[120,80,360,260],[200,50,1100,700]]
            annotations = [dict(id=i,bbox=[130+i,90+i,200,150],score=4.5-i*.1,gt_flag=1) for i in range(10)]
            record = dict(source_id=9,path=str(path),width=1200,height=750,views=views,
                          annotations=annotations,split='dev')
            ds = SpatialDataset(dict(records=[record]),'dev')
            for idx, view in enumerate(views):
                crop_fast, _, target_fast = ds[idx]
                with Image.open(path) as im:
                    full_real = im.convert('RGB')
                crop_real = full_real.crop(view)
                cw, ch = crop_real.size
                scale = 864
                ow, oh = (scale, round(scale*ch/cw/32)*32) if cw < ch else (round(scale*cw/ch/32)*32, scale)
                boxes = torch.tensor([a['bbox'] for a in annotations], dtype=torch.float32)
                boxes[:, 2:] += boxes[:, :2]
                x1, y1, x2, y2 = view
                boxes -= torch.tensor([x1, y1, x1, y1])
                target_real = dict(boxes=boxes,
                    small_sign=torch.tensor(view, dtype=torch.float32),
                    small_sign_in_all=torch.tensor(view)/torch.tensor([1200, 750]*2),
                    orig_size=torch.tensor([y2-y1, x2-x1]), size=torch.tensor([y2-y1, x2-x1]))
                crop_real, full_real, target_real = T.resize(crop_real, full_real, target_real, (ow, oh))
                crop_real, full_real, target_real = T.ToTensor()(crop_real, full_real, target_real)
                crop_real, full_real, target_real = T.Normalize([.485,.456,.406], [.229,.224,.225])(crop_real, full_real, target_real)
                self.assertTrue(torch.equal(crop_fast, crop_real))
                self.assertTrue(torch.equal(target_fast['boxes'], target_real['boxes']))

    def test_final_epoch_only_eval_and_calibration_benchmark(self):
        from types import SimpleNamespace
        class TinyEvalModel(nn.Module):
            def forward(self, samples, part, label):
                b = samples.tensors.shape[0]
                logits = torch.zeros(b, 2, 1)
                boxes = torch.tensor([[[.5,.5,.5,.5],[.5,.5,.4,.4]]]*b)
                return dict(pred_logits=logits, pred_boxes=boxes)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            img_path = root/'im.png'
            Image.new('RGB',(320,320),(10,20,30)).save(img_path)
            anns = [dict(id=i,bbox=[20,20,280,280],score=4.-i*.1,gt_flag=1) for i in range(10)]
            rec = dict(source_id=1,path=str(img_path),width=320,height=320,
                       views=[[0,0,320,320],[16,16,304,304],[32,32,288,288]],annotations=anns,split='dev')
            dev_loader = DataLoader(SpatialDataset(dict(records=[rec]),'dev'),batch_size=1,collate_fn=collate_fn)
            ckpt = root/'checkpoint.pth'
            atomic_torch_save(dict(ok=1), ckpt)
            args = SimpleNamespace(epochs=5, arm='A', seed=101, device='cpu', benchmark_dev_views=2)
            finish_epoch(TinyEvalModel(), dev_loader, args, root, ckpt, 0, dict(seconds=10.), 'cfg', 0.)
            ep0 = json.loads((root/'epoch-00.json').read_text())
            self.assertIsNone(ep0['dev'])
            self.assertEqual(ep0['dev_benchmark']['views'], 2)
            self.assertFalse((root/'predictions-00.json').exists())
            finish_epoch(TinyEvalModel(), dev_loader, args, root, ckpt, 4, dict(seconds=10.), 'cfg', 0.)
            ep4 = json.loads((root/'epoch-04.json').read_text())
            self.assertEqual(ep4['dev']['view_count'], 3)
            self.assertTrue((root/'predictions-04.json').exists())


if __name__ == '__main__':
    unittest.main()
