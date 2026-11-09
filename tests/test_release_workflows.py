"""CPU integration checks for release entrypoints and data/checkpoint compatibility."""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module_at(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class EntrypointTests(unittest.TestCase):
    def test_backend_recipes_compose(self):
        import numpy as np
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        for name, fn in {'mult': lambda *v: np.prod(v).tolist(), 'add': lambda *v: sum(v),
                         'div': lambda a,b:a/b, 'intdiv':lambda a,b:a//b,
                         'ifelse': lambda c,a,b='':a if c else b}.items():
            OmegaConf.register_new_resolver(name, fn, replace=True)
        for script in ('pretrain_hand.sh','pretrain_latent.sh','pretrain_action_free.sh','finetune_g1.sh','finetune_example_embodiment.sh'):
            for backend in ('fsdp2','zero3'):
                with self.subTest(script=script, backend=backend):
                    command = subprocess.check_output(['bash', 'scripts/train/'+script, '--backend', backend], cwd=ROOT,
                        env=dict(os.environ,DRY_RUN='1'), text=True)
                    args=shlex.split(command)
                    overrides=args[args.index('groot.vla.experiment.experiment')+1:]
                    with initialize_config_dir(config_dir=str(ROOT/'groot/vla/configs'),version_base=None):
                        cfg=compose(config_name='conf',overrides=overrides)
                    for field in ('training_args','train_dataset','model','data_collator'):
                        OmegaConf.to_container(cfg[field],resolve=True)
                    g1=script.startswith('finetune_')
                    example=script=='finetune_example_embodiment.sh'
                    self.assertEqual(cfg.training_args.learning_rate,1e-5 if g1 else 3e-5)
                    self.assertEqual(cfg.training_args.warmup_ratio,0.05 if g1 else 0.03)
                    self.assertEqual(cfg.training_args.weight_decay,1e-5 if g1 else 0.01)
                    self.assertEqual(cfg.training_args.max_steps,20000 if example else 40000 if g1 else 50000)
                    self.assertEqual(cfg.training_args.save_steps,2000)
                    self.assertEqual(cfg.training_backend,'deepspeed' if backend=='zero3' else 'fsdp2')
                    self.assertEqual(cfg.training_patches.compile_attention,backend=='fsdp2')
                    self.assertEqual(cfg.training_patches.compile_mode,'reduce-overhead' if backend=='fsdp2' else 'default')
                    self.assertEqual(cfg.training_args.deepspeed,'groot/vla/configs/deepspeed/zero3.json' if backend=='zero3' else '')
                    self.assertEqual(cfg.max_state_dim,8 if example else 45 if g1 else 1)
                    self.assertEqual(cfg.max_action_dim,8 if example else 80 if g1 else 48 if 'hand' in script else 32)
                    self.assertEqual(cfg.action_free,script=='pretrain_action_free.sh')
                    self.assertEqual(cfg.train_architecture,'full')

    def test_training_backend_defaults_and_validation(self):
        env = dict(os.environ, DRY_RUN='1')
        env.pop('BACKEND', None)
        for script in ('pretrain_hand.sh', 'pretrain_latent.sh', 'pretrain_action_free.sh', 'finetune_g1.sh', 'finetune_example_embodiment.sh'):
            command = ['bash', 'scripts/train/' + script]
            with self.subTest(script=script):
                args = shlex.split(subprocess.check_output(command, cwd=ROOT, env=env, text=True))
                expected = 'deepspeed' if script.startswith('finetune_') else 'fsdp2'
                self.assertIn('training_backend=' + expected, args)
                # Explicit CLI selection wins over the environment; Hydra overrides survive.
                args = shlex.split(subprocess.check_output(command + ['--backend=fsdp2', 'max_steps=7'],
                    cwd=ROOT, env=dict(env, BACKEND='zero3'), text=True))
                self.assertIn('training_backend=fsdp2', args)
                self.assertEqual(args[-1], 'max_steps=7')
                for invalid in (['--backend'], ['--backend', 'invalid']):
                    result = subprocess.run(command + invalid, cwd=ROOT, env=env,
                        capture_output=True, text=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn('--backend', result.stderr)

    def test_standalone_training_slurm_reentry(self):
        # Slurm executes a spool copy, outside the checkout. Mock only srun and
        # the Python process to exercise real launch/reentry without a GPU job.
        with tempfile.TemporaryDirectory() as td:
            scratch = Path(td)
            bin_dir = scratch / 'bin'
            bin_dir.mkdir()
            srun = bin_dir / 'srun'
            srun.write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
                'printf "%s\\n" "$@" > "$MOCK_SRUN_ARGS"\n'
                'while [[ "$1" == --* ]]; do shift; done\n'
                'export SLURM_NODEID="$MOCK_NODE_RANK"\nexec "$@"\n')
            python = bin_dir / 'record-python'
            python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
            srun.chmod(0o755)
            python.chmod(0o755)
            for script in ('pretrain_hand.sh', 'pretrain_latent.sh', 'pretrain_action_free.sh', 'finetune_g1.sh', 'finetune_example_embodiment.sh'):
                with self.subTest(script=script):
                    spool = scratch / 'slurm_script'
                    spool.write_bytes((ROOT / 'scripts/train' / script).read_bytes())
                    self.assertNotIn('_launch.sh', spool.read_text())
                    g1 = script.startswith('finetune_')
                    backend = 'fsdp2' if g1 else 'zero3'
                    rank = '0' if g1 else '2'
                    env = {k: v for k, v in os.environ.items() if not k.startswith('SLURM_')}
                    for key in ('NODE_RANK', 'NNODES', 'REPO_ROOT'):
                        env.pop(key, None)
                    env.update(DRY_RUN='0', BACKEND='zero3' if g1 else 'fsdp2',
                        SLURM_SUBMIT_DIR=str(ROOT), SLURM_JOB_ID='release-test',
                        SLURM_NNODES='1' if g1 else '4', GPUS_PER_NODE='8',
                        MASTER_ADDR='127.0.0.1', MASTER_PORT='29500',
                        PYTHON=str(python), PATH=str(bin_dir) + os.pathsep + os.environ['PATH'],
                        MOCK_SRUN_ARGS=str(scratch / 'srun-args'), MOCK_NODE_RANK=rank,
                        OUTPUT_DIR=str(scratch / 'output'), WE_DREAM_CACHE_DIR=str(scratch / 'cache'))
                    args = subprocess.check_output(['bash', str(spool), '--backend', backend, 'max_steps=7'],
                        cwd=scratch, env=env, text=True).splitlines()
                    self.assertIn('training_backend=' + ('fsdp2' if g1 else 'deepspeed'), args)
                    self.assertIn('--node_rank=' + rank, args)
                    self.assertEqual(args[-1], 'max_steps=7')
                    launched = (scratch / 'srun-args').read_text().splitlines()
                    self.assertIn('scripts/train/' + script, launched)
                    self.assertIn('--worker', launched)

    def test_checkpoint_targets_migrate_but_custom_targets_do_not(self):
        from groot.vla.utils.config_compat import normalize_model_targets
        original={'_target_':'groot.vla.model.archived.base_vla.VLA',
                  'config': {'_target_':'groot.vla.model.archived.action_head.wan_flow_matching_action_tf.WANPolicyHead'},
                  'collator': {'_target_':'groot.vla.model.archived.transform.archived_cotrain.DefaultDataCollator'},
                  'custom': {'_target_':'other_project.Policy'}, 'tag':'dream_pretrain_egodex'}
        result=normalize_model_targets(original)
        self.assertEqual(result['_target_'],'groot.vla.model.we_dream.base_vla.VLA')
        self.assertIn('we_dream_cotrain', result['collator']['_target_'])
        self.assertEqual(result['custom'],original['custom'])
        self.assertEqual(result['tag'],original['tag'])
        self.assertIn('.archived.', original['_target_'])

    def test_server_presets_and_neck_default(self):
        for mode in ('rtc-fp8','fp8','bf16'):
            args=shlex.split(subprocess.check_output(['bash','scripts/serve/serve.sh',mode],cwd=ROOT,
                env=dict(os.environ,DRY_RUN='1'),text=True))
            self.assertIn('--include-neck',args)
            self.assertEqual('--fp8' in args,mode!='bf16')
            self.assertIn('RTC_STRIDE1='+('1' if mode=='rtc-fp8' else '0'),args)
        # Parse the real RTC client with no control stack installed; inspect observation mode too.
        sys.path.insert(0,str(ROOT/'scripts/serve'))
        rtc=module_at('release_rtc_client','scripts/serve/g1_sonic_client_rtc.py')
        import numpy as np
        client=object.__new__(rtc.RTCTokenPolicyClient)
        self.assertEqual(rtc.POLICY_IMAGE_RESOLUTION,(672,384))
        client._include_neck=True
        client._prompt='test'
        client._session_id='test-session'
        client._d=10; client._s=12; client._gw=5.0; client._mask_schedule='exponential'
        obs=client._build_obs(np.zeros((2,8,8,3),np.uint8),np.zeros(29),np.zeros(14),np.array([0.1,0.2]),True)
        self.assertTrue(obs['action_only_inference'])
        self.assertFalse(obs['action_attend_to_noisy_video'])
        self.assertEqual(obs['execution_horizon'],12)
        np.testing.assert_allclose(obs['observation/neck'],[0.1,0.2])


class ExportTests(unittest.TestCase):
    def test_dcp_export_preserves_metadata_and_scalar_shape(self):
        import torch
        import torch.distributed.checkpoint as dcp
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory() as td:
            source=Path(td)/'source'; target=Path(td)/'exported'
            (source/'experiment_cfg').mkdir(parents=True)
            (source/'config.json').write_text('{"model_type":"vla"}')
            (source/'experiment_cfg/conf.yaml').write_text('max_action_dim: 80\n')
            (source/'experiment_cfg/metadata.json').write_text('{"test":"normalization"}')
            (source/'fsdp2_export_meta.json').write_text('{"promoted_scalar_params":["scale"]}')
            weights={'weight':torch.arange(12,dtype=torch.float32).reshape(3,4),'scale':torch.tensor([2.0])}
            dcp.save({'model':weights},checkpoint_id=source/'model_dcp')
            result=subprocess.run([sys.executable,'scripts/tools/export_fsdp2_dcp_to_hf.py',
                '--checkpoint-dir',str(source),'--output-dir',str(target),'--dtype','keep'],
                cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            self.assertEqual((target/'experiment_cfg/metadata.json').read_bytes(),(source/'experiment_cfg/metadata.json').read_bytes())
            index=json.loads((target/'model.safetensors.index.json').read_text())
            loaded={}
            for name in set(index['weight_map'].values()):loaded.update(load_file(target/name))
            torch.testing.assert_close(loaded['weight'],weights['weight'],rtol=0,atol=0)
            self.assertEqual(loaded['scale'].ndim,0)
            self.assertEqual(loaded['scale'].item(),2.0)


class DataTests(unittest.TestCase):
    def test_g1_shuffle_gear_and_reader(self):
        import cv2
        import numpy as np
        import pandas as pd
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); raw=root/'raw'; out=root/'gear'
            for ep in range(3):
                path=raw/'demonstration_test'/f'episode_{ep}'
                (path/'color').mkdir(parents=True)
                frames=[]
                for t in range(6):
                    cv2.imwrite(str(path/'color'/f'frame_{t:06d}.jpg'),np.full((33,48,3),40+ep*60,np.uint8))
                    frames.append({'timestamp':int(t/30*1e9),'image':f'color/frame_{t:06d}.jpg',
                        'states':{'qpos':[float(ep)]*29,'hand_joints':[0.1]*14,'neck':[0.2,-0.3]},
                        'actions':{'hand_joints':[0.4]*14,'neck':[0.5,-0.6],'token':[0.0625]*64}})
                (path/'data.json').write_text(json.dumps(frames))
            def run(*args):
                result=subprocess.run([sys.executable,*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            run('scripts/data/convert_g1_sonic_to_lerobot.py','--input-dir',str(raw),'--output-root',str(out),
                '--include-neck','--shuffle-seed','42','--train-ratio','1','--val-ratio','0','--test-ratio','0')
            order=json.loads((out/'meta/episode_order.json').read_text())
            self.assertEqual(order['shuffle_seed'],42)
            self.assertNotEqual([x['source'] for x in order['episodes']],sorted(x['source'] for x in order['episodes']))
            for record in order['episodes']:
                ep=record['episode_index']; source=int(record['source'].rsplit('_',1)[-1])
                self.assertFalse(Path(record['source']).is_absolute())
                df=pd.read_parquet(out/f'data/chunk-000/episode_{ep:06d}.parquet')
                self.assertEqual(df['episode_index'].tolist(),[ep]*6)
                self.assertEqual(df['observation.state'][0][0],float(source))
                np.testing.assert_allclose(df['action'][0][14:16],[0.5,-0.6])
                cap=cv2.VideoCapture(str(out/f'videos/chunk-000/observation.images.head/episode_{ep:06d}.mp4'))
                ok,image=cap.read();cap.release();self.assertTrue(ok)
                self.assertEqual(image.shape[:2],(48,48))
                self.assertLess(abs(float(image[:30].mean())-(40+source*60)),5)
            run('scripts/data/convert_lerobot_to_gear.py','--dataset-path',str(out),'--embodiment-tag','g1_sonic_neck',
                '--state-keys','{"qpos":[0,29],"hand_joints":[29,43],"neck":[43,45]}',
                '--action-keys','{"hand_joints":[0,14],"neck":[14,16],"token":[16,80]}','--task-key','annotation.task')
            reader=module_at('release_reader','examples/read_prepared_dataset.py')
            sample=reader.inspect(out,45,80)
            self.assertEqual(sample['action'],[6,80])
            with self.assertRaises(ValueError):reader.inspect(out,44,80)
            import shutil
            tasks=root/'tasks';tasks.mkdir()
            shutil.copytree(out,tasks/'task_a')
            merged=root/'merged'
            run('scripts/data/merge_lerobot_multitask.py','--input-root',str(tasks),'--output-root',str(merged),
                '--ordering','stratified','--seed','42','--video-mode','copy')
            manifest=json.loads((merged/'meta/merge_manifest.json').read_text())
            self.assertFalse(Path(manifest['input_root']).is_absolute())
            self.assertEqual((merged/manifest['input_root']).resolve(),tasks.resolve())
            self.assertEqual(manifest['input_root_relative_to'],'dataset_root')
            self.assertEqual(reader.inspect(merged,45,80)['action'],[6,80])

    def test_lam_pair_preprocess_and_checkpoint(self):
        import cv2
        import numpy as np
        import torch
        sample=module_at('release_lam_sample','examples/extract_latent_pair.py')
        sys.path.insert(0,str(ROOT/'external/lam_project'))
        from lam.modules import LatentActionModel
        model=LatentActionModel(3,16,32,16,1,1,2).eval()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            # Constant BGR input catches channel order and normalization errors.
            frame=np.zeros((60,120,3),np.uint8);frame[:]=[10,20,30]
            cv2.imwrite(str(root/'frame.png'),frame)
            processed=sample.preprocess_image(root/'frame.png')
            self.assertEqual(processed.shape,(240,320,3))
            np.testing.assert_allclose(processed[0,0],[30/255,20/255,10/255],rtol=1e-6)
            checkpoint=root/'tiny.ckpt'
            torch.save({'hyper_parameters':{'lam_model_dim':16,'lam_latent_dim':32,'lam_enc_blocks':1,'lam_dec_blocks':1,'lam_num_heads':2},
                        'state_dict':{'lam.'+k:v for k,v in model.state_dict().items()}},checkpoint)
            loaded=sample.load_lam(checkpoint,'cpu')
            pair=torch.from_numpy(np.stack([processed,processed])[None])
            with torch.inference_mode():
                a=model.encode(pair)['z_mu'];b=loaded.encode(pair)['z_mu']
            self.assertEqual(tuple(b.shape),(1,32))
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            output=root/'latent.npy'
            result=subprocess.run([sys.executable,'examples/extract_latent_pair.py','--frame0',str(root/'frame.png'),
                '--frame1',str(root/'frame.png'),'--checkpoint',str(checkpoint),'--output',str(output),'--device','cpu'],
                cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            np.testing.assert_array_equal(np.load(output),b.numpy().reshape(32))


if __name__=='__main__':unittest.main()
