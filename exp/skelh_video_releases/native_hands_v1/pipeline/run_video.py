"""Render a raw video with tracked HSMR, native wrist/palm motion and articulated SKEL fingers."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HSMR_PYTHON = '/data/zyq/venvs/hsmr_bytetrack_20261028/bin/python'
WHOLEBODY_PYTHON = '/data/zyq/conda_envs/mmpose/bin/python'
HAMER_PYTHON = '/data/zyq/venvs/hamer/bin/python'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dump(path, value):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(f.name, path)


def execute(argv, env=None, log=None):
    cmd = list(map(str, argv))
    if log:
        with log.open('a') as f:
            print('running', Path(cmd[0]).name, 'log', log, flush=True)
            subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run(cmd, env=env, check=True)


def stamps(paths):
    return {str(p):sha(p) for p in paths}


def committed_stage(run, name, dependency, names, work):
    path = run / 'stages' / name
    path.parent.mkdir(exist_ok=True)
    if path.is_dir():
        receipt = read(path/'receipt.json')
        if receipt['dependency'] != dependency or receipt['outputs'] != {k:sha(path/k) for k in names}:
            raise ValueError(f'{name} inputs or output checksum changed. Use a new --out-dir.')
        return path
    with tempfile.TemporaryDirectory(prefix=f'.{name}-', dir=path.parent) as staging:
        staged = Path(staging)/name
        staged.mkdir()
        work(staged)
        digest = {k:sha(staged/k) for k in names}
        dump(staged/'receipt.json', {'dependency':dependency, 'outputs':digest})
        staged.rename(path)
    return path


def require_source(run, raw, legacy):
    manifest = read(run/'state/manifest.json')
    source = Path(manifest['source']).resolve()
    if manifest['input_sha256'] != sha(raw) and manifest['normalized_sha256'] != sha(raw):
        raise ValueError('The observation run was generated from a different input video')
    if (source != (run/'input/source_30fps.mp4').resolve() or sha(source) != manifest['normalized_sha256']
            or any(manifest[k] != v for k,v in legacy.normalized_info(source).items())):
        raise ValueError('Normalized source, dimensions or timeline differ from observation manifest')
    for stage, names in [('01_hsmr',['hsmr_30fps.npy','targets_30fps.npz','detections.json']),
                         ('02_wholebody',['wholebody_30fps.npz']), ('03_hamer',['hamer_30fps.npz'])]:
        record = read(run/'state'/f'{stage}_DONE.json')
        for name in names:
            p = run/'cache'/name
            if record['outputs'].get(str(p)) != legacy.stamp(p):
                raise ValueError(f'Invalid {stage} provenance for {p}')
    return manifest, source


def streams(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)]))['streams']


def mux(silent, raw, out, n, legacy):
    audio = [s for s in streams(raw) if s['codec_type'] == 'audio']
    cmd = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-xerror','-n','-i',str(silent)]
    if audio:
        cmd.extend(['-i',str(raw),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k',
                    '-af','aresample=async=1:first_pts=0,apad','-t',f'{n/30:.9f}'])
    else:
        cmd.extend(['-map','0:v:0','-an','-c:v','copy'])
    execute([*cmd,'-map_metadata','-1','-movflags','+faststart',out])
    result = legacy.normalized_info(out)
    if result['frames'] != n or bool(audio) != any(s['codec_type']=='audio' for s in streams(out)):
        raise ValueError('Final media timeline/audio mismatch')
    execute(['ffmpeg','-nostdin','-v','error','-xerror','-i',out,'-f','null','-'])
    return dict(result, original_audio=bool(audio))


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('--out-dir', type=Path, help='New run directory; a unique directory is created automatically by default')
    p.add_argument('--observations-run', type=Path, help='Verified original run with 01/02/03 receipts')
    p.add_argument('--mediapipe-observations', type=Path, help='Same-source precomputed MediaPipe packet')
    p.add_argument('--no-mediapipe', action='store_true')
    p.add_argument('--mediapipe-model', type=Path, default=ROOT/'mediapipe/hand_landmarker.task')
    p.add_argument('--mediapipe-python', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--height', type=int, default=1280, help='Maximum rendered height (keeps input aspect ratio)')
    p.add_argument('--batch-size', type=int, default=12)
    p.add_argument('--hsmr-python', type=Path, default=Path(HSMR_PYTHON))
    p.add_argument('--wholebody-python', type=Path, default=Path(WHOLEBODY_PYTHON))
    p.add_argument('--hamer-python', type=Path, default=Path(HAMER_PYTHON))
    p.add_argument('--native-code', type=Path, default=ROOT/'native')
    p.add_argument('--skel-h-code', type=Path, default=Path('/home/zyq/SKEL-H-stage41'))
    p.add_argument('--project', type=Path, default=Path('/home/zyq/HSMR'))
    p.add_argument('--data-root', type=Path, default=Path('/data/zyq/HSMR'))
    p.add_argument('--tracking-code', type=Path,
                   default=Path('/home/zyq/bytetrack_runs/continuous_recovery_20261102_01/code'))
    p.add_argument('--recovery-config', type=Path, default=HERE/'tracker_defaults.json')
    p.add_argument('--model-assets', type=Path)
    p.add_argument('--asset-audit', type=Path)
    p.add_argument('--mano-right', type=Path)
    args = p.parse_args()
    if args.resume and args.out_dir is None:
        p.error('--resume requires an explicit --out-dir')
    if args.no_mediapipe and args.mediapipe_observations or not 1<=args.batch_size<=32 or args.gpu<0 or args.height<2:
        p.error('Invalid detector, GPU, render-height or batch-size options')
    return args


def choose_output(raw, requested, data_root):
    if requested is not None:
        return requested.resolve()
    parent = data_root.resolve()/'data_outputs/skel_h/videos'
    parent.mkdir(parents=True, exist_ok=True)
    stem = ''.join(c if c.isalnum() or c in '-_' else '_' for c in raw.stem)[:32] or 'video'
    return Path(tempfile.mkdtemp(prefix=stem+'-', dir=parent))


@contextmanager
def output_lock(run, resume):
    if not run.exists():
        run.mkdir(parents=True)
    elif not resume and any(run.iterdir()):
        raise FileExistsError('Choose a new --out-dir or use --resume on this run')
    with (run/'.controller.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(args):
    raw = args.video.resolve()
    if not raw.is_file():
        raise FileNotFoundError(raw)
    out = choose_output(raw, args.out_dir, args.data_root)
    print('Output directory:', out, flush=True)
    native = args.native_code.resolve()
    if not (native/'skel_hand_articulation/video_pipeline.py').is_file():
        raise FileNotFoundError(f'Native SKEL-H package missing under {native}')
    sys.path.insert(0, str(native))
    from skel_hand_articulation import video_pipeline as legacy
    legacy.check_binaries()
    archived = args.observations_run.resolve() if args.observations_run else out/'source_run'
    if archived == out or archived in out.parents or (args.observations_run and out in archived.parents):
        raise ValueError('Use an output directory separate from existing observations')
    assets = (args.model_assets or args.data_root/'data_inputs/body_models').resolve()
    audit = (args.asset_audit or args.data_root/'data_outputs/skel_h/topology_audit_v1.json').resolve()
    mano = (args.mano_right or args.project/'thirdparty/hamer/_DATA/data/mano/MANO_RIGHT.pkl').resolve()
    fitter = next((p for p in (ROOT/'solver/native_hand_fit.py',ROOT/'native/native_hand_fit.py') if p.is_file()), None)
    if not fitter:
        raise FileNotFoundError('Native arm solver is missing')
    paths = [fitter.parent, native, args.skel_h_code, args.tracking_code, args.project]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYOPENGL_PLATFORM='egl', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join(map(str,paths)), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    raw_digest = sha(raw)
    with output_lock(out,args.resume):
        logs=out/'logs'; logs.mkdir(exist_ok=True)
        mp_request = args.mediapipe_observations.resolve() if args.mediapipe_observations else None
        if not args.observations_run:
            command = [args.hsmr_python,'-m','skel_hand_articulation.video_pipeline', raw,'--out-dir',archived,
                       '--gpu',args.gpu,'--extract-only','--recovery-config',args.recovery_config.resolve(),
                       '--project',args.project,'--data-root',args.data_root,'--tracking-code',args.tracking_code,
                       '--hsmr-python',args.hsmr_python,'--wholebody-python',args.wholebody_python,
                       '--hamer-python',args.hamer_python]
            if (archived/'state/manifest.json').is_file(): command.append('--resume')
            execute(command,env,logs/'extract.log')
        manifest, source = require_source(archived,raw,legacy)
        cache=archived/'cache'
        bounds = [archived/'state'/f'{key}_DONE.json' for key in ('01_hsmr','02_wholebody','03_hamer')]
        common = dict(raw_sha256=raw_digest, source_sha256=manifest['normalized_sha256'],
                      receipts=stamps([archived/'state/manifest.json',*bounds]))
        mp_env = dict(env)
        mp_env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'mediapipe/deps'),env['PYTHONPATH']])
        detector=ROOT/'observation/detect_mediapipe.py'
        mode='off' if args.no_mediapipe else 'provided' if mp_request else 'live'
        if mode=='live':
            mp_python = args.mediapipe_python or args.hamer_python
            if not args.mediapipe_model.is_file() or not mp_python.is_file() or subprocess.run(
                    [mp_python,'-c','import cv2, mediapipe'],env=mp_env,stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL).returncode:
                mode='unavailable'
                print('MediaPipe runtime/model unavailable: using identity-checked native observations',flush=True)
            else:
                dep = dict(common, detector=stamps([detector,args.mediapipe_model]), python=str(mp_python))
                def detect(stage):
                    execute([mp_python,detector,'--video',source,'--wholebody',cache/'wholebody_30fps.npz',
                             '--model',args.mediapipe_model,'--out',stage/'mp_hands.npz'],mp_env,logs/'mediapipe.log')
                mp_request = committed_stage(out,'mediapipe',dep,['mp_hands.npz'],detect)/'mp_hands.npz'
        fusion=ROOT/'observation/hand_observations.py'
        dep=dict(common,tool=sha(fusion),mediapipe=mode,mp_sha256=sha(mp_request) if mp_request else None)
        def fuse(stage):
            cmd=[args.hsmr_python,fusion,'--wholebody',cache/'wholebody_30fps.npz','--hamer',cache/'hamer_30fps.npz',
                 '--targets',cache/'targets_30fps.npz','--out',stage/'hand_observations.npz']
            if mp_request: cmd.extend(['--mediapipe',mp_request])
            execute(cmd,env,logs/'observation.log')
        observation=committed_stage(out,'observations',dep,['hand_observations.npz'],fuse)/'hand_observations.npz'
        def gpu(script,args_,log):
            execute([args.hsmr_python,'-u',args.tracking_code/'tools/run_budgeted_inference.py',
                     '--lock',args.data_root/f'bytetrack_gpu{args.gpu}.lock','--minimum_free_gib',26,'--fraction','.35',
                     script,*args_],env,logs/log)
        model_code=list((native/'skel_hand_articulation').glob('*.py'))
        motion_dep=dict(common, code=stamps([fitter,HERE/'motion_worker.py',*model_code]),
                        inputs=stamps([observation,assets/'skel/skel_male.pkl',assets/'smplh/SMPLH_MALE.pkl',audit,mano]),
                        batch_size=args.batch_size)
        old_marker=archived/'state/04_motion_DONE.json'
        if old_marker.is_file(): motion_dep['baseline_receipt']=sha(old_marker)
        def fit(stage):
            gpu(HERE/'motion_worker.py',['--run',archived,'--observations',observation,'--assets',assets,'--audit',audit,
                '--mano-right',mano,'--batch-size',args.batch_size,'--out',stage],'motion.log')
        motion_stage=committed_stage(out,'motion',motion_dep,
                  ['skel_h_motion.npz','skel_h_motion.json','hand_diagnostics.npz'],fit)
        motion=motion_stage/'skel_h_motion.npz'
        render_dep=dict(common,motion=sha(motion),code=stamps([HERE/'render_worker.py',
                          native/'skel_hand_articulation/render_video.py']),height=args.height)
        def render(stage):
            gpu(HERE/'render_worker.py',['--motion',motion,'--video',source,'--assets',assets,'--audit',audit,
                '--height',args.height,'--batch-size',min(8,args.batch_size),'--out',stage/'silent.mp4'],'render.log')
        rendered=committed_stage(out,'render',render_dep,['silent.mp4'],render)/'silent.mp4'
        def finalize(stage):
            audio_source = raw
            if raw_digest == manifest['normalized_sha256'] and raw_digest != manifest['input_sha256']:
                original = Path(manifest['input'])
                if original.is_file() and sha(original) == manifest['input_sha256']:
                    audio_source = original
            info=mux(rendered,audio_source,stage/'skel_h_native.mp4',manifest['frames'],legacy)
            dump(stage/'validation.json', dict(info,media_input=str(raw),audio_source=str(audio_source),
                 observations_run=str(archived),mediapipe=mode,source_sha256=manifest['normalized_sha256'],
                 motion=read(motion_stage/'skel_h_motion.json')))
        final=committed_stage(out,'delivery',dict(common,silent=sha(rendered),mux=sha(Path(__file__))),
                              ['skel_h_native.mp4','validation.json'],finalize)
        public=out/'output';public.mkdir(exist_ok=True)
        files=[final/'skel_h_native.mp4', final/'validation.json', motion,
               motion_stage/'skel_h_motion.json',motion_stage/'hand_diagnostics.npz']
        for path in files:
            link=public/path.name
            if not link.exists(): os.link(path,link)
            elif not os.path.samefile(path,link): raise FileExistsError(link)
        print('Rendered',public/'skel_h_native.mp4', flush=True)


if __name__=='__main__':
    run(parse())
