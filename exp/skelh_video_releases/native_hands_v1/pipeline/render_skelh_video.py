"""Single-video entry point for the installed native SKEL-H overlay."""
from pathlib import Path
import os
import runpy


def report_coverage(out, read_json, write_json):
    public = out / 'output'
    delivery = read_json(public / 'validation.json')
    observations = Path(delivery['observations_run'])
    tracking = read_json(observations / 'state/01_hsmr_DONE.json')['validation']
    motion = delivery['motion']
    tracked, total = tracking['valid_frames'], tracking['frames']
    gap = max(tracking['invalid_intervals'], key=lambda item: item['frames'], default=None)
    coverage = {key: tracking[key] for key in ('target_id', 'frames', 'valid_frames', 'invalid_frames',
                                               'target_valid_ratio', 'verified_recoveries')}
    coverage.update(source_sha256=delivery['source_sha256'], longest_untracked_interval=gap,
                    left_hand_frames=motion['fit_left'], right_hand_frames=motion['fit_right'],
                    both_hands_frames=motion['fit_both'])
    output = public / 'target_coverage.json'
    if not output.is_file() or read_json(output) != coverage:
        write_json(output, coverage)
    print(f"Tracked target ID {coverage['target_id']} in {tracked}/{total} frames "
          f"({coverage['target_valid_ratio']:.1%}). Hand fits on tracked frames: "
          f"left {motion['fit_left']}/{tracked}, right {motion['fit_right']}/{tracked}.", flush=True)
    if gap:
        print(f"{coverage['invalid_frames']} frames retain the source image without a skeleton. "
              f"Longest untracked interval: F{gap['start_frame']}–F{gap['end_frame']} "
              f"({gap['frames']} frames).", flush=True)


def main():
    here = Path(__file__).resolve().parent
    local = here if (here / 'run_video.py').is_file() else here / 'skelh_video_runtime' / 'pipeline'
    controller = Path(os.environ.get('SKELH_VIDEO_RUNTIME', local.parent)) / 'pipeline' / 'run_video.py'
    api = runpy.run_path(str(controller))
    args = api['parse']()
    if args.out_dir is None and args.video.is_file():
        args.out_dir = api['choose_output'](args.video, None, args.data_root)
    api['run'](args)
    report_coverage(args.out_dir.resolve(), api['read'], api['dump'])


if __name__ == '__main__':
    main()
