import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from combustion_vision.flame_pipeline import run_flame_pipeline


def main():
    parser = argparse.ArgumentParser(description="Run particle and flame association pipeline.")
    parser.add_argument("--dataset", default=None, help="Dataset folder under data/, or a direct image folder path.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N images.")
    parser.add_argument("--min-area", type=int, default=None, help="Minimum connected-component area to keep.")
    parser.add_argument("--gray-min", type=int, default=None, help="Minimum gray value for flame candidates.")
    parser.add_argument("--rim-kernel", type=int, default=None, help="Top-hat structuring element size for flame-front (bright rim) detection.")
    parser.add_argument("--rim-thresh", type=int, default=None, help="Top-hat response threshold for flame-front detection.")
    parser.add_argument("--flow-mag-thresh", type=float, default=None, help="Optical-flow magnitude threshold for moving flame candidates.")
    parser.add_argument("--detach-dist", type=float, default=None, help="Distance below which a splash particle is treated as not detached.")
    parser.add_argument("--solid-dist", type=float, default=None, help="Distance below which flame is treated as solid-body flame interference.")
    parser.add_argument("--assign-dist", type=float, default=None, help="Maximum distance for assigning flame pixels to a particle.")
    parser.add_argument("--flow-scale", type=float, default=None, help="Downsample ratio used for optical-flow calculation.")
    parser.add_argument("--no-diag", action="store_true", help="Do not save per-frame diagnostic mosaics.")
    parser.add_argument("--flame-image-dir", default=None, help="Directory for flame detection images (e.g. data/图片1_flat_enhanced). Particles are always detected on the main dataset images.")
    parser.add_argument("--particle-masks-json", default=None, help="masks.json from the upstream YOLO-seg+tracking project. Particle masks and stable IDs are read from here instead of local YOLO+SAM.")
    parser.add_argument("--no-flame-sam", action="store_true", help="Disable SAM refinement for flame candidates (ablation A).")
    parser.add_argument("--no-temporal", action="store_true", help="Disable temporal flame-mask constraints (ablations A/B).")
    parser.add_argument("--output-dir", default=None, help="Write this run directly to an explicit directory instead of output/<dataset>/runN.")
    parser.add_argument("--use-gt-as-input", action="store_true", help="Use GT masks to guide SAM. Never enable this for quantitative evaluation.")
    args = parser.parse_args()
    run_flame_pipeline(
        dataset=args.dataset,
        limit=args.limit,
        min_area=args.min_area,
        gray_min=args.gray_min,
        rim_kernel=args.rim_kernel,
        rim_thresh=args.rim_thresh,
        flow_mag_thresh=args.flow_mag_thresh,
        detach_dist=args.detach_dist,
        solid_dist=args.solid_dist,
        assign_dist=args.assign_dist,
        flow_scale=args.flow_scale,
        save_diag=not args.no_diag,
        flame_image_dir=args.flame_image_dir,
        particle_masks_json=args.particle_masks_json,
        use_flame_sam=not args.no_flame_sam,
        use_temporal_constraint=not args.no_temporal,
        output_dir=args.output_dir,
        use_gt_as_input=args.use_gt_as_input,
    )


if __name__ == "__main__":
    main()
