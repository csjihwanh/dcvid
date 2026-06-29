# Interactive viewer with a scrollable TIME slider.
# - Pick a scene.
# - Drag the "Frame" slider to scrub through time (per-frame point clouds).
# - Or switch to "Merged (all frames)" to see the full accumulated reconstruction.
# Built for VS Code over SSH: launch, then open the forwarded port.

import argparse
import glob
import os

import gradio as gr


def discover(folder):
    """Return {scene_name: {'frames': [glb...], 'merged': glb or None}}."""
    scenes = {}
    for work_dir in sorted(glob.glob(os.path.join(folder, "*"))):
        if not os.path.isdir(work_dir):
            continue
        frames = sorted(glob.glob(os.path.join(work_dir, "frames", "frame_*.glb")))
        if not frames:
            continue
        name = os.path.basename(work_dir)
        merged = os.path.join(work_dir, f"{name}.glb")
        scenes[name] = {"frames": frames, "merged": merged if os.path.exists(merged) else None}
    return scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="demo_outputs")
    ap.add_argument("--server-name", default="127.0.0.1")
    ap.add_argument("--server-port", type=int, default=7861)
    args = ap.parse_args()

    scenes = discover(args.folder)
    if not scenes:
        raise SystemExit(f"No per-frame GLBs found under {args.folder}. Run export_timeline.py first.")

    names = list(scenes.keys())

    def state_for(name):
        s = scenes[name]
        return s["frames"], s["merged"]

    def on_scene(name):
        frames, merged = state_for(name)
        return (
            gr.update(maximum=len(frames) - 1, value=0),
            frames[0],
            f"Frame 0 / {len(frames) - 1}",
        )

    def on_frame(name, idx, mode):
        frames, merged = state_for(name)
        idx = int(idx)
        if mode == "Merged (all frames)" and merged:
            return merged, f"Merged: all {len(frames)} frames"
        idx = max(0, min(idx, len(frames) - 1))
        return frames[idx], f"Frame {idx} / {len(frames) - 1}"

    with gr.Blocks(title="VGGT-Omega timeline viewer") as demo:
        gr.Markdown(
            "## VGGT-Ω timeline viewer\n"
            "Pick a scene, then **drag the Frame slider to scroll through time**. "
            "Switch mode to *Merged* to see all frames fused. Drag to rotate, scroll to zoom."
        )
        with gr.Row():
            scene_dd = gr.Dropdown(choices=names, value=names[0], label="Scene", scale=2)
            mode = gr.Radio(
                ["Single frame", "Merged (all frames)"], value="Single frame", label="Mode", scale=2
            )
        init_frames, _ = state_for(names[0])
        frame_slider = gr.Slider(
            minimum=0, maximum=len(init_frames) - 1, step=1, value=0, label="Frame (time)"
        )
        status = gr.Markdown(f"Frame 0 / {len(init_frames) - 1}")
        model = gr.Model3D(value=init_frames[0], height=720, zoom_speed=0.3, pan_speed=0.3)

        scene_dd.change(on_scene, inputs=scene_dd, outputs=[frame_slider, model, status])
        frame_slider.change(on_frame, inputs=[scene_dd, frame_slider, mode], outputs=[model, status])
        mode.change(on_frame, inputs=[scene_dd, frame_slider, mode], outputs=[model, status])

    demo.launch(server_name=args.server_name, server_port=args.server_port, show_error=True)


if __name__ == "__main__":
    main()
