# Minimal interactive 3D viewer for the exported GLB files.
# Designed for VS Code over SSH: launch this, then open the forwarded port.

import argparse
import glob
import os

import gradio as gr


def find_glbs(folder):
    return sorted(glob.glob(os.path.join(folder, "**", "*.glb"), recursive=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="demo_outputs", help="Folder to scan for .glb files.")
    ap.add_argument("--server-name", default="127.0.0.1")
    ap.add_argument("--server-port", type=int, default=7860)
    args = ap.parse_args()

    glbs = find_glbs(args.folder)
    if not glbs:
        raise SystemExit(f"No .glb files found under {args.folder}")

    with gr.Blocks(title="VGGT-Omega GLB Viewer") as demo:
        gr.Markdown("## VGGT-Ω reconstruction viewer\nPick a scene, then drag to rotate, scroll to zoom.")
        dropdown = gr.Dropdown(choices=glbs, value=glbs[0], label="Scene (.glb)")
        model = gr.Model3D(value=glbs[0], height=720, zoom_speed=0.3, pan_speed=0.3)
        dropdown.change(fn=lambda p: p, inputs=dropdown, outputs=model)

    demo.launch(server_name=args.server_name, server_port=args.server_port, show_error=True)


if __name__ == "__main__":
    main()
