"""Use the native full-body renderer while suppressing phalanges without a trusted hand pose."""
import numpy as np
from skel_hand_articulation import render_video


def main():
    native_vertices = render_video.iter_vertices
    def vertices(model, data, device, batch_size):
        joint = model.bone_fingers.detach().cpu().numpy() // 15
        ids = model.bone_ids.detach().cpu().numpy()
        fingers = [ids[joint == side] for side in range(2)]
        for i, verts in enumerate(native_vertices(model, data, device, batch_size)):
            if verts is not None:
                for side in np.flatnonzero(~data['hand_valid'][i]):
                    # Each phalanx is a disconnected native mesh, so collapsing its own
                    # triangles removes its area without moving the wrist, palm or forearm.
                    vertices = fingers[side]
                    verts[vertices] = verts[vertices[0]].copy()
            yield verts
    render_video.iter_vertices = vertices
    render_video.main()


if __name__ == '__main__':
    main()
