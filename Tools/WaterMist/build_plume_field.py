"""Recover the visible white plume and its clear-water colour estimate in splat space."""
import argparse
import struct
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def build(frame, matrix, output):
    root = Path(__file__).resolve().parents[2]
    resources = root / "Assets/Resources/TrajectoryFlowNet"
    data = np.load(root / "Tools/TrajectoryFlowNetJst/artifacts/pinoc_20261204/jst_splats_depth_semantic.npz")
    points = data["positions"]
    image = cv2.imread(str(frame))
    height, width = image.shape[:2]
    clip = np.c_[points, np.ones(len(points))] @ np.loadtxt(matrix).T
    uv = clip[:, :2] / clip[:, 3:4]
    x, y = ((uv + 1) * [width / 2, -height / 2] + [0, height]).astype(int).T
    visible = (abs(uv) < 1).all(axis=1) & (clip[:, 3] > 0)
    x, y = x.clip(0, width-1), y.clip(0, height-1)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    components = cv2.connectedComponents(cv2.inRange(hsv, (82, 0, 201), (102, 132, 255)))[1]
    impact = np.fromfile(resources / "jst_static_mist_mask.bytes", np.uint8, offset=16) > 0
    votes = np.bincount(components[y[impact & visible], x[impact & visible]])
    region = (components == (votes[1:].argmax()+1)).astype(np.uint8)
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    # The bright plume lies on the front waterfall depth layer. Exclude banks,
    # reflected streaks, and large background splats sharing the same pixels.
    depth = np.linalg.norm(points, axis=1)
    lower, upper = np.quantile(depth[impact], [.02, .98])
    rgb = data["colours"]
    keep = visible & (distance[y,x] > 0) & (depth >= lower-.2) & (depth <= upper+.65)
    keep &= (rgb[:,2] > .66) & (rgb[:,0] > .37) & (rgb[:,2] > rgb[:,0]) & (data["support"] < .17)
    ids = np.flatnonzero(keep)
    if len(ids) < 200:
        raise ValueError("no visible plume support")
    # Estimate the clear-water appearance from adjoining blue water pixels.
    clear = (hsv[:,:,0] >= 88) & (hsv[:,:,0] <= 104) & (hsv[:,:,1] > 150) & (region == 0)
    cy, cx = np.nonzero(clear)
    _, near = cKDTree(np.c_[cx,cy]).query(np.c_[x[ids],y[ids]], k=24)
    clean = np.median(image[cy[near],cx[near],::-1], axis=1)
    ratio = np.clip(clean / np.maximum(image[y[ids],x[ids],::-1],1), .2, 1)
    ratio = 1 + .8 * (ratio-1) * np.clip(distance[y[ids],x[ids]] / 3,0,1)[:,None]
    colors = np.round(255*ratio).astype(np.uint32)
    records = np.c_[ids, colors[:,0] + (colors[:,1]<<8) + (colors[:,2]<<16) + (1<<24)].astype('<u4')

    raw = (resources / "jst_whitewater_field.bytes").read_bytes()
    _, _, nx, ny, nz, _, *bounds = struct.unpack_from("<8s5i8f", raw)
    dims = np.array([nx,ny,nz])
    lo, hi = np.array(bounds[:3]), np.array(bounds[3:6])
    h = (hi-lo)/(dims-1)
    grid = np.indices(dims).reshape(3,-1).T*h + lo
    near_plume = cKDTree(points[ids]).query(grid)[0].reshape(dims)
    solids = (~keep) & (data["labels"] == 0) & ((points >= lo-.15)&(points <= hi+.15)).all(axis=1)
    solid_distance = cKDTree(points[solids]).query(grid)[0].reshape(dims)
    # Open the air supported by the observed plume. Stop at the first solid layer.
    air = (near_plume < .13) & (solid_distance+.018 > near_plume)
    support = np.exp(-.5*(near_plume/.065)**2)*air
    # Injection follows the lower surface of each measured mist column.
    base = np.argmax(support > .24, axis=1)
    dy = np.arange(ny)[None,:,None] - base[:,None,:]
    source = gaussian_filter(support*np.exp(-.5*(dy/1.4)**2), .65)*air
    source /= max(source.max(),1e-6)
    with output.open("wb") as f:
        f.write(struct.pack("<8s5I", b"JSTPLM1",len(points),len(ids),nx,ny,nz))
        f.write(records.tobytes())
        f.write(air.astype('u1').tobytes())
        f.write(source.astype('<f4').tobytes())
    print("plume splats, air cells, source cells:",len(ids),air.sum(),(source>.12).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("frame","matrix","output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    build(args.frame,args.matrix,args.output)
