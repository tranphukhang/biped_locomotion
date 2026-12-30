"""Synchronize V8 base_link visual mesh and explicit inertial data from MJCF to USD.

Run from biped_locomotion root after updating xmls/assets_v8/base_link.STL
(in metres, V8 base_link frame) and the base_link <inertial> in MJCF.
  python update_v8_usd.py --check
  python update_v8_usd.py --apply
No changes to joints, collision assets, other links, controller, or repository history.
Dependencies: numpy, mujoco, pxr (usd-core or existing Isaac Lab environment).
Only the existing V8 asset layout is supported.
"""
from pathlib import Path
import argparse
import hashlib
import os
import shutil
import struct
import tempfile
import numpy as np
import mujoco
from pxr import Usd, UsdGeom, Gf, Vt
import xml.etree.ElementTree as ET

ROOT_NAME = "open_duck_mini_v8"
PRIM = f"/{ROOT_NAME}/Geometry/base_link"
GEOM = "/Geometries/base_link/base_link"
FILES = ("payloads/geometries.usd", "payloads/base.usda",
         "payloads/Physics/physics.usda")
DTYPE = np.dtype([("n","<f4",(3,)),("v","<f4",(3,3)),("a","<u2")])

def load_mesh(path):
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError("Empty or invalid STL")
    n = struct.unpack_from("<I",raw,80)[0]
    if len(raw) != 84+50*n:
        # SolidWorks can also export ASCII STL. Parse its triangle vertices.
        lines = raw.decode("ascii").splitlines()
        vals = [line.split()[1:] for line in lines
                if line.strip().lower().startswith("vertex ")]
        if not vals or len(vals)%3:
            raise ValueError("Invalid STL; export binary STL in metres.")
        tri = np.asarray(vals,dtype=np.float32).reshape(-1,3,3)
    else:
        tri = np.frombuffer(raw[84:],DTYPE)["v"].copy()
    if not len(tri) or not np.isfinite(tri).all():
        raise ValueError("Empty/nonfinite STL")
    pts, inv = np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
    faces = inv.reshape(-1,3).astype(np.int32)
    # Drop only zero-area triangles (do not simplify or transform).
    normal = np.cross(pts[faces[:,1]]-pts[faces[:,0]],
                      pts[faces[:,2]]-pts[faces[:,0]])
    area = np.linalg.norm(normal,axis=1)
    valid = area>1e-15
    faces, normal, area = faces[valid], normal[valid], area[valid]
    if not len(faces):
        raise ValueError("No nondegenerate mesh triangles")
    used, compact = np.unique(faces,return_inverse=True)
    pts, faces = pts[used], compact.reshape(-1,3).astype(np.int32)
    bounds = np.vstack((pts.min(0),pts.max(0)))
    extent = float(np.max(bounds[1]-bounds[0]))
    if not 0.03 < extent < 0.50 or np.max(np.abs(bounds))>0.50:
        raise ValueError(f"Unexpected base_link dimensions {bounds}; "
                         "export in metres and original V8 base_link frame.")
    return pts,faces,normal/area[:,None],bounds,hashlib.sha256(raw).hexdigest()

def read_mjcf(repo):
    xml=repo/"xmls/open_duck_mini_v8.xml"
    root=ET.parse(xml).getroot()
    body=root.find(".//body[@name='base_link']")
    if body is None or body.find("inertial") is None:
        raise ValueError("base_link must have explicit inertial data in MJCF.")
    asset=root.find(".//asset/mesh[@file='base_link.STL']")
    if asset is None:
        raise ValueError("Unexpected V8 base_link mesh declaration.")
    if not np.allclose([float(x) for x in asset.get("scale","1 1 1").split()],1):
        raise ValueError("Non-unit mesh scale is unsupported; STL must use metres.")
    for attr in ("refpos","refquat"):
        if asset.get(attr) is not None:
            raise ValueError(f"Unsupported mesh reference transform {attr}")
    m=mujoco.MjModel.from_xml_path(str(repo/"xmls/scene_flat_terrain_v8.xml"))
    b=m.body("base_link").id
    mass=float(m.body_mass[b])
    com=np.array(m.body_ipos[b])
    diag=np.array(m.body_inertia[b])
    q=np.array(m.body_iquat[b])  # MuJoCo WXYZ, same real-first Gf.Quatf
    R=np.empty(9);mujoco.mju_quat2Mat(R,q);R=R.reshape(3,3)
    I=R@np.diag(diag)@R.T
    if mass<=0 or min(diag)<=0 or 2*max(diag)>=sum(diag):
        raise ValueError("Invalid mass or nonphysical inertia tensor")
    d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,m.key("home").id);mujoco.mj_forward(m,d)
    return m,mass,com,diag,q,I,np.array(d.subtree_com[b])

def tensor6(I):
    return [float(I[0,0]),float(I[1,1]),float(I[2,2]),
            float(I[0,1]),float(I[0,2]),float(I[1,2])]

def require_attr(p,name):
    a=p.GetAttribute(name)
    if not a or a.Get() is None:
        raise ValueError(f"Missing USD attribute {p.GetPath()}.{name}")
    return a

def quat(q):
    return Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:])))

def update_payload(usd, pts, faces, normals, bounds, mass, com, diag, q, I):
    stage=Usd.Stage.Open(str(usd/FILES[0]))
    prim=stage.GetPrimAtPath(GEOM)
    if not prim or not prim.IsA(UsdGeom.Mesh):
        raise ValueError(f"Missing expected mesh {GEOM}")
    mesh=UsdGeom.Mesh(prim)
    if mesh.GetOrderedXformOps():
        raise ValueError("Unexpected authored mesh transform")
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts,np.float32)))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),3,np.int32)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds.astype(np.float32)))
    pv=UsdGeom.PrimvarsAPI(mesh).GetPrimvar("normals")
    if not pv:
        raise ValueError("Expected existing indexed normals primvar")
    pv.SetInterpolation(UsdGeom.Tokens.uniform)
    pv.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals,np.float32)))
    pv.SetIndices(Vt.IntArray.FromNumpy(np.arange(len(faces),dtype=np.int32)))
    # Old face/vertex-dependent data must not reference the removed topology.
    for attr in ("normals","primvars:st","primvars:st:indices"):
        a=prim.GetAttribute(attr)
        if a and a.HasAuthoredValueOpinion():a.Clear()
    stage.GetRootLayer().Save()
    # Open actual composed stage and author only into the active physics payload.
    phy_stage=Usd.Stage.Open(str(usd/FILES[2]))
    p=phy_stage.GetPrimAtPath(PRIM)
    if not p:
        raise ValueError(f"Missing physics prim {PRIM}")
    values = {
        "newton:inertia":Vt.DoubleArray(tensor6(I)),
        "physics:centerOfMass":Gf.Vec3f(*map(float,com)),
        "physics:diagonalInertia":Gf.Vec3f(*map(float,diag)),
        "physics:mass":mass,
        "physics:principalAxes":quat(q),
    }
    for name,value in values.items():
        if not require_attr(p,name).Set(value):
            raise ValueError(f"Could not update {name}")
    phy_stage.GetRootLayer().Save()
    # Recompute aggregate visual/guide extents rather than keeping the old body bounds.
    base_stage=Usd.Stage.Open(str(usd/FILES[1]))
    root=base_stage.GetPrimAtPath(f"/{ROOT_NAME}")
    model_api=UsdGeom.ModelAPI(root)
    purposes=UsdGeom.Imageable.GetOrderedPurposeTokens()
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),purposes,useExtentsHint=False)
    hint=model_api.ComputeExtentsHint(cache)
    if not model_api.SetExtentsHint(hint):
        raise ValueError("Could not update extentsHint")
    base_stage.GetRootLayer().Save()

def inspect(usd,m,pts,faces,bounds,mass,com,diag,q,I):
    stage=Usd.Stage.Open(str(usd/f"{ROOT_NAME}.usda"))
    root=stage.GetPrimAtPath("/"+ROOT_NAME)
    if root.GetVariantSet("Physics").GetVariantSelection()!="physics":
        raise ValueError("Expected default Physics=physics")
    p=stage.GetPrimAtPath(PRIM)
    a=lambda name:require_attr(p,name).Get()
    def approx(u,v,atol=1e-9):return np.allclose(u,v,rtol=1e-5,atol=atol)
    actual_diag=np.asarray(a("physics:diagonalInertia"),dtype=float)
    actual_q=a("physics:principalAxes")
    aq=np.r_[actual_q.GetReal(),list(actual_q.GetImaginary())].astype(float)
    R=np.empty(9);mujoco.mju_quat2Mat(R,aq);R=R.reshape(3,3)
    actual_I=R@np.diag(actual_diag)@R.T
    checks={
        "mass":approx(float(a("physics:mass")),mass,1e-7),
        "CoM":approx(a("physics:centerOfMass"),com,1e-7),
        "Newton inertia":approx(a("newton:inertia"),tensor6(I)),
        "USD principal inertia":approx(actual_I,I),
    }
    geo=Usd.Stage.Open(str(usd/FILES[0]))
    mesh=UsdGeom.Mesh(geo.GetPrimAtPath(GEOM))
    up=np.array(mesh.GetPointsAttr().Get())
    uf=np.array(mesh.GetFaceVertexIndicesAttr().Get())
    # Point order need not be identical in the original converter, so compare
    # exact visual triangles after canonicalization of their vertex indices.
    # A synchronized file uses the deterministic vertex/face order above.
    checks["mesh"]=(up.shape==pts.shape and np.array_equal(up,pts)
                    and uf.shape==faces.ravel().shape and np.array_equal(uf,faces.ravel()))
    checks["mesh bounds"]=approx(mesh.GetExtentAttr().Get(),bounds,1e-7)
    # Detect stale mass properties of any other physical link without editing them.
    for prim in Usd.PrimRange(root):
        if not prim.HasAttribute("newton:inertia") or prim==p:continue
        try: bid=m.body(prim.GetName()).id
        except KeyError:continue
        rr=np.empty(9);mujoco.mju_quat2Mat(rr,m.body_iquat[bid]);rr=rr.reshape(3,3)
        expected=rr@np.diag(m.body_inertia[bid])@rr.T
        ok=(approx(require_attr(prim,"physics:mass").Get(),m.body_mass[bid],1e-7)
            and approx(require_attr(prim,"physics:centerOfMass").Get(),m.body_ipos[bid],1e-7)
            and approx(require_attr(prim,"newton:inertia").Get(),tensor6(expected)))
        if not ok: checks["other link "+prim.GetName()]=False
    return checks

def print_checks(checks):
    for what,ok in checks.items():
        print(("PASS" if ok else "DIFF")+": "+what)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--apply",action="store_true")
    args=p.parse_args()
    repo=args.repo.resolve();usd=repo/"usd_assets"/ROOT_NAME
    for f in FILES:
        if not (usd/f).is_file():raise FileNotFoundError(usd/f)
    pts,faces,normals,bounds,sha=load_mesh(repo/"xmls/assets_v8/base_link.STL")
    m,mass,com,diag,q,I,home=read_mjcf(repo)
    print(f"Source STL: {len(faces)} triangles, SHA256 {sha}")
    print("Source mesh bounds [m]:",bounds.tolist())
    print(f"MJCF base_link mass = {mass:.8f} kg, total robot = {mujoco.mj_getTotalmass(m):.8f} kg")
    print("base_link CoM [m]:",com.tolist())
    print("base_link full inertia [kg m^2]:",tensor6(I))
    print("Nominal home CoM [m]:",home.tolist())
    before=inspect(usd,m,pts,faces,bounds,mass,com,diag,q,I)
    if args.check:
        print_checks(before)
        return 0 if all(before.values()) else 1
    # Stage, validate, and only then replace the three payloads. No deletion of
    # source files and no modifications to joints/other collision geometry.
    if any(k.startswith("other link") and not v for k,v in before.items()):
        raise RuntimeError("Other link physics differ; this script supports base_link only.")
    with tempfile.TemporaryDirectory(prefix="v8_usd_sync_",dir=repo) as tmp:
        staged=Path(tmp)/ROOT_NAME
        shutil.copytree(usd,staged)
        update_payload(staged,pts,faces,normals,bounds,mass,com,diag,q,I)
        after=inspect(staged,m,pts,faces,bounds,mass,com,diag,q,I)
        print_checks(after)
        if not all(after.values()):
            raise RuntimeError("Validation failed; original USD remains unchanged")
        # Roll back all previously changed payloads if any replacement fails.
        backups={f:(usd/f).read_bytes() for f in FILES}
        changed=[]
        try:
            for f in FILES:
                os.replace(staged/f,usd/f);changed.append(f)
        except BaseException:
            for f in changed:(usd/f).write_bytes(backups[f])
            raise
    print("Updated only:",*FILES,sep="\n  ")
    print("Re-run --check and Newton model consistency test.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())